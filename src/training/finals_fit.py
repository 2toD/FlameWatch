"""Supervised finals training. This tool is deliberately outside the submitted inference code.

Official rows come from the SHA-pinned rows.json: the original 880-image training split, all 1,100
images, or every site fold except one (cross-fitting). External public rows, when given, join the
SigLIP, ViT-L and rechecker training; the YOLO detector always trains on official rows only. An external
row that carries a site fold (finals_testset_rows.py) is held out with that fold like an official row.

--recipe r1 reproduces the first-round heads. --recipe r2 adds greyscale copies of colour images, the
background patches the previous round's heads (--mine-from) scored highest, the enlarged ViT-L tiles,
and rechecker examples from the reused detector's own proposals (--yolo-from). --recipe r3 is r2 for the
round-3 code, whose ViT-L branch keeps only the large, global and lora heads: no c1024 head, no tiles.
"""

import argparse
import hashlib
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from _paths import add_source_paths, resolve_layout

SEED = 20261118
ROWS_SHA = 'f3be1c822c0a29c8a4857727f1953adaa42d620f04626d31dbf5d7422907ab7d'
SITES_SCHEMA = 'flamewatch.finals.sites.v1'
EXTERNAL_SCHEMA = 'flamewatch.finals.external-rows.v1'


def atomic_torch(path, value):
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / 'state.pt'
        torch.save(value, tmp)
        tmp.rename(path)


def crop_boxes(boxes, size, region):
    w, h = size; x0, y0, x1, y1 = region
    output = []
    for cx, cy, bw, bh in boxes:
        a = max(x0, (cx - bw / 2) * w); b = max(y0, (cy - bh / 2) * h)
        c = min(x1, (cx + bw / 2) * w); d = min(y1, (cy + bh / 2) * h)
        if c > a and d > b:
            output.append(((a - x0) / (x1 - x0), (b - y0) / (y1 - y0), (c - x0) / (x1 - x0), (d - y0) / (y1 - y0)))
    return output


def targets(boxes, grid):
    cols, rows = grid
    # Every intersecting patch is ambiguous or positive; never label a partial flame as background.
    yy, xx = np.ogrid[:rows, :cols]
    labels = np.zeros((rows, cols), dtype=np.int8)
    for x0, y0, x1, y1 in boxes:
        dx = np.maximum(0, np.minimum(xx + 1, x1 * cols) - np.maximum(xx, x0 * cols))
        dy = np.maximum(0, np.minimum(yy + 1, y1 * rows) - np.maximum(yy, y0 * rows))
        area = dx * dy
        labels[(area > 0) & (labels == 0)] = -1
        hit = area >= 0.25
        if not hit.any():
            hit = (area == area.max()) & (area > 0)
        labels[hit] = 1
    return labels.ravel()


def grey(image):
    return image.convert('L').convert('RGB')


def colourful(image):
    a = np.asarray(image.resize((256, 144)), dtype=np.float32)
    return float((np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2]) + np.abs(a[..., 0] - a[..., 2])).mean()) / 3 >= 4


def versions(image, recipe, row=None):
    """The image, and in recipes r2 and r3 also a greyscale copy of a colour image, as night cameras record.

    A row marked augment=False (the preliminary test rows of finals_testset_rows.py) keeps only the image itself."""
    if row is not None and row.get('augment') is False:
        return [image]
    return [image, grey(image)] if recipe != 'r1' and colourful(image) else [image]


def overlap(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / union if union > 0 else 0.0


def sample_patch(tokens, boxes, grid, store, rng, scores=None):
    labels = targets(boxes, grid)
    indices = []
    if scores is None:
        for label in (0, 1):
            pool = np.flatnonzero(labels == label)
            if len(pool):
                indices.extend(rng.choice(pool, min(32, len(pool)), replace=False).tolist())
    else:
        # Recipe r2: the 16 background patches the previous heads scored highest, 24 more at random, 32 flame patches.
        neg, pos = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
        hard = neg[np.argsort(-scores[neg], kind='stable')[:16]]
        rest = np.setdiff1d(neg, hard)
        indices.extend(hard.tolist())
        for pool, count in ((rest, 24), (pos, 32)):
            if len(pool):
                indices.extend(rng.choice(pool, min(count, len(pool)), replace=False).tolist())
    if indices:
        store[0].append(tokens[indices].detach().to('cpu', torch.float16))
        store[1].append(torch.tensor(labels[indices], dtype=torch.float32))


def fit_mlp(head, store, device):
    x, y = torch.cat(store[0]).float(), torch.cat(store[1]).float()
    if not torch.isfinite(x).all() or not 0 < y.sum() < len(y):
        raise ValueError('non-finite features or missing binary training class')
    std, mean = torch.std_mean(x, dim=0, unbiased=False)
    head.set_stats(mean.to(device), std.clamp_min(1e-4).to(device))
    opt = torch.optim.AdamW(head.parameters(), lr=0.0005, weight_decay=0.01)
    weight = ((len(y) - y.sum()) / y.sum()).to(device)
    for _ in range(8):
        for idx in torch.randperm(len(y)).split(256):
            logits = head(x[idx].to(device)); label = y[idx].to(device)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, label, pos_weight=weight)
            if not torch.isfinite(loss):
                raise ValueError('non-finite supervised head loss')
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()


def fit_siglip(weights, config, rows, device, recipe='r1', miner=None):
    from image_views import decode
    from siglip_branch import BACKBONE_DIR, HEADS_FILE, SCHEMA, PatchHead, load_backbone, patch_tokens, sha256_file, view_image, view_regions

    out = weights / HEADS_FILE
    if out.exists(): raise FileExistsError(out)
    model, preprocess, grid = load_backbone(weights / BACKBONE_DIR, config / BACKBONE_DIR, device)
    mine = None
    if recipe != 'r1':
        state = torch.load(miner / HEADS_FILE, map_location='cpu', weights_only=True)
        mine = PatchHead(state['features'], state['hidden']); mine.load_state_dict(state['head']); mine.eval().to(device)
    samples = ([], []); rng = np.random.default_rng(SEED)
    for row in rows:
        image = decode(row['path']); regions = view_regions(*image.size)
        for view in versions(image, recipe, row):
            batch = torch.stack([preprocess(view_image(view, r)) for r in regions]).to(device)
            with torch.no_grad():
                feats = patch_tokens(model, batch, grid)
                scores = None if mine is None else mine(feats).float().cpu().numpy()
            for i, (ft, region) in enumerate(zip(feats, regions, strict=True)):
                sample_patch(ft, crop_boxes(row['boxes'], image.size, region), (grid, grid), samples, rng,
                             None if scores is None else scores[i])
    dim = model.config.hidden_size
    head = PatchHead(dim, 128).to(device)
    fit_mlp(head, samples, device)
    atomic_torch(out, {'schema': SCHEMA, 'grid': grid, 'features': dim, 'hidden': 128,
                       'backbone_sha256': sha256_file(weights / BACKBONE_DIR / 'model.safetensors'), 'head': head.cpu().state_dict()})


def fit_vitl(weights, rows, device, recipe='r1', miner=None, heads_only=False):
    """Large and global heads, then the LoRA tail; with heads_only, the two heads alone go to vitl_large_global.pt
    (merge_vitl_heads.py combines them with the LoRA of fit_lora.py)."""
    from image_views import decode, windows
    from siglip_branch import PatchHead
    from vitl_branch import SIZE, ViTLBranch, pixels

    out = weights / ('vitl_large_global.pt' if heads_only else 'vitl_heads.pt')
    if out.exists(): raise FileExistsError(out)
    branch = ViTLBranch(weights, device, fitted=False); rng = np.random.default_rng(SEED)
    mine = None
    if recipe != 'r1':
        if recipe == 'r2':
            # Recipe r2 needs the tile geometry and ViTLBranch.tiles from the training-time
            # vitl_branch, which the submitted inference code does not carry. Fail loudly
            # instead of dying inside a loader: recipe r3 is the one that produced the
            # submitted weights.
            raise SystemExit('recipe r2 needs the training-time vitl_branch (tile_regions / '
                             'ViTLBranch.tiles); it is not part of the submitted inference code. '
                             'Use --recipe r3.')
        # Any earlier vitl_heads.pt mines: round-2 files also hold the c1024 ('small') head, later ones do not.
        state = torch.load(miner / 'vitl_heads.pt', map_location='cpu', weights_only=True)['heads']
        width = {'large': 1024, 'small': 1024, 'global': 2048, 'lora': 1024}
        mine = nn.ModuleDict({name: PatchHead(width[name], 128) for name in sorted({k.split('.')[0] for k in state})})
        mine.load_state_dict(state)
        mine.eval().to(device)

    def scored(key, tokens):
        if mine is None:
            return None
        with torch.no_grad():
            return mine[key](tokens).float().cpu().numpy()

    scales = [('large', 1920)] if recipe == 'r3' else [('large', 1920), ('small', 1024)]
    stores = {k: ([], []) for k in (*(key for key, _ in scales), 'global')}
    for row in rows:
        image = decode(row['path']); boxes = crop_boxes(row['boxes'], image.size, (0, 0, *image.size))
        for view in versions(image, recipe, row):
            for key, cap in scales:
                patch, whole, grid = branch.full(view, cap)
                sample_patch(patch, boxes, grid, stores[key], rng, scored(key, patch))
                if key == 'large':
                    stores['global'][0].append(whole[None].detach().cpu()); stores['global'][1].append(torch.tensor([float(row['label'])]))
        if recipe == 'r2':
            # The enlarged tiles teach the large head the scale of small flames that inference also sees.
            raise SystemExit('recipe r2 needs the training-time vitl_branch; use --recipe r3')
    for key, store in stores.items(): fit_mlp(branch.heads[key], store, device)
    del stores
    if heads_only:
        kept = {k: v for k, v in branch.heads.cpu().state_dict().items() if k.split('.')[0] in ('large', 'global')}
        atomic_torch(out, {'heads': kept})
        return
    # Initialise from a freshly supervised head, then jointly optimise the rank-8 adapters and this head.
    head = branch.heads['lora']; head.load_state_dict(branch.heads['large'].state_dict())
    opt = torch.optim.AdamW([{'params': branch.adapters.parameters(), 'lr': 0.0002},
                             {'params': head.parameters(), 'lr': 0.0005}], weight_decay=0.01)
    for epoch in range(2):
        for index in rng.permutation(len(rows)):
            row = rows[int(index)]
            image = decode(row['path']); ws = windows(*image.size)
            if recipe != 'r1' and rng.random() < 0.3 and colourful(image):
                image = grey(image)
            candidates = [(w, crop_boxes(row['boxes'], image.size, w)) for w in ws]
            if row['label']:
                candidates = [r for r in candidates if r[1]]
            if not candidates: raise ValueError('no window covers labelled flame')
            region, boxes = candidates[int(rng.integers(len(candidates)))]
            raw, rope = branch.prefix(pixels(image.crop(region), (SIZE, SIZE))[None].to(device))
            logits = head(branch.finish(raw, rope, True))[0]
            lab = torch.from_numpy(targets(boxes, (SIZE // 16, SIZE // 16))).to(device)
            pos, neg = logits[lab == 1], logits[lab == 0]
            losses = []
            if len(pos): losses.append(nn.functional.softplus(-pos).mean())
            if len(neg):
                # Recipe r2 also weights the eight highest-scoring background patches of the window (lamps, glare, smoke).
                background = nn.functional.softplus(neg)
                losses.append(background.mean() if recipe == 'r1' else
                              0.5 * background.mean() + 0.5 * background.topk(min(8, len(background))).values.mean())
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss): raise ValueError('non-finite LoRA loss')
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        print(f'LoRA epoch {epoch+1}/2', flush=True)
    if not any(p.detach().abs().max().item() > 0 for k, p in branch.adapters.items() if k.endswith('_up')):
        raise ValueError('LoRA adapters did not update')
    atomic_torch(out, {'heads': branch.heads.cpu().state_dict(), 'adapters': branch.adapters.cpu().state_dict()})


def fit_detector(weights, data, rows, extra, device, init, run, yolo_from, recipe='r1'):
    from detector_branch import SharedEncoder
    from image_views import decode, windows

    for name in ('fire_yolo.pt', 'rechecker.pt'):
        if (weights/name).exists(): raise FileExistsError(weights/name)
    if yolo_from is None:
        from ultralytics import YOLO

        if not init or not init.is_file(): raise ValueError('--init-yolo must name the local official YOLO26m initializer')
        with init.open('rb') as f:
            if hashlib.sha256(f.read()).hexdigest() != '401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7':
                raise ValueError('unexpected YOLO initializer')
        run.mkdir(parents=True, exist_ok=False)
        paths = run/'train.txt'; paths.write_text(''.join(str(r['path'].resolve())+'\n' for r in rows), encoding='utf-8')
        # Ultralytics also runs final validation. Both dataset paths deliberately refer to training rows.
        import yaml
        spec = run/'fire.yaml'; spec.write_text(yaml.safe_dump({'path': str(data.resolve()), 'train': str(paths.resolve()), 'val': str(paths.resolve()), 'names': {0: 'fire'}}))
        yolo = YOLO(str(init), task='detect')
        yolo.train(data=str(spec), epochs=16, imgsz=1280, batch=8, device=0, workers=4, optimizer='AdamW', lr0=0.001,
                   seed=SEED, deterministic=True, patience=0, amp=False, plots=False, val=False, save=True, cache=False,
                   mosaic=0.5, project=str(run.resolve()), name='supervised', exist_ok=False)
        ckpt = run / 'supervised' / 'weights' / 'last.pt'
        if not ckpt.is_file(): raise ValueError('missing last-epoch detector checkpoint')
    else:
        # The same official rows already trained this detector; only the rechecker sees the external rows.
        ckpt = yolo_from
        if not ckpt.is_file(): raise ValueError(f'missing detector checkpoint to reuse: {ckpt}')
    proposer = None
    if recipe != 'r1':
        from detector_branch import IMGSZ
        from ultralytics import YOLO

        proposer = YOLO(str(ckpt), task='detect')
    encoder = SharedEncoder(weights, device); x=[]; y=[]; rng=np.random.default_rng(SEED)
    sizes=[(b[2],b[3]) for r in rows for b in r['boxes']]
    for row in [*rows, *extra]:
        im = decode(row['path']); w,h=im.size
        boxes = [((a-b/2)*w,(c-d/2)*h,(a+b/2)*w,(c+d/2)*h) for a,c,b,d in row['boxes']]
        labels = [1] * len(boxes)
        # Background crops with the same size distribution as annotated official flames, plus large context windows.
        candidates=list(windows(w,h))
        for _ in range(16):
            bw,bh=sizes[int(rng.integers(len(sizes)))]; pw,ph=max(16.0,bw*w),max(16.0,bh*h)
            if pw<w and ph<h:
                x0,y0=rng.uniform(0,w-pw),rng.uniform(0,h-ph); candidates.append((x0,y0,x0+pw,y0+ph))
        negatives=[r for r in candidates if not crop_boxes(row['boxes'],im.size,r)][:8]
        boxes+=negatives; labels+=[0]*len(negatives)
        if proposer is not None:
            # Recipe r2: the detector's own proposals, exactly as inference sees them; flames are positives,
            # proposals touching no labelled flame are negatives, partial overlaps are left out.
            found = proposer.predict(source=im, device=str(device), imgsz=IMGSZ, batch=1, rect=False, conf=0.005, iou=0.7,
                                     max_det=16, end2end=False, half=False, augment=False, stream=False, save=False,
                                     verbose=False)[0].boxes
            truth = boxes[:len(row['boxes'])]
            for box in ([] if found is None else found.xyxy.tolist()):
                best = max((overlap(box, t) for t in truth), default=0.0)
                if best >= 0.3 or not crop_boxes(row['boxes'], im.size, box):
                    boxes.append(box); labels.append(int(best >= 0.3))
        if boxes:
            for view in versions(im, recipe, row):
                for i in range(0,len(boxes),12): x.append(encoder.features(view,boxes[i:i+12]).cpu())
                y.extend(labels)
    x=torch.cat(x); y=torch.tensor(y,dtype=torch.float32); head=nn.Linear(3072,1).to(device)
    if not torch.isfinite(x).all() or not 0<y.sum()<len(y): raise ValueError('invalid detector-head training features')
    opt=torch.optim.AdamW(head.parameters(),lr=0.0003,weight_decay=0.01); balance=((len(y)-y.sum())/y.sum()).to(device)
    for _ in range(12):
        for idx in torch.randperm(len(y)).split(128):
            logits=head(x[idx].to(device)).squeeze(1)
            loss=nn.functional.binary_cross_entropy_with_logits(logits,y[idx].to(device),pos_weight=balance); opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with tempfile.TemporaryDirectory(dir=weights) as folder:
        p=Path(folder); shutil.copyfile(ckpt,p/'fire_yolo.pt'); torch.save(head.cpu().state_dict(),p/'rechecker.pt')
        (p/'fire_yolo.pt').rename(weights/'fire_yolo.pt'); (p/'rechecker.pt').rename(weights/'rechecker.pt')


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def official_rows(data, select, sites, fold):
    raw=(data/'rows.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ROWS_SHA: raise ValueError('unexpected supervised rows manifest')
    rows=json.loads(raw)['rows']
    if select=='train':
        chosen=[r for r in rows if r['split']=='train']
    elif select=='all':
        chosen=rows
    else:
        spec=json.loads(sites.read_bytes())
        if spec.get('schema')!=SITES_SCHEMA or spec.get('rows_sha256')!=ROWS_SHA: raise ValueError('sites file does not belong to rows.json')
        assignment=spec['rows']
        if set(assignment)!={r['file'] for r in rows}: raise ValueError('sites file does not cover every official row')
        chosen=[r for r in rows if assignment[r['file']]['fold']!=fold]
        if len(chosen) in (0, len(rows)): raise ValueError(f'fold {fold} leaves no training or no held-out rows')
    return [dict(r, path=data/r['file']) for r in chosen]


def external_rows(rows_file, data, fold=None):
    """External training rows; with a held-out fold, rows that carry a fold of their own leave with it."""
    spec=json.loads(rows_file.read_bytes())
    if spec.get('schema')!=EXTERNAL_SCHEMA: raise ValueError('unexpected external rows schema')
    chosen=[dict(r, path=data/r['file']) for r in spec['rows'] if r['role']=='train' and (fold is None or r.get('fold')!=fold)]
    if not chosen: raise ValueError('no external training rows')
    for row in chosen:
        if sha256_file(row['path'])!=row['sha256']: raise ValueError(f"external image changed: {row['file']}")
    return chosen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('branch',choices=('siglip','vitl','detector'))
    parser.add_argument('--dataset',required=True,type=Path)
    parser.add_argument('--package',type=Path,help='finals package with 01-代码 and 02-权重; optional when --code/--weights/--config are given')
    parser.add_argument('--code',type=Path,help='inference code folder; default src/inference (or <package>/01-代码/inference)')
    parser.add_argument('--weights',type=Path,help='folder that receives the trained files; default dist/weights (or <package>/02-权重)')
    parser.add_argument('--config',type=Path,help='frozen JSON configuration; default config/ (or <package>/02-权重)')
    parser.add_argument('--select',choices=('train','all','fold'),default='train',
                        help='official rows: the 880-image training split, all 1,100 images, or every site fold except --fold')
    parser.add_argument('--sites',type=Path,help='sites.json from tools/finals_sites.py (with --select fold)')
    parser.add_argument('--fold',type=int,help='held-out site fold (with --select fold)')
    parser.add_argument('--extra-rows',type=Path,help='external_rows.json from tools/finals_external_rows.py')
    parser.add_argument('--extra-data',type=Path,help='folder that holds the external images')
    parser.add_argument('--init-yolo',type=Path);parser.add_argument('--run',type=Path)
    parser.add_argument('--yolo-from',type=Path,help='reuse this detector checkpoint and fit only the rechecker')
    parser.add_argument('--recipe',choices=('r1','r2','r3'),default='r1',help='r1: first-round training; r2 and r3: see the module docstring')
    parser.add_argument('--mine-from',type=Path,help='weights folder of the previous heads trained on the same rows (recipes r2 and r3, siglip and vitl)')
    parser.add_argument('--heads-only',action='store_true',help='vitl: fit the large and global heads only (vitl_large_global.pt)')
    args=parser.parse_args(); data=args.dataset.resolve()
    if (args.select=='fold')!=(args.sites is not None and args.fold is not None): parser.error('--sites and --fold go together with --select fold')
    if (args.extra_rows is None)!=(args.extra_data is None): parser.error('--extra-rows and --extra-data go together')
    if args.recipe!='r1' and (args.yolo_from is None if args.branch=='detector' else args.mine_from is None):
        parser.error(f'recipe {args.recipe} needs --yolo-from for the detector branch and --mine-from for the heads')
    if args.heads_only and args.branch!='vitl': parser.error('--heads-only belongs to the vitl branch')
    code,weights,config=resolve_layout(args.package,args.code,args.weights,args.config)
    add_source_paths(code)
    from predictor import configure
    device=configure();random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    rows=official_rows(data,args.select,args.sites,args.fold)
    extra=external_rows(args.extra_rows,args.extra_data.resolve(),args.fold) if args.extra_rows else []
    if args.branch=='detector':
        if args.yolo_from is None and args.run is None: parser.error('detector training requires --run in a new workspace')
        fit_detector(weights,data,rows,extra,device,args.init_yolo,args.run,args.yolo_from,args.recipe)
    elif args.branch=='siglip': fit_siglip(weights,config,[*rows,*extra],device,args.recipe,args.mine_from)
    else: fit_vitl(weights,[*rows,*extra],device,args.recipe,args.mine_from,args.heads_only)
    print(f'{args.branch}: fitted on {len(rows)} official and {len(extra)} external training images',flush=True)


if __name__=='__main__': main()
