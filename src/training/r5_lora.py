"""Round-5 LoRA refit: keep a previous round's large/global ViT-L heads, retrain only the rank-8 tail and its head.

Recipe r3 trains the LoRA tail for 2 epochs on ONE random corner window per image per epoch, i.e. each training image
contributes two windows. Here the tail sees every labelled corner window each epoch (fire images: windows that
contain a flame; no-fire images: all four), for --epochs epochs with a cosine learning-rate decay. Same loss as r3:
softplus on flame patches, 0.5 mean + 0.5 top-8 on background patches, 30% greyscale copies of colour images.
With --tiles N the tail also trains on a 4x3 grid of fine overlapping tiles (`tiles` below): every tile that holds a
labelled flame, and N random tiles of every no-fire image redrawn each epoch, so small flames fill more patches.
Inference code is unchanged: vitl_heads.pt keeps the {'heads': {large, global, lora}, 'adapters'} layout and the
tiles are a training view only.

The round-5 submission (T4) is `--epochs 4 --tiles 4`, large/global heads from the round-3 vitl_heads.pt.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_source_paths, resolve_layout  # noqa: E402
import finals_fit as ff  # noqa: E402


def tiles(width, height):
    """Fine overlapping training tiles: 4x3 on a landscape image, 3x4 on a portrait one, each 1.2/n of a side."""
    cols, rows = (4, 3) if width >= height else (3, 4)
    w, h = max(1, (6 * width) // (5 * cols)), max(1, (6 * height) // (5 * rows))
    xs = [round(i * (width - w) / (cols - 1)) for i in range(cols)]
    ys = [round(j * (height - h) / (rows - 1)) for j in range(rows)]
    return [(x, y, x + w, y + h) for y in ys for x in xs]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True, help='output folder (holds dinov3_vitl16.pth)')
    p.add_argument('--heads-from', type=Path, required=True, help='vitl_heads.pt whose large/global heads are kept')
    p.add_argument('--select', choices=('all', 'fold'), required=True)
    p.add_argument('--sites', type=Path); p.add_argument('--fold', type=int)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--lr', type=float, default=0.0002)
    p.add_argument('--head-lr', type=float, default=0.0005)
    p.add_argument('--seed', type=int, default=ff.SEED)
    p.add_argument('--code', type=Path, help='inference code folder; default src/inference')
    p.add_argument('--tiles', type=int, default=0, help='also train on the fine tiles; negatives: this many random tiles per no-fire image per epoch')
    a = p.parse_args()
    code, _, _ = resolve_layout(None, a.code, None, None)
    add_source_paths(code)
    from predictor import configure
    from image_views import decode, windows
    from vitl_branch import SIZE, ViTLBranch, pixels

    out = a.weights / 'vitl_heads.pt'
    if out.exists():
        raise FileExistsError(out)
    device = configure()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    rows = ff.official_rows(a.dataset.resolve(), a.select, a.sites, a.fold)
    branch = ViTLBranch(a.weights, device, fitted=False)
    src = torch.load(a.heads_from, map_location='cpu', weights_only=True)['heads']
    keep = {k: v for k, v in src.items() if k.split('.')[0] in ('large', 'global')}
    branch.heads.load_state_dict({**keep, **{k.replace('large.', 'lora.', 1): v for k, v in keep.items() if k.startswith('large.')}}, strict=True)
    head = branch.heads['lora']
    branch.heads['large'].requires_grad_(False); branch.heads['global'].requires_grad_(False)

    # (row index, region) pairs; windows fixed per image, fine tiles: every flame tile plus a few random
    # background tiles of each no-fire image, redrawn every epoch
    from PIL import Image
    tile_regions = tiles
    fixed, neg_tiles = [], []
    for i, row in enumerate(rows):
        with Image.open(row['path']) as im:
            size = im.size  # training rows carry no EXIF rotation (checked by the YOLO tool)
        for w in windows(*size):
            if not row['label'] or ff.crop_boxes(row['boxes'], size, w):
                fixed.append((i, w))
        if a.tiles:
            ts = tile_regions(*size)
            if row['label']:
                fixed.extend((i, t) for t in ts if ff.crop_boxes(row['boxes'], size, t))
            else:
                neg_tiles.append((i, ts))

    def epoch_items():
        extra = [(i, ts[int(j)]) for i, ts in neg_tiles for j in rng.choice(len(ts), min(a.tiles, len(ts)), replace=False)]
        return fixed + extra

    per_epoch = len(epoch_items())
    params = [{'params': branch.adapters.parameters(), 'lr': a.lr}, {'params': head.parameters(), 'lr': a.head_lr}]
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    total = a.epochs * per_epoch; step = 0
    base = [g['lr'] for g in opt.param_groups]
    for epoch in range(a.epochs):
        losses_epoch = []
        items = epoch_items()
        for idx in rng.permutation(len(items)):
            i, region = items[int(idx)]
            row = rows[i]
            image = decode(row['path'])
            if rng.random() < 0.3 and ff.colourful(image):
                image = ff.grey(image)
            boxes = ff.crop_boxes(row['boxes'], image.size, region)
            raw, rope = branch.prefix(pixels(image.crop(region), (SIZE, SIZE))[None].to(device))
            logits = head(branch.finish(raw, rope, True))[0]
            lab = torch.from_numpy(ff.targets(boxes, (SIZE // 16, SIZE // 16))).to(device)
            pos, neg = logits[lab == 1], logits[lab == 0]
            parts = []
            if len(pos): parts.append(nn.functional.softplus(-pos).mean())
            if len(neg):
                bg = nn.functional.softplus(neg)
                parts.append(0.5 * bg.mean() + 0.5 * bg.topk(min(8, len(bg))).values.mean())
            loss = torch.stack(parts).mean()
            if not torch.isfinite(loss): raise ValueError('non-finite LoRA loss')
            scale = 0.5 * (1 + math.cos(math.pi * step / total)); step += 1
            for g, b in zip(opt.param_groups, base): g['lr'] = b * max(scale, 0.02)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            losses_epoch.append(loss.item())
        print(json.dumps({'epoch': epoch + 1, 'items': len(items), 'loss': float(np.mean(losses_epoch))}), flush=True)
    state = {'heads': branch.heads.cpu().state_dict(), 'adapters': branch.adapters.cpu().state_dict()}
    ff.atomic_torch(out, state)
    print(json.dumps({'rows': len(rows), 'windows': len(items), 'out': str(out)}), flush=True)


if __name__ == '__main__':
    main()
