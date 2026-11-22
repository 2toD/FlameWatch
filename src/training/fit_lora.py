"""Retrain the ViT-L LoRA tail and its head; the large and global heads are copied from an earlier vitl_heads.pt.

Every corner window that holds a labelled flame (all four on a no-fire image) is a training view each epoch. With
--tiles N the image is also cut into a 4x3 grid of overlapping fine tiles: every tile with a flame is used, plus N
random tiles of each no-fire image, redrawn every epoch. Tiles are a training view only; inference still scores the
four corner windows. Loss as in finals_fit.py recipe r3: softplus on flame patches, 0.5 mean + 0.5 top-8 on
background patches, 30% greyscale copies of colour images. The learning rate follows a cosine decay.

The submitted weights: --select all --epochs 4 --tiles 4, heads from the previous submission's vitl_heads.pt.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finals_fit as ff  # noqa: E402
from _paths import add_source_paths, resolve_layout  # noqa: E402


def tiles(width, height):
    """4x3 overlapping tiles on a landscape image, 3x4 on a portrait one, each 1.2/n of a side."""
    cols, rows = (4, 3) if width >= height else (3, 4)
    w, h = max(1, (6 * width) // (5 * cols)), max(1, (6 * height) // (5 * rows))
    xs = [round(i * (width - w) / (cols - 1)) for i in range(cols)]
    ys = [round(j * (height - h) / (rows - 1)) for j in range(rows)]
    return [(x, y, x + w, y + h) for y in ys for x in xs]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True, help='output folder; must hold dinov3_vitl16.pth')
    p.add_argument('--heads-from', type=Path, required=True, help='vitl_heads.pt whose large and global heads are kept')
    p.add_argument('--select', choices=('all', 'fold'), required=True)
    p.add_argument('--sites', type=Path)
    p.add_argument('--fold', type=int)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--tiles', type=int, default=4, help='random background tiles per no-fire image per epoch; 0 disables tiles')
    p.add_argument('--lr', type=float, default=0.0002)
    p.add_argument('--head-lr', type=float, default=0.0005)
    p.add_argument('--seed', type=int, default=ff.SEED)
    p.add_argument('--code', type=Path, help='inference code folder; default src/inference')
    a = p.parse_args()
    out = a.weights / 'vitl_heads.pt'
    if out.exists():
        raise FileExistsError(out)
    code, _, _ = resolve_layout(None, a.code, None, None)
    add_source_paths(code)
    from image_views import decode, windows
    from predictor import configure
    from vitl_branch import SIZE, ViTLBranch, pixels

    device = configure()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    rows = ff.official_rows(a.dataset.resolve(), a.select, a.sites, a.fold)
    branch = ViTLBranch(a.weights, device, fitted=False)
    kept = {k: v for k, v in torch.load(a.heads_from, map_location='cpu', weights_only=True)['heads'].items()
            if k.split('.')[0] in ('large', 'global')}
    lora_init = {k.replace('large.', 'lora.', 1): v for k, v in kept.items() if k.startswith('large.')}
    branch.heads.load_state_dict({**kept, **lora_init}, strict=True)
    branch.heads['large'].requires_grad_(False)
    branch.heads['global'].requires_grad_(False)
    head = branch.heads['lora']

    fixed, background = [], []  # (row index, region); background: (row index, all tiles) of no-fire images
    for i, row in enumerate(rows):
        with Image.open(row['path']) as im:
            size = im.size  # training rows carry no EXIF rotation
        fixed += [(i, w) for w in windows(*size) if not row['label'] or ff.crop_boxes(row['boxes'], size, w)]
        if a.tiles:
            ts = tiles(*size)
            if row['label']:
                fixed += [(i, t) for t in ts if ff.crop_boxes(row['boxes'], size, t)]
            else:
                background.append((i, ts))

    def epoch_views():
        return fixed + [(i, ts[int(j)]) for i, ts in background
                        for j in rng.choice(len(ts), min(a.tiles, len(ts)), replace=False)]

    opt = torch.optim.AdamW([{'params': branch.adapters.parameters(), 'lr': a.lr},
                             {'params': head.parameters(), 'lr': a.head_lr}], weight_decay=0.01)
    base = [g['lr'] for g in opt.param_groups]
    total, step = a.epochs * len(epoch_views()), 0
    for epoch in range(a.epochs):
        views, losses = epoch_views(), []
        for idx in rng.permutation(len(views)):
            i, region = views[int(idx)]
            row = rows[i]
            image = decode(row['path'])
            if rng.random() < 0.3 and ff.colourful(image):
                image = ff.grey(image)
            raw, rope = branch.prefix(pixels(image.crop(region), (SIZE, SIZE))[None].to(device))
            logits = head(branch.finish(raw, rope, True))[0]
            boxes = ff.crop_boxes(row['boxes'], image.size, region)
            label = torch.from_numpy(ff.targets(boxes, (SIZE // 16, SIZE // 16))).to(device)
            pos, neg = logits[label == 1], logits[label == 0]
            parts = []
            if len(pos):
                parts.append(nn.functional.softplus(-pos).mean())
            if len(neg):
                bg = nn.functional.softplus(neg)
                parts.append(0.5 * bg.mean() + 0.5 * bg.topk(min(8, len(bg))).values.mean())
            loss = torch.stack(parts).mean()
            if not torch.isfinite(loss):
                raise ValueError('non-finite LoRA loss')
            scale = max(0.5 * (1 + math.cos(math.pi * step / total)), 0.02)
            step += 1
            for group, lr in zip(opt.param_groups, base):
                group['lr'] = lr * scale
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(json.dumps({'epoch': epoch + 1, 'views': len(views), 'loss': float(np.mean(losses))}), flush=True)
    ff.atomic_torch(out, {'heads': branch.heads.cpu().state_dict(), 'adapters': branch.adapters.cpu().state_dict()})
    print(json.dumps({'rows': len(rows), 'out': str(out)}), flush=True)


if __name__ == '__main__':
    main()
