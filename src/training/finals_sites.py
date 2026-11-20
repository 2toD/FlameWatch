"""Group the official training images by camera view and deal the groups into five folds.

Only the 1,100 official training images are read. Two images share a site when they already share a
near-duplicate scene group, or when their DINOv2 B/14 patch tokens agree position by position: tokens
on a fixed 28x16 grid are centred by the mean token, normalised, and the mean cosine over the grid
must reach tau. tau starts at 0.5 and rises by 0.02 until no site holds more than 20% of the images.
Neither rule looks at labels. Sites are then dealt into folds, largest first, so that every fold gets
a similar share of the fire and of the no-fire images.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from _paths import add_source_paths, resolve_layout

SCHEMA = 'flamewatch.finals.sites.v1'
ROWS_SHA = 'f3be1c822c0a29c8a4857727f1953adaa42d620f04626d31dbf5d7422907ab7d'
FOLDS = 5
COLUMNS, LINES = 28, 16
TAU_START, TAU_STEP, MAX_SHARE = 0.5, 0.02, 0.2
MEAN, STD = np.array((0.485, 0.456, 0.406), np.float32), np.array((0.229, 0.224, 0.225), np.float32)


def grid_tokens(model, image, device):
    array = np.asarray(image.resize((COLUMNS * 14, LINES * 14), Image.Resampling.BICUBIC), dtype=np.float32) / 255
    x = torch.from_numpy((array - MEAN) / STD).permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        return model.forward_features(x)['x_norm_patchtokens'][0].float()


def layout_similarity(tokens):
    tokens = tokens - tokens.mean(dim=(0, 1), keepdim=True)
    tokens = torch.nn.functional.normalize(tokens, dim=-1)
    flat = tokens.reshape(len(tokens), -1)
    return (flat @ flat.T / tokens.shape[1]).cpu().numpy()


def components(groups, similarity, tau):
    parent = list(range(len(groups)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, group in enumerate(groups):
        parent[find(i)] = find(first.setdefault(group, i))
    for i, j in zip(*np.nonzero(np.triu(similarity >= tau, k=1))):
        parent[find(int(i))] = find(int(j))
    return [find(i) for i in range(len(groups))]


def deal(names, labels, site_of):
    members = {}
    for i, site in enumerate(site_of):
        members.setdefault(site, []).append(i)
    ordered = sorted(members.values(), key=lambda m: (-len(m), min(names[i] for i in m)))
    fire_total, safe_total = sum(labels), len(labels) - sum(labels)
    fire, safe, fold_of = [0] * FOLDS, [0] * FOLDS, [None] * len(labels)
    for group in ordered:
        f = sum(labels[i] for i in group)
        s = len(group) - f
        # Smallest worst-class load after adding this site; then the smaller total load; then the lower fold.
        k = min(range(FOLDS), key=lambda d: (max((fire[d] + f) / fire_total, (safe[d] + s) / safe_total),
                                             (fire[d] + f) / fire_total + (safe[d] + s) / safe_total, d))
        fire[k] += f
        safe[k] += s
        for i in group:
            fold_of[i] = k
    return fold_of, ordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--package', type=Path, help='finals package; optional when --code/--weights are given')
    parser.add_argument('--code', type=Path, help='inference code folder; default src/inference')
    parser.add_argument('--weights', type=Path, help='folder holding dinov2_vitb14_pretrain.pth; default dist/weights')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    raw = (args.dataset / 'rows.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != ROWS_SHA:
        raise ValueError('unexpected canonical rows')
    rows = json.loads(raw)['rows']
    code, weights_dir, _ = resolve_layout(args.package, args.code, args.weights)
    add_source_paths(code)
    from predictor import configure
    device = configure()
    from dinov2.hub.backbones import dinov2_vitb14
    from image_views import decode
    model = dinov2_vitb14(pretrained=False)
    checkpoint = weights_dir / 'dinov2_vitb14_pretrain.pth'
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.eval().requires_grad_(False).to(device)
    tokens = torch.stack([grid_tokens(model, decode(args.dataset / r['file']), device) for r in rows])
    similarity = layout_similarity(tokens)
    names = [r['file'] for r in rows]
    labels = [int(r['label']) for r in rows]
    groups = [r['group'] for r in rows]
    tau = TAU_START
    while True:
        site_of = components(groups, similarity, tau)
        largest = max(np.bincount(site_of))
        if largest <= MAX_SHARE * len(rows):
            break
        tau = round(tau + TAU_STEP, 6)
        if tau > 0.99:
            raise RuntimeError('no threshold keeps every site below the size limit')
    fold_of, ordered = deal(names, labels, site_of)
    site_name = {}
    for group in ordered:
        name = min(names[i] for i in group)
        for i in group:
            site_name[i] = name
    other = similarity.copy()
    same_group = np.array(groups)[:, None] == np.array(groups)[None, :]
    other[same_group] = -np.inf
    nearest = other.max(axis=1)
    folds = []
    for k in range(FOLDS):
        idx = [i for i in range(len(rows)) if fold_of[i] == k]
        folds.append({'images': len(idx), 'fire': sum(labels[i] for i in idx), 'no_fire': len(idx) - sum(labels[i] for i in idx),
                      'sites': len({site_name[i] for i in idx})})
    sizes = sorted((len(g) for g in ordered), reverse=True)
    result = {
        'schema': SCHEMA, 'rows_sha256': ROWS_SHA, 'tau': tau,
        'tau_rule': f'start {TAU_START}, step {TAU_STEP}, largest site <= {MAX_SHARE:.0%} of images',
        'similarity': f'mean cosine of centred DINOv2 B/14 patch tokens on a {COLUMNS}x{LINES} grid',
        'scene_groups': len(set(groups)), 'sites': len(ordered), 'largest_sites': sizes[:10],
        'nearest_other_group_similarity_quantiles': {str(q): float(np.quantile(nearest, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        'folds': folds,
        'rows': {names[i]: {'site': site_name[i], 'fold': fold_of[i]} for i in range(len(rows))},
    }
    tmp = args.out.with_name(f'.{args.out.name}.tmp')
    with tmp.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=1)
        stream.write('\n')
    try:
        args.out.hardlink_to(tmp)
    finally:
        tmp.unlink()
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
