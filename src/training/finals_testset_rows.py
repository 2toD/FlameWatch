"""Preliminary test images with released labels as external rows, folded consistently with the official sites.

The organizers released image-level labels for the 5,313 preliminary test images (1 = fire) and allowed training on
them. Round 6 trains on the no-fire images only: they become training rows (role 'train', no boxes, no greyscale
copies). The fire images carry no flame boxes and are dropped from training; they become evaluation-only rows
(role 'exam') that no model, fusion or cutoff is fitted on.

Sites use the measure of finals_sites.py: DINOv2 B/14 tokens on a 28x16 grid, centred by the mean official token and
normalised; similarity is the mean cosine over the grid. Test images form sites at TEST_TAU, below the official tau so
that images of one camera under other light rarely land in different folds (at the official tau, 1,039 test images
kept a neighbour of similarity 0.4-0.5 in another fold), raised in TAU_STEP steps if a test site would hold more than
TEST_MAX_SHARE of the test images. A test site in which some image reaches the official tau with an official image
joins the fold of its best official match, so a camera seen in the official set stays in that fold. The other test
sites are dealt into folds, largest first, keeping every fold's share of the test fire and of the test no-fire images
even.

Usage: python finals_testset_rows.py --dataset data/dataset --testset TESTSET --weights data/backbones --out ROWS.json
TESTSET holds images/ and labels.json ({file name: 0 or 1}); --weights holds dinov2_vitb14_pretrain.pth.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_source_paths, resolve_layout  # noqa: E402
from finals_sites import COLUMNS, FOLDS, LINES, ROWS_SHA, TAU_STEP, components, grid_tokens  # noqa: E402
from finals_sites import SCHEMA as SITES_SCHEMA  # noqa: E402

SCHEMA = 'flamewatch.finals.external-rows.v1'
SOURCE = 'testA'
TEST_MAX_SHARE = 0.1
TEST_TAU = 0.4


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def roots(similarity, tau):
    """Connected components of similarity >= tau, as the root index of every image."""
    parent = np.arange(len(similarity))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(np.triu(similarity >= tau, k=1)), strict=True):
        a, b = find(int(i)), find(int(j))
        if a != b:
            parent[a] = b
    return np.array([find(i) for i in range(len(similarity))])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, required=True, help='official rows.json, sites.json and images')
    p.add_argument('--testset', type=Path, required=True, help='folder with images/ and labels.json')
    p.add_argument('--weights', type=Path, required=True, help='folder with dinov2_vitb14_pretrain.pth')
    p.add_argument('--code', type=Path, help='inference code folder; default src/inference')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    code, _, _ = resolve_layout(None, a.code, a.weights, None)
    add_source_paths(code)
    from predictor import configure

    device = configure()
    from dinov2.hub.backbones import dinov2_vitb14
    from image_views import decode

    raw = (a.dataset / 'rows.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != ROWS_SHA:
        raise ValueError('unexpected canonical rows')
    rows = json.loads(raw)['rows']
    sites = json.loads((a.dataset / 'sites.json').read_bytes())
    if sites.get('schema') != SITES_SCHEMA or sites.get('rows_sha256') != ROWS_SHA:
        raise ValueError('sites file does not belong to rows.json')
    tau = float(sites['tau'])
    labels = json.loads((a.testset / 'labels.json').read_bytes())
    names = sorted(labels)
    if set(labels.values()) - {0, 1} or sorted(q.name for q in (a.testset / 'images').iterdir()) != names:
        raise ValueError('labels.json and images/ differ')

    model = dinov2_vitb14(pretrained=False)
    model.load_state_dict(torch.load(a.weights / 'dinov2_vitb14_pretrain.pth', map_location='cpu', weights_only=True))
    model.eval().requires_grad_(False).to(device)
    official = torch.stack([grid_tokens(model, decode(a.dataset / r['file']), device) for r in rows])
    sizes, rotated, tokens = {}, 0, []
    for n in names:
        image = decode(a.testset / 'images' / n)
        sizes[n] = list(image.size)
        with Image.open(a.testset / 'images' / n) as stored:
            rotated += stored.size != image.size
        tokens.append(grid_tokens(model, image, device))
    test = torch.stack(tokens)
    del tokens
    mean = official.mean(dim=(0, 1), keepdim=True)  # the official centring, so the official tau keeps its meaning

    def flat(t):
        return torch.nn.functional.normalize(t - mean, dim=-1).reshape(len(t), -1)

    positions = COLUMNS * LINES
    fo, ft = flat(official), flat(test)
    official_sim = (fo @ fo.T / positions).cpu().numpy()
    cross = (ft @ fo.T / positions).cpu().numpy()
    inner = (ft @ ft.T / positions).cpu().numpy()
    del fo, ft, official, test

    # The official sites must come out of this similarity as sites.json records them.
    site_of = [sites['rows'][r['file']]['site'] for r in rows]
    fold_of = [sites['rows'][r['file']]['fold'] for r in rows]
    rebuilt = components([r['group'] for r in rows], official_sim, tau)
    partition = {}
    for root, site in zip(rebuilt, site_of, strict=True):
        partition.setdefault(root, set()).add(site)
    official_sites_reproduced = all(len(s) == 1 for s in partition.values()) and len(partition) == len(set(site_of))

    tau_test = TEST_TAU
    while True:
        root = roots(inner, tau_test)
        largest = int(np.bincount(root).max())
        if largest <= TEST_MAX_SHARE * len(names):
            break
        tau_test = round(tau_test + TAU_STEP, 6)
        if tau_test > 0.99:
            raise RuntimeError('no threshold keeps every test site below the size limit')
    members = {}
    for i, r in enumerate(root):
        members.setdefault(int(r), []).append(i)

    y = np.array([labels[n] for n in names])
    fold, site = [0] * len(names), [''] * len(names)
    load = np.zeros((FOLDS, 2))  # test fire, test no-fire per fold
    joined, spread, unlinked = 0, 0, []
    for group in members.values():
        best = max(group, key=lambda i: (cross[i].max(), -i))
        j = int(cross[best].argmax())
        if cross[best, j] < tau:
            unlinked.append(group)
            continue
        reached = {fold_of[int(k)] for i in group for k in np.flatnonzero(cross[i] >= tau)}
        spread += len(reached) > 1
        joined += len(group)
        for i in group:
            fold[i], site[i] = fold_of[j], site_of[j]
        load[fold_of[j]] += (int(y[group].sum()), len(group) - int(y[group].sum()))
    joined_load = load.astype(int).tolist()
    total = np.array([y.sum(), len(y) - y.sum()], dtype=float)
    for group in sorted(unlinked, key=lambda g: (-len(g), min(names[i] for i in g))):
        add = np.array([y[group].sum(), len(group) - y[group].sum()], dtype=float)
        # The fold where this site's fire and no-fire images raise the squared fold shares least: a site goes where its
        # classes are scarce, also when joined sites already overfill another fold with one class.
        k = min(range(FOLDS), key=lambda d: (float((((load[d] + add) / total) ** 2 - (load[d] / total) ** 2).sum()), d))
        name = f'{SOURCE}:' + min(names[i] for i in group)
        for i in group:
            fold[i], site[i] = k, name
        load[k] += add

    out_rows = [{'file': f'images/{n}', 'label': int(labels[n]), 'boxes': [], 'role': 'exam' if labels[n] else 'train',
                 'source': SOURCE, 'video': site[i], 'image_id': n, 'size': sizes[n], 'augment': False,
                 'sha256': sha256_file(a.testset / 'images' / n), 'fold': int(fold[i])} for i, n in enumerate(names)]
    result = {
        'schema': SCHEMA, 'source': 'preliminary test set (testA) with the released image-level labels',
        'labels_sha256': sha256_file(a.testset / 'labels.json'), 'rows_sha256': ROWS_SHA,
        'rule': 'no-fire rows train (no boxes, no greyscale copies); fire rows are exam-only; folds as in the docstring',
        'tau_official': tau, 'tau_test': tau_test, 'test_max_share': TEST_MAX_SHARE,
        'official_sites_reproduced': official_sites_reproduced, 'exif_rotated': int(rotated),
        'test_sites': len(members), 'largest_test_sites': sorted((len(g) for g in members.values()), reverse=True)[:10],
        'images_joining_official_sites': joined, 'joined_sites_reaching_several_official_folds': spread,
        'fold_test_fire_nofire_joined': joined_load, 'fold_test_fire_nofire': load.astype(int).tolist(),
        'rows': out_rows}
    tmp = a.out.with_name(f'.{a.out.name}.tmp')
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    tmp.rename(a.out)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
