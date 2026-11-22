"""Score some branches (vitl, siglip, detector) of one weights folder on one held-out site fold.

Same schema as `finals_crossfit.py score`, but holding only the chosen branches' signals, so a retrained branch can
replace its columns in an existing out-of-fold table (see compare_fusion.py).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finals_crossfit as cf  # noqa: E402
from _paths import add_source_paths, resolve_layout  # noqa: E402

SIGNALS = {'vitl': ['c1920', 'global1920', 'zoom', 'lora'], 'siglip': ['siglip_crop', 'siglip_whole'], 'detector': ['detector']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--sites', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--fold', type=int, required=True)
    p.add_argument('--branches', required=True, help='comma list of vitl, siglip, detector')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--code', type=Path, help='inference code folder; default src/inference')
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    chosen = a.branches.split(',')
    if not chosen or set(chosen) - set(SIGNALS):
        p.error(f'--branches must name some of {sorted(SIGNALS)}')
    code, _, config = resolve_layout(None, a.code, None, None)
    add_source_paths(code)
    from image_views import decode
    from predictor import configure

    device = configure()
    branches = []
    for name in chosen:
        if name == 'vitl':
            from vitl_branch import ViTLBranch
            branches.append(ViTLBranch(a.weights, device))
        elif name == 'siglip':
            from siglip_branch import SigLIPBranch
            branches.append(SigLIPBranch(a.weights, device, config))
        else:
            from detector_branch import DetectorBranch
            branches.append(DetectorBranch(a.weights, device))
    rows = cf.load_rows(a.dataset)
    sites = cf.load_sites(a.sites, rows)
    members = [r for r in rows if sites['rows'][r['file']]['fold'] == a.fold]
    scores = {}
    for r in members:
        image = decode(a.dataset / r['file'])
        scores[r['file']] = [float(v) for b in branches for v in b.scores(image)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cf.write_new(a.out, dict(schema=cf.SCORES_SCHEMA, subset=f'fold:{a.fold}',
                             features=[s for name in chosen for s in SIGNALS[name]],
                             labels={r['file']: int(r['label']) for r in members}, scores=scores))
    print(json.dumps({'out': str(a.out), 'images': len(scores)}), flush=True)


if __name__ == '__main__':
    main()
