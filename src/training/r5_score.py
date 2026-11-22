"""Score selected branches (vitl / siglip / detector) of one weights folder on one held-out site fold.

Writes the same schema as finals_crossfit.py score, but with only the chosen branches' signals, so a round can
replace single signals of an earlier round's out-of-fold table.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_source_paths, resolve_layout  # noqa: E402
import finals_crossfit as cf  # noqa: E402

NAMES = {'vitl': ['c1920', 'global1920', 'zoom', 'lora'], 'siglip': ['siglip_crop', 'siglip_whole'], 'detector': ['detector']}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--sites', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--fold', type=int, required=True)
    p.add_argument('--branches', required=True, help='comma list of vitl,siglip,detector')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--code', type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    code, _, config = resolve_layout(None, a.code, None, None)
    add_source_paths(code)
    from predictor import configure
    from image_views import decode
    device = configure()
    chosen = a.branches.split(',')
    objs = []
    for b in chosen:
        if b == 'vitl':
            import vitl_branch
            NAMES['vitl'] = list(getattr(vitl_branch, 'FEATURE_NAMES', NAMES['vitl']))
            objs.append(vitl_branch.ViTLBranch(a.weights, device))
        elif b == 'siglip':
            from siglip_branch import SigLIPBranch; objs.append(SigLIPBranch(a.weights, device, config))
        elif b == 'detector':
            from detector_branch import DetectorBranch; objs.append(DetectorBranch(a.weights, device))
        else:
            raise ValueError(b)
    rows = cf.load_rows(a.dataset); sites = cf.load_sites(a.sites, rows)
    members = [r for r in rows if sites['rows'][r['file']]['fold'] == a.fold]
    scores = {}
    for r in members:
        im = decode(a.dataset / r['file'])
        scores[r['file']] = [float(v) for o in objs for v in o.scores(im)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cf.write_new(a.out, dict(schema=cf.SCORES_SCHEMA, subset=f'fold:{a.fold}', features=[n for b in chosen for n in NAMES[b]],
                             labels={r['file']: int(r['label']) for r in members}, scores=scores))
    print(json.dumps({'out': str(a.out), 'images': len(scores)}), flush=True)


if __name__ == '__main__':
    main()
