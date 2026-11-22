"""Compare fusion variants built from out-of-fold signals of different trainings, and freeze the chosen one.

A spec file maps each variant to its signals: {"VARIANT": {"SIGNAL": FOLDER or [FOLDER, ...], ...}, ...}. Every FOLDER
holds oof-0.json ... oof-4.json (finals_crossfit.py score or score_fold.py); a list averages the folders' values.
The signal order of a variant is its fusion.json feature order.

compare  nested site-level estimate of every variant (the procedure of finals_crossfit.py); with --baseline also
         a paired bootstrap over sites of each variant's accuracy and Youden J against the baseline.
freeze   fit the fusion of one variant on all out-of-fold rows, cutoff = max(Recall - FPR) on cross-fitted scores,
         and write fusion.json plus a receipt.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finals_crossfit as cf  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def load(dataset, sites_file):
    rows = cf.load_rows(dataset)
    sites = cf.load_sites(sites_file, rows)
    y = np.array([r['label'] for r in rows])
    fold = np.array([sites['rows'][r['file']]['fold'] for r in rows])
    site = np.array([sites['rows'][r['file']]['site'] for r in rows])
    return rows, y, fold, site


def matrix(signals, rows, fold):
    cols = []
    for name, folders in signals.items():
        folders = folders if isinstance(folders, list) else [folders]
        cols.append(np.mean([cf.stack(Path(f), rows, fold, [name])[:, 0] for f in folders], 0))
    return np.stack(cols, 1)


def estimate(x, y, fold):
    est, params, margin = cf.nested(x, y, fold)
    est['accuracy'] = (est['tp'] + est['tn']) / len(y)
    return est, params, margin


def paired_bootstrap(base, other, y, site, draws=2000, seed=20261121):
    def stats(margin, idx):
        p, t = margin[idx] >= 0, y[idx] == 1
        tp, fp, fn, tn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum(), (~p & ~t).sum()
        return tp / (tp + fn) - fp / (fp + tn), (tp + tn) / len(idx)

    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(site == s) for s in np.unique(site)]
    dj, da = [], []
    for _ in range(draws):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        (jb, ab), (jo, ao) = stats(base, idx), stats(other, idx)
        dj.append(jo - jb)
        da.append(ao - ab)
    dj, da = np.array(dj), np.array(da)
    return {'accuracy_diff': float(da.mean()), 'accuracy_diff_q025': float(np.quantile(da, .025)),
            'P(accuracy_higher)': float((da > 0).mean()), 'youden_diff': float(dj.mean()),
            'youden_diff_q025': float(np.quantile(dj, .025)), 'P(youden_higher)': float((dj > 0).mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('compare', 'freeze'))
    p.add_argument('spec', type=Path)
    p.add_argument('--dataset', type=Path, default=ROOT / 'data' / 'dataset')
    p.add_argument('--sites', type=Path, help='default <dataset>/sites.json')
    p.add_argument('--baseline', help='compare: variant the others are bootstrapped against')
    p.add_argument('--variant', help='freeze: the variant to freeze')
    p.add_argument('--fusion', type=Path, help='freeze: fusion.json to write')
    p.add_argument('--receipt', type=Path, help='freeze: receipt to write')
    a = p.parse_args()
    variants = json.loads(a.spec.read_text())
    rows, y, fold, site = load(a.dataset, a.sites or a.dataset / 'sites.json')

    if a.command == 'compare':
        margins = {}
        for name, signals in variants.items():
            est, _, margins[name] = estimate(matrix(signals, rows, fold), y, fold)
            print(name, json.dumps({k: round(est[k], 4) for k in ('accuracy', 'f1', 'youden', 'auc')}
                                   | {k: est[k] for k in ('fp', 'fn')}), flush=True)
        if a.baseline:
            for name in variants:
                if name != a.baseline:
                    print(f'{name} vs {a.baseline}', json.dumps(paired_bootstrap(margins[a.baseline], margins[name], y, site)))
        return

    if not (a.variant and a.fusion and a.receipt):
        p.error('freeze needs --variant, --fusion and --receipt')
    for path in (a.fusion, a.receipt):
        if path.exists():
            raise FileExistsError(path)
    signals = variants[a.variant]
    x = matrix(signals, rows, fold)
    est, params, _ = estimate(x, y, fold)
    coef, bias, cut, inner = cf.procedure(x, y, fold)
    cf.write_new(a.fusion, {'features': list(signals), 'coef': coef, 'bias': bias, 'threshold': cut})
    cf.write_new(a.receipt, dict(schema='flamewatch.fusion-freeze.v1', variant=a.variant, signals=signals,
                                 nested=est, fold_params=params, cross_fitted_counts=cf.summary(cf.counts(inner, y, cut)),
                                 fusion_sha256=cf.sha(a.fusion)))
    print(json.dumps({'variant': a.variant, 'threshold': cut, 'nested': est}), flush=True)


if __name__ == '__main__':
    main()
