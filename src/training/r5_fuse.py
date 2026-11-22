"""Round-5 fuse: nested estimate of the baseline (R3p) and a candidate, a paired site bootstrap of the difference,
and the candidate's frozen fusion (fit on every out-of-fold row; cutoff = max Recall - FPR on cross-fitted scores).

usage: r5_fuse.py CANDIDATE_JSON FUSION_OUT RECEIPT_OUT
CANDIDATE_JSON: {"name": ..., "features": {feature: folder, ...}} in inference feature order.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finals_crossfit as cf  # noqa: E402
import r5_eval as ev  # noqa: E402


def stats(margin, y, idx):
    p = margin[idx] >= 0; t = y[idx] == 1
    tp, fp = (p & t).sum(), (p & ~t).sum(); fn, tn = (~p & t).sum(), (~p & ~t).sum()
    return tp / (tp + fn) - fp / (fp + tn), (tp + tn) / len(idx)


def main():
    spec = json.loads(Path(sys.argv[1]).read_text()); fusion_out, receipt_out = Path(sys.argv[2]), Path(sys.argv[3])
    for p in (fusion_out, receipt_out):
        if p.exists(): raise FileExistsError(p)
    rows, y, fold = ev.setup()
    sites = cf.load_sites(ev.DATASET / 'sites.json', rows)
    site = np.array([sites['rows'][r['file']]['site'] for r in rows])
    base = {f: ev.R2 for f in ev.F7}
    xb, xc = ev.matrix(base, rows, fold), ev.matrix(spec['features'], rows, fold)
    report = {}
    margins = {}
    for name, x in (('R3p', xb), (spec['name'], xc)):
        est, params, m = cf.nested(x, y, fold)
        est['accuracy'] = (est['tp'] + est['tn']) / len(y)
        report[name] = dict(nested=est, fold_params=params); margins[name] = m
    rng = np.random.default_rng(20261121)
    groups = {s: np.flatnonzero(site == s) for s in np.unique(site)}
    keys = list(groups)
    dj, da = [], []
    for _ in range(2000):
        idx = np.concatenate([groups[keys[i]] for i in rng.integers(len(keys), size=len(keys))])
        jb, ab = stats(margins['R3p'], y, idx); jc, ac = stats(margins[spec['name']], y, idx)
        dj.append(jc - jb); da.append(ac - ab)
    boot = {'J_diff_mean': float(np.mean(dj)), 'J_diff_q025': float(np.quantile(dj, .025)), 'J_diff_q975': float(np.quantile(dj, .975)),
            'P(J_diff>0)': float(np.mean(np.array(dj) > 0)),
            'acc_diff_mean': float(np.mean(da)), 'acc_diff_q025': float(np.quantile(da, .025)), 'acc_diff_q975': float(np.quantile(da, .975)),
            'P(acc_diff>0)': float(np.mean(np.array(da) > 0))}
    coef, bias, cut, inner = cf.procedure(xc, y, fold)
    config = {'features': [f.split('@')[0] for f in spec['features']], 'coef': coef, 'bias': bias, 'threshold': cut}
    fusion_out.write_text(json.dumps(config, indent=1) + '\n')
    receipt = dict(schema='flamewatch.r5.fuse.v1', candidate=spec, variants=report, paired_site_bootstrap=boot,
                   cross_fitted_counts=cf.summary(cf.counts(inner, y, cut)), fusion_sha256=cf.sha(fusion_out))
    receipt_out.write_text(json.dumps(receipt, indent=1) + '\n')
    print(json.dumps({k: {kk: v['nested'][kk] for kk in ('youden', 'accuracy', 'f1', 'tp', 'fp', 'fn', 'tn', 'auc')} for k, v in report.items()}))
    print(json.dumps(boot)); print(json.dumps(config))


if __name__ == '__main__':
    main()
