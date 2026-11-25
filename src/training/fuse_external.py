"""Nested estimate and freeze of a fusion fitted on the official rows plus external training rows.

Out-of-fold signals come from score_fold.py --extra-rows: every official row and every external row of
finals_testset_rows.py is scored once, by the models of its own held-out site fold. The fusion and its cutoff are
fitted on the official rows and the external rows of role 'train' (preliminary test no-fire images). Rows of role
'exam' (preliminary test fire images) are only scored: no fusion or cutoff is fitted on them.

compare  For each cutoff rule (youden: max Recall - FPR; f1: max F1; both on cross-fitted fused scores of the fitted
         rows), the nested estimate: outer fold k is scored by a fusion and cutoff fitted on the other folds. Reports
         the official rows and the external rows, and a paired bootstrap over external sites of the external F1
         against frozen baselines (per_image.csv of the preliminary-test evaluation).
         Round-6 rule, fixed before any round-6 score existed: take the cutoff rule with the higher nested external F1
         (ties: youden). Adopt when its nested external F1 >= the baseline's F1 + F1_MARGIN, the 2.5% bootstrap quantile
         of the F1 difference is > 0, and its nested official recall >= the baseline's nested official recall
         - RECALL_TOLERANCE.
freeze   Fit the fusion on all fitted rows with one cutoff rule; write fusion.json and a receipt.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finals_crossfit as cf  # noqa: E402

FEATURES = ['c1920', 'global1920', 'zoom', 'lora', 'lora_tile', 'lora_tile6x4', 'siglip_crop', 'siglip_whole', 'detector']
F1_MARGIN = 0.02
RECALL_TOLERANCE = 0.02
DRAWS, SEED = 2000, 20261123


def load(a):
    rows = cf.load_rows(a.dataset)
    sites = cf.load_sites(a.sites, rows)
    spec = cf.load_external(a.rows)
    ext = spec['rows']
    keys = [r['file'] for r in rows] + [f"{r['source']}:{r['file']}" for r in ext]
    y = np.array([int(r['label']) for r in rows] + [int(r['label']) for r in ext])
    fold = np.array([sites['rows'][r['file']]['fold'] for r in rows] + [int(r['fold']) for r in ext])
    site = np.array([f"official:{sites['rows'][r['file']]['site']}" for r in rows] + [f"external:{r['video']}" for r in ext])
    role = np.array(['official'] * len(rows) + [r['role'] for r in ext])
    family = np.array(['official'] * len(rows) + [family_of(r['image_id']) for r in ext])
    if set(role.tolist()) - {'official', 'train', 'exam'} or len(set(keys)) != len(keys):
        raise ValueError('unexpected roles or repeated keys')
    if (y[role == 'train'] != 0).any() or (y[role == 'exam'] != 1).any():
        raise ValueError('external training rows must be no-fire and exam rows fire')
    index = {k: i for i, k in enumerate(keys)}
    x = np.full((len(keys), len(FEATURES)), np.nan)
    for k in range(cf.FOLDS):
        part = json.loads((a.oof / f'oof-{k}.json').read_bytes())
        if part.get('schema') != cf.SCORES_SCHEMA or part['subset'] != f'fold:{k}':
            raise ValueError(f'oof-{k}.json does not hold fold {k} signals')
        cols = cf.columns(part, FEATURES)
        for name, values in part['scores'].items():
            i = index[name]
            if fold[i] != k or not np.isnan(x[i]).all():
                raise ValueError(f'{name} is scored outside its own held-out fold')
            if part['labels'][name] != y[i]:
                raise ValueError(f'{name}: label differs from the rows')
            x[i] = [values[j] for j in cols]
    if not np.isfinite(x).all():
        raise ValueError('rows without out-of-fold signals')
    return keys, x, y, fold, site, role, family


def family_of(image_id):
    stem = Path(image_id).stem
    return 'hex' if re.fullmatch('[0-9a-f]{32}', stem) else stem.rsplit('_', 1)[0]


def best_cut(scores, labels, rule):
    """The cutoff (one of the scores) with the best rule value; ties: fewer false positives, then the higher cutoff."""
    order = np.argsort(-scores, kind='stable')
    s, pos = scores[order], labels[order].astype(bool)
    tp, fp = np.cumsum(pos), np.cumsum(~pos)
    last = np.r_[s[1:] != s[:-1], True]
    tp, fp, t = tp[last], fp[last], s[last]
    p, n = pos.sum(), (~pos).sum()
    value = tp / p - fp / n if rule == 'youden' else 2 * tp / (2 * tp + fp + (p - tp))
    return float(t[np.lexsort((t, -fp, value))[-1]])


def fused(coef, bias, x):
    return np.array(cf.fused(coef, bias, x))


def procedure(x, y, fold, rule):
    """Fusion on every given row; cutoff from the scores of fusions that did not see the scored site fold."""
    inner = np.empty(len(y))
    for k in sorted(set(fold.tolist())):
        held = fold == k
        coef, bias = cf.linear_fit(x[~held], y[~held])
        inner[held] = fused(coef, bias, x[held])
    cut = best_cut(inner, y, rule)
    coef, bias = cf.linear_fit(x, y)
    return coef, bias, cut, inner


def nested(x, y, fold, fit, rule):
    margin, params = np.empty(len(y)), {}
    for k in range(cf.FOLDS):
        train = fit & (fold != k)
        coef, bias, cut, _ = procedure(x[train], y[train], fold[train], rule)
        held = fold == k
        margin[held] = fused(coef, bias, x[held]) - cut
        params[str(k)] = dict(coef=coef, bias=bias, threshold=cut, rows=int(train.sum()))
    return margin, params


def summary(pred, y, scores=None):
    c = cf.counts(pred.astype(float), y, 0.5)
    out = cf.summary(c)
    if scores is not None and 0 < y.sum() < len(y):
        out['auc'] = cf.auc(scores, y)
    return out


def f1(pred, y):
    tp = int((pred & y).sum())
    return 2 * tp / (2 * tp + int((pred & ~y).sum()) + int((~pred & y).sum()))


def bootstrap(cand, base, y, groups, rng):
    diffs = []
    for _ in range(DRAWS):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        diffs.append(f1(cand[idx], y[idx]) - f1(base[idx], y[idx]))
    d = np.array(diffs)
    return {'f1_diff_mean': float(d.mean()), 'f1_diff_q025': float(np.quantile(d, .025)),
            'f1_diff_q975': float(np.quantile(d, .975)), 'P(f1_higher)': float((d > 0).mean())}


def cmd_compare(a, keys, x, y, fold, site, role, family):
    fit = role != 'exam'
    ext = role != 'official'
    yb = y.astype(bool)
    base_rows = {}
    with a.baselines.open(encoding='utf-8') as stream:
        for r in csv.DictReader(stream):
            base_rows[f"{a.source}:images/{r['name']}"] = r
    ext_keys = [keys[i] for i in np.flatnonzero(ext)]
    if set(ext_keys) != set(base_rows):
        raise ValueError('baseline per-image rows do not match the external rows')
    variants = [c.removesuffix('_fire') for c in next(iter(base_rows.values())) if c.endswith('_fire')]
    base_pred = {v: np.array([base_rows[k][f'{v}_fire'] == '1' for k in ext_keys]) for v in variants}
    if a.baseline not in base_pred:
        raise ValueError(f'no baseline {a.baseline} in {a.baselines}')
    ye = yb[ext]
    if any(int(base_rows[k]['label']) != int(y[i]) for k, i in zip(ext_keys, np.flatnonzero(ext), strict=True)):
        raise ValueError('baseline labels differ from the rows')
    groups = [np.flatnonzero(site[ext] == s) for s in sorted(set(site[ext].tolist()))]
    report = {'rows': {r: int((role == r).sum()) for r in ('official', 'train', 'exam')}, 'external_sites': len(groups),
              'baselines': {v: summary(p, ye) for v, p in base_pred.items()}, 'rules': {}}
    margins = {}
    for rule in ('youden', 'f1'):
        margin, params = nested(x, y, fold, fit, rule)
        margins[rule] = margin
        pred = margin >= 0
        entry = {'official': summary(pred[~ext], yb[~ext], margin[~ext]),
                 'external': summary(pred[ext], ye, margin[ext]),
                 'external_by_family': {f: summary(pred[ext & (family == f)], yb[ext & (family == f)])
                                        for f in sorted(set(family[ext].tolist()))},
                 'fold_params': params}
        rng = np.random.default_rng(SEED)
        entry['bootstrap'] = {v: bootstrap(pred[ext], p, ye, groups, rng) for v, p in base_pred.items()}
        report['rules'][rule] = entry
    rule = max(('youden', 'f1'), key=lambda r: (report['rules'][r]['external']['f1'], r == 'youden'))
    chosen = report['rules'][rule]
    base_f1 = report['baselines'][a.baseline]['f1']
    checks = {'external_f1': chosen['external']['f1'] >= base_f1 + F1_MARGIN,
              'bootstrap_q025': chosen['bootstrap'][a.baseline]['f1_diff_q025'] > 0,
              'official_recall': chosen['official']['recall'] >= a.baseline_official_recall - RECALL_TOLERANCE}
    report['decision'] = {'rule': rule, 'baseline': a.baseline, 'baseline_external_f1': base_f1,
                          'baseline_official_recall': a.baseline_official_recall, 'checks': checks,
                          'adopt': all(checks.values()),
                          'statement': (f'cutoff rule with the higher nested external F1 (ties: youden); adopt when external '
                                        f'F1 >= {a.baseline} + {F1_MARGIN}, bootstrap 2.5% quantile of the F1 difference '
                                        f'> 0, official recall >= {a.baseline} - {RECALL_TOLERANCE}')}
    cf.write_new(a.report, report)
    with a.rows_out.open('x', encoding='utf-8', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['key', 'role', 'family', 'fold', 'site', 'label', *FEATURES, 'margin_youden', 'margin_f1'])
        for i, k in enumerate(keys):
            w.writerow([k, role[i], family[i], fold[i], site[i], y[i], *x[i].tolist(), margins['youden'][i], margins['f1'][i]])
    brief = {r: {s: {m: round(e[s][m], 4) for m in ('recall', 'fpr', 'f1')} for s in ('official', 'external')}
             for r, e in report['rules'].items()}
    print(json.dumps({'nested': brief, 'baselines': {v: round(s['f1'], 4) for v, s in report['baselines'].items()},
                      'decision': report['decision']}), flush=True)


def cmd_freeze(a, keys, x, y, fold, site, role, family):
    for path in (a.fusion, a.receipt):
        if path.exists():
            raise FileExistsError(path)
    fit = role != 'exam'
    coef, bias, cut, inner = procedure(x[fit], y[fit], fold[fit], a.rule)
    cf.write_new(a.fusion, {'features': FEATURES, 'coef': coef, 'bias': bias, 'threshold': cut})
    cf.write_new(a.receipt, {'schema': 'flamewatch.finals.fuse-external.v1', 'rule': a.rule, 'oof': str(a.oof),
                             'rows_file_sha256': cf.sha(a.rows), 'fitted_rows': int(fit.sum()),
                             'fitted_fire': int(y[fit].sum()), 'exam_rows_not_fitted': int((~fit).sum()),
                             'cross_fitted_counts': cf.summary(cf.counts(inner, y[fit], cut)),
                             'fusion_sha256': cf.sha(a.fusion)})
    print(json.dumps({'rule': a.rule, 'threshold': cut, 'coef': coef, 'bias': bias}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('compare', 'freeze'))
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--sites', type=Path, required=True)
    p.add_argument('--rows', type=Path, required=True, help='external rows (finals_testset_rows.py)')
    p.add_argument('--oof', type=Path, required=True, help='folder with oof-0.json ... oof-4.json from score_fold.py')
    p.add_argument('--baselines', type=Path, help='compare: per_image.csv with NAME_fire columns of frozen variants')
    p.add_argument('--source', default='testA', help='compare: source prefix of the external keys')
    p.add_argument('--baseline', help='compare: the variant the rule compares against')
    p.add_argument('--baseline-official-recall', type=float, help="compare: the baseline's nested official recall")
    p.add_argument('--report', type=Path, help='compare: JSON report')
    p.add_argument('--rows-out', type=Path, help='compare: per-row signals and nested margins (CSV)')
    p.add_argument('--rule', choices=('youden', 'f1'), help='freeze: the cutoff rule')
    p.add_argument('--fusion', type=Path, help='freeze: fusion.json to write')
    p.add_argument('--receipt', type=Path, help='freeze: receipt to write')
    a = p.parse_args()
    data = load(a)
    if a.command == 'compare':
        if None in (a.baselines, a.baseline, a.baseline_official_recall, a.report, a.rows_out):
            p.error('compare needs --baselines, --baseline, --baseline-official-recall, --report and --rows-out')
        cmd_compare(a, *data)
    else:
        if None in (a.rule, a.fusion, a.receipt):
            p.error('freeze needs --rule, --fusion and --receipt')
        cmd_freeze(a, *data)


if __name__ == '__main__':
    main()
