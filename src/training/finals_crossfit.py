"""Finals cross-fitting: score held-out site folds, then fix the fusion and its cutoff from out-of-fold signals.

score     run every branch of one weights folder on the official rows of one site fold, or on the
          external exam rows, and store the package's signals per image.
fuse      stack each training variant's out-of-fold signals over all 1,100 official images, estimate the
          variant by nested site-level cross-validation, pick a variant by --rule, and
          write fusion.json for it. The cutoff maximises Recall - FPR on cross-fitted fused scores.
evaluate  apply a frozen fusion.json to scored exam rows.

No preliminary test image, label, distribution or leaderboard result is read.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from _paths import add_source_paths, resolve_layout

ROWS_SHA = 'f3be1c822c0a29c8a4857727f1953adaa42d620f04626d31dbf5d7422907ab7d'
SITES_SCHEMA = 'flamewatch.finals.sites.v1'
EXTERNAL_SCHEMA = 'flamewatch.finals.external-rows.v1'
SCORES_SCHEMA = 'flamewatch.finals.scores.v1'
FOLDS = 5
# A candidate replaces the current choice only if its nested Youden J is higher by this margin.
MARGIN = 0.005
SMALL_SHARE = 6  # the "small calibration" comparison keeps sites whose hash is divisible by this number
LEARNED = ('siglip_heads.pt', 'vitl_heads.pt', 'fire_yolo.pt', 'rechecker.pt')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_new(path, value):
    """Write JSON to a new file; a crash never leaves a partial file under the final name."""
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=1, allow_nan=False)
        stream.write('\n')
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def load_rows(dataset):
    raw = (dataset / 'rows.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != ROWS_SHA:
        raise ValueError('unexpected canonical rows')
    return json.loads(raw)['rows']


def load_sites(path, rows):
    sites = json.loads(Path(path).read_bytes())
    if sites.get('schema') != SITES_SCHEMA or sites.get('rows_sha256') != ROWS_SHA:
        raise ValueError('sites file does not belong to rows.json')
    if set(sites['rows']) != {r['file'] for r in rows}:
        raise ValueError('sites file does not cover every official row')
    return sites


def load_external(path):
    spec = json.loads(Path(path).read_bytes())
    if spec.get('schema') != EXTERNAL_SCHEMA:
        raise ValueError('unexpected external rows schema')
    return spec


def linear_fit(x, y):
    mean = x.mean(0); scale = np.maximum(x.std(0), 1e-6); z = (x-mean)/scale
    def objective(w):
        logits = z @ w[:-1] + w[-1]
        residual = (expit(logits)-y)/len(y)
        return (np.mean(np.logaddexp(0, logits) - y*logits) + 0.025*(w[:-1] @ w[:-1]),
                np.r_[z.T @ residual + 0.05*w[:-1], residual.sum()])
    result = minimize(objective, np.zeros(x.shape[1]+1), jac=True, method='L-BFGS-B')
    if not result.success or not np.isfinite(result.x).all(): raise RuntimeError(str(result.message))
    coef = result.x[:-1] / scale
    return coef.tolist(), float(result.x[-1] - coef @ mean)


def fused(coef, bias, x):
    return np.array([math.fsum([bias, *(a*b for a, b in zip(coef, row, strict=True))]) for row in x])


def counts(scores, labels, threshold):
    p = np.asarray(scores) >= threshold; y = np.asarray(labels, dtype=bool)
    return dict(tp=int((p & y).sum()), fp=int((p & ~y).sum()), fn=int((~p & y).sum()), tn=int((~p & ~y).sum()))


def youden_key(t, scores, labels):
    # Recall minus false-positive rate does not depend on class prevalence. Ties: fewer false positives, then higher cutoff.
    c = counts(scores, labels, t)
    return c['tp']/(c['tp']+c['fn']) - c['fp']/(c['fp']+c['tn']), -c['fp'], t


def summary(c):
    tp, fp, fn, tn = c['tp'], c['fp'], c['fn'], c['tn']
    recall = tp/(tp+fn) if tp+fn else None
    fpr = fp/(fp+tn) if fp+tn else None
    return dict(c, recall=recall, fpr=fpr, precision=tp/(tp+fp) if tp+fp else 0.0,
                f1=2*tp/(2*tp+fp+fn) if tp else 0.0, youden=None if recall is None or fpr is None else recall-fpr)


def auc(scores, labels):
    labels = np.asarray(labels, dtype=bool)
    ranks = rankdata(scores)
    positives, negatives = labels.sum(), (~labels).sum()
    return float((ranks[labels].sum() - positives*(positives+1)/2) / (positives*negatives))


def procedure(x, y, fold):
    """Fusion on every given row; cutoff from scores of fusions that did not see the scored site fold."""
    inner = np.empty(len(y))
    for k in sorted(set(fold.tolist())):
        held = fold == k
        if set(y[~held].tolist()) != {0, 1}:
            raise ValueError(f'inner fold {k} leaves a single class for fitting')
        coef, bias = linear_fit(x[~held], y[~held])
        inner[held] = fused(coef, bias, x[held])
    cut = max(set(inner.tolist()), key=lambda t: youden_key(t, inner, y))
    coef, bias = linear_fit(x, y)
    return coef, bias, float(cut), inner


def nested(x, y, fold, keep=None):
    """Outer site folds score the whole procedure; keep limits which training rows the procedure may use.

    Returns the pooled estimate, each outer fold's fitted parameters, and every row's fused score minus its
    outer fold's cutoff (fire when >= 0)."""
    total = dict(tp=0, fp=0, fn=0, tn=0); margin = np.empty(len(y)); params = {}
    for k in range(FOLDS):
        held = fold == k
        train = ~held if keep is None else (~held & keep)
        coef, bias, cut, _ = procedure(x[train], y[train], fold[train])
        scores = fused(coef, bias, x[held])
        margin[held] = scores - cut
        for key, value in counts(scores, y[held], cut).items():
            total[key] += value
        params[str(k)] = dict(coef=coef, bias=bias, threshold=cut, rows=int(train.sum()))
    return dict(summary(total), auc=auc(margin, y)), params, margin


def cmd_score(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    weights = args.weights.resolve()
    code, weights, config = resolve_layout(args.package, args.code, args.weights, args.config)
    add_source_paths(code)
    from image_views import decode
    from predictor import FEATURES, Branches
    if args.subset == 'exam':
        spec = load_external(args.extra_rows)
        members = [(r['file'], args.extra_data / r['file'], r['label']) for r in spec['rows'] if r['role'] == 'exam']
    else:
        k = int(args.subset.removeprefix('fold:'))
        rows = load_rows(args.dataset); sites = load_sites(args.sites, rows)
        members = [(r['file'], args.dataset / r['file'], r['label']) for r in rows if sites['rows'][r['file']]['fold'] == k]
    if not members:
        raise ValueError(f'no rows in {args.subset}')
    branches = Branches(weights, config)
    scores = {name: [float(v) for v in branches.scores(decode(path))] for name, path, _ in members}
    write_new(args.out, dict(schema=SCORES_SCHEMA, subset=args.subset, features=list(FEATURES),
                             weights={n: sha(weights / n) for n in LEARNED},
                             labels={name: int(label) for name, _, label in members}, scores=scores))
    print(json.dumps(dict(out=str(args.out), subset=args.subset, images=len(scores))), flush=True)


def columns(part, features):
    """Indices of the requested signals in a scores file, which may hold more signals than one variant uses."""
    missing = [f for f in features if f not in part['features']]
    if missing:
        raise ValueError(f'scores lack signals {missing}')
    return [part['features'].index(f) for f in features]


def stack(folder, rows, fold, features):
    index = {r['file']: i for i, r in enumerate(rows)}
    x = np.full((len(rows), len(features)), np.nan)
    for k in range(FOLDS):
        part = json.loads((folder / f'oof-{k}.json').read_bytes())
        if part.get('schema') != SCORES_SCHEMA or part['subset'] != f'fold:{k}':
            raise ValueError(f'{folder}/oof-{k}.json does not hold fold {k} signals')
        keep = columns(part, features)
        for name, values in part['scores'].items():
            i = index[name]
            if fold[i] != k or not np.isnan(x[i]).all():
                raise ValueError(f'{name} is scored outside its own held-out fold')
            x[i] = [values[j] for j in keep]
    if np.isnan(x).any() or not np.isfinite(x).all():
        raise ValueError(f'{folder} misses out-of-fold signals')
    return x


def parse_variant(spec):
    """NAME=FOLDER, or NAME=FOLDER:-SIGNAL[,SIGNAL...] for the same scores without those signals."""
    name, rest = spec.split('=', 1)
    folder, _, drop = rest.partition(':-')
    features = json.loads((Path(folder) / 'oof-0.json').read_bytes())['features']
    drops = [d for d in drop.split(',') if d]
    missing = [d for d in drops if d not in features]
    if missing:
        raise ValueError(f'{spec}: no signal {missing}')
    return name, Path(folder), [f for f in features if f not in drops]


def cmd_fuse(args):
    for path in (args.fusion, args.receipt):
        if path.exists():
            raise FileExistsError(path)
    rows = load_rows(args.dataset); sites = load_sites(args.sites, rows)
    specs = [parse_variant(s) for s in args.variant]
    base = specs[0][0]
    if len({n for n, _, _ in specs}) != len(specs):
        raise ValueError('variant names must be unique')
    y = np.array([int(r['label']) for r in rows])
    fold = np.array([sites['rows'][r['file']]['fold'] for r in rows])
    keep = np.array([int.from_bytes(hashlib.sha256(f"finals-r1-small/{sites['rows'][r['file']]['site']}".encode()).digest()[:8], 'big')
                     % SMALL_SHARE == 0 for r in rows])
    features = {name: f for name, _, f in specs}
    variants = {name: stack(folder, rows, fold, f) for name, folder, f in specs}
    report = {}
    for name, x in variants.items():
        estimate, params, _ = nested(x, y, fold)
        entry = dict(features=features[name], nested=estimate, fold_params=params)
        try:
            entry['small_calibration'] = nested(x, y, fold, keep)[0]
        except (ValueError, RuntimeError) as error:
            entry['small_calibration'] = dict(error=str(error))
        report[name] = entry
    exam = {}
    for spec in args.exam or ():
        name, path = spec.split('=', 1)
        part = json.loads(Path(path).read_bytes())
        if part.get('schema') != SCORES_SCHEMA or part['subset'] != 'exam':
            raise ValueError(f'{path} does not hold exam signals')
        p = report[name]['fold_params']['0']; keep_cols = columns(part, features[name])
        names = sorted(part['scores'])
        scores = fused(p['coef'], p['bias'], [[part['scores'][n][j] for j in keep_cols] for n in names])
        labels = [part['labels'][n] for n in names]
        exam[name] = dict(summary(counts(scores, labels, p['threshold'])),
                          note='fold-0 models with the fusion and cutoff fitted on folds 1-4')
    # Candidates in the order given, the baseline first. superior (rounds 1-2): a candidate must beat the baseline by
    # MARGIN, and a later one must also beat an earlier qualifying one by MARGIN. noninferior (round 3): candidates
    # are listed from the most to the least expensive, and a later one replaces the current choice when its J is at
    # most MARGIN below the baseline. Both keep the fold-0 exam Youden within the tolerance of the baseline.
    j = {name: report[name]['nested']['youden'] for name in report}
    tolerance = args.exam_tolerance
    chosen = base
    for name, _, _ in specs[1:]:
        exam_ok = tolerance is None or (name in exam and base in exam and exam[name]['youden'] >= exam[base]['youden'] - tolerance)
        if args.rule == 'superior':
            qualifies = j[name] >= j[base] + MARGIN and (chosen == base or j[name] >= j[chosen] + MARGIN)
        else:
            qualifies = j[name] >= j[base] - MARGIN
        if exam_ok and qualifies:
            chosen = name
    coef, bias, cut, inner = procedure(variants[chosen], y, fold)
    config = {'features': features[chosen], 'coef': coef, 'bias': bias, 'threshold': cut}
    write_new(args.fusion, config)
    order = [n for n, _, _ in specs[1:]]
    rule = ((f'candidates in order {order}: nested Youden J >= {base} + {MARGIN} and >= the current choice + {MARGIN}'
             if args.rule == 'superior' else
             f'cheaper candidates in order {order}: the last with nested Youden J >= {base} - {MARGIN}')
            + ('' if tolerance is None else f'; fold-0 exam Youden >= {base} - {tolerance}')
            + '; cutoff = max(Recall - FPR) on cross-fitted fused scores')
    receipt = dict(schema='flamewatch.finals.crossfit-fuse.v2', images=len(rows), fire=int(y.sum()), no_fire=int(len(y)-y.sum()),
                   folds=FOLDS, sites=sites['sites'], site_tau=sites['tau'], fold_sizes=sites['folds'], rule=rule,
                   small_calibration_rule=f'training folds limited to sites with hash % {SMALL_SHARE} == 0',
                   variants=report, exam=exam, chosen=chosen, threshold=cut,
                   cross_fitted_counts=summary(counts(inner, y, cut)), fusion_sha256=sha(args.fusion))
    write_new(args.receipt, receipt)
    print(json.dumps(dict(chosen=chosen, threshold=cut, nested={k: v['nested'] for k, v in report.items()}, exam=exam)), flush=True)


def cmd_evaluate(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    config = json.loads(args.fusion.read_bytes()); part = json.loads(args.scores.read_bytes())
    if part.get('schema') != SCORES_SCHEMA:
        raise ValueError(f'{args.scores} does not hold scores')
    keep_cols = columns(part, config['features']); names = sorted(part['scores'])
    scores = fused(config['coef'], config['bias'], [[part['scores'][n][j] for j in keep_cols] for n in names])
    result = dict(summary(counts(scores, [part['labels'][n] for n in names], config['threshold'])),
                  subset=part['subset'], fusion_sha256=sha(args.fusion), weights=part['weights'])
    write_new(args.out, result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    score = sub.add_parser('score', help='score one held-out site fold or the external exam')
    score.add_argument('--dataset', type=Path, required=True)
    score.add_argument('--package', type=Path, help='finals package; optional when --code/--config are given')
    score.add_argument('--code', type=Path, help='inference code folder; default src/inference')
    score.add_argument('--config', type=Path, help='frozen JSON configuration; default config/')
    score.add_argument('--weights', type=Path, required=True); score.add_argument('--subset', required=True, help='fold:K or exam')
    score.add_argument('--sites', type=Path); score.add_argument('--extra-rows', type=Path); score.add_argument('--extra-data', type=Path)
    score.add_argument('--out', type=Path, required=True)
    fuse = sub.add_parser('fuse', help='nested estimate, variant choice and the frozen fusion')
    fuse.add_argument('--dataset', type=Path, required=True); fuse.add_argument('--sites', type=Path, required=True)
    fuse.add_argument('--variant', action='append', required=True,
                      help='NAME=folder with oof-0.json … oof-4.json, or NAME=folder:-SIGNAL[,SIGNAL…]; the first is the baseline')
    fuse.add_argument('--exam', action='append', help='NAME=exam scores from that variant\'s fold-0 models')
    fuse.add_argument('--exam-tolerance', type=float, help='a candidate\'s fold-0 exam Youden may fall at most this far below the baseline')
    fuse.add_argument('--rule', choices=('superior', 'noninferior'), default='superior',
                      help='superior: candidates must beat the baseline by MARGIN; noninferior: cheaper candidates may trail it by MARGIN')
    fuse.add_argument('--fusion', type=Path, required=True); fuse.add_argument('--receipt', type=Path, required=True)
    evaluate = sub.add_parser('evaluate', help='apply a frozen fusion to scored exam rows')
    evaluate.add_argument('--fusion', type=Path, required=True); evaluate.add_argument('--scores', type=Path, required=True)
    evaluate.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'score':
        if args.subset != 'exam' and not args.subset.startswith('fold:'):
            parser.error('--subset must be fold:K or exam')
        if args.subset == 'exam' and (args.extra_rows is None or args.extra_data is None):
            parser.error('exam scoring needs --extra-rows and --extra-data')
        if args.subset != 'exam' and args.sites is None:
            parser.error('fold scoring needs --sites')
        cmd_score(args)
    elif args.command == 'fuse':
        if len(args.variant) < 2:
            parser.error('fuse compares a baseline with at least one candidate')
        cmd_fuse(args)
    else:
        cmd_evaluate(args)


if __name__ == '__main__':
    main()
