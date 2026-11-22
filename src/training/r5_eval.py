"""Nested site-level estimate of fusion variants assembled from signals of different rounds.

Each variant: name -> {feature: folder}. Every folder holds oof-0..4.json (finals_crossfit / r5_score schema);
a feature is read from its folder. The baseline R3p is every feature from round 2's out-of-fold table.
Usage: r5_eval.py variants.json  (a JSON object {name: {feature: folder}}), prints one line per variant.

FLAMEWATCH_DATASET and FLAMEWATCH_BASELINE_OOF override the dataset folder and the baseline's out-of-fold folder.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finals_crossfit as cf  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATASET = Path(os.environ.get('FLAMEWATCH_DATASET', ROOT / 'data' / 'dataset'))
R2 = os.environ.get('FLAMEWATCH_BASELINE_OOF', '/root/autodl-tmp/flamewatch-finals-r2/oof/R2')
F7 = ['c1920', 'global1920', 'zoom', 'lora', 'siglip_crop', 'siglip_whole', 'detector']


def setup():
    rows = cf.load_rows(DATASET); sites = cf.load_sites(DATASET / 'sites.json', rows)
    y = np.array([r['label'] for r in rows]); fold = np.array([sites['rows'][r['file']]['fold'] for r in rows])
    return rows, y, fold


def matrix(spec, rows, fold):
    cols = []
    for feat, folder in spec.items():
        name = feat.split('@')[0]  # allow "detector@new" to use the same signal name twice
        folders = folder if isinstance(folder, list) else [folder]
        cols.append(np.mean([cf.stack(Path(f), rows, fold, [name])[:, 0] for f in folders], 0))
    return np.stack(cols, 1)


def evaluate(spec, rows, y, fold):
    x = matrix(spec, rows, fold)
    est, params, margin = cf.nested(x, y, fold)
    acc = (est['tp'] + est['tn']) / len(y)
    return dict(J=round(est['youden'], 4), acc=round(acc, 4), f1=round(est['f1'], 4), fp=est['fp'], fn=est['fn'],
                auc=round(est['auc'], 4), feat_auc=[round(cf.auc(x[:, i], y), 3) for i in range(x.shape[1])])


def main():
    variants = json.loads(Path(sys.argv[1]).read_text())
    rows, y, fold = setup()
    for name, spec in variants.items():
        full = {f: R2 for f in F7} if spec.pop('_base', True) else {}
        full.update(spec)
        try:
            print(name, json.dumps(evaluate(full, rows, y, fold)), flush=True)
        except Exception as e:  # noqa: BLE001
            print(name, 'ERROR', e, flush=True)


if __name__ == '__main__':
    main()
