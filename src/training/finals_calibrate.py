"""Fit the frozen fusion on calibration groups, choose its cutoff from grouped out-of-fold scores, audit once."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from _paths import add_source_paths, resolve_layout

FOLDS = 5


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


def score(coef,bias,row):
    return math.fsum([bias, *(a*b for a,b in zip(coef,row,strict=True))])


def counts(scores, labels, threshold):
    p = np.asarray(scores) >= threshold; y = np.asarray(labels, dtype=bool)
    return dict(tp=int((p & y).sum()), fp=int((p & ~y).sum()), fn=int((~p & y).sum()), tn=int((~p & ~y).sum()))


def youden_key(t, scores, labels):
    # Recall minus false-positive rate does not depend on class prevalence. Ties: fewer false positives, then higher cutoff.
    c = counts(scores, labels, t)
    return c['tp']/(c['tp']+c['fn']) - c['fp']/(c['fp']+c['tn']), -c['fp'], t


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True); parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--package',type=Path,help='finals package with 01-代码 and 02-权重; optional when --code/--weights/--config are given')
    parser.add_argument('--code',type=Path,help='inference code folder; default src/inference (or <package>/01-代码/inference)')
    parser.add_argument('--weights',type=Path,help='folder holding the weights that receives fusion.json; default dist/weights')
    parser.add_argument('--config',type=Path,help='frozen JSON configuration; default config/ (or <package>/02-权重)')
    args=parser.parse_args()
    code,weights,config=resolve_layout(args.package,args.code,args.weights,args.config); output=weights/'fusion.json'
    if output.exists() or args.receipt.exists(): raise FileExistsError('calibration already exists; use a fresh run namespace')
    raw=(args.dataset/'rows.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!='f3be1c822c0a29c8a4857727f1953adaa42d620f04626d31dbf5d7422907ab7d': raise ValueError('unexpected canonical rows')
    rows=json.loads(raw)['rows']; add_source_paths(code)
    from predictor import FEATURES, Branches
    from image_views import decode
    branch=Branches(weights,config)
    def evaluate(members):
        x = np.array([branch.scores(decode(args.dataset/r['file'])) for r in members]); y=np.array([r['label'] for r in members])
        if set(y.tolist())!={0,1}: raise ValueError('calibration/audit subgroup lacks a class')
        return x,y
    calibration=[r for r in rows if r['split']=='calibrate']
    x,y=evaluate(calibration); fold=np.array([int.from_bytes(hashlib.sha256(f"finals-oof/{r['group']}".encode()).digest()[:8],'big')%FOLDS for r in calibration])
    oof=np.empty(len(y))
    for k in range(FOLDS):
        held=fold==k
        if not held.any() or set(y[~held].tolist())!={0,1}: raise ValueError(f'fold {k} cannot be fitted')
        c,b=linear_fit(x[~held],y[~held]); oof[held]=[score(c,b,v) for v in x[held]]
    coeff,bias=linear_fit(x,y)
    cut=max(set(oof.tolist()),key=lambda t:youden_key(t,oof,y)); config={'features':list(FEATURES),'coef':coeff,'bias':bias,'threshold':cut}
    # Decisions are frozen before the audit images are opened. The audit cannot change the parameters.
    with output.open('x',encoding='utf-8') as f: json.dump(config,f,indent=2,allow_nan=False);f.write('\n')
    a_x,a_y=evaluate([r for r in rows if r['split']=='audit']); a_s=[score(coeff,bias,r) for r in a_x]
    receipt={'fit_images':len(x),'oof_folds':FOLDS,'threshold_rule':'max(recall - false_positive_rate) on grouped out-of-fold scores',
             'oof_counts':counts(oof,y,cut),
             'audit_images':len(a_x),'audit_counts':counts(a_s,a_y,cut),'threshold':cut,
             'fusion_sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
    with args.receipt.open('x',encoding='utf-8') as f: json.dump(receipt,f,indent=2); f.write('\n')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__': main()
