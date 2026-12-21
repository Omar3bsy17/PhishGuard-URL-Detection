"""Frozen score-distribution diagnostic for PhishGuard.
Run from project root: python run_lr_score_distribution_diagnostic.py
Scores existing LR C=10 and original RF; fits nothing and selects no thresholds.
"""
from datetime import datetime
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src.data import DATA, VALID, TEST, read, inputs
from src.predict import FEATURES, load_bundle

ROOT = Path(__file__).resolve().parent
LR_PATH = ROOT / 'runs' / 'lr-validation-20261221-154607' / 'models' / 'LR_L2_balanced_C10.joblib'
LR_THRESHOLD = 0.769
CHUNK = 5000


def phishing_probability(model, x):
    classes = list(model.classes_) if hasattr(model, 'classes_') else list(model.named_steps['logisticregression'].classes_)
    return model.predict_proba(x)[:, classes.index(0)]


def summarize(split, source, label, model_name, scores, threshold):
    scores = np.asarray(scores, dtype=float)
    pred = scores >= threshold
    positive = label == 0
    n = len(scores)
    tp = int(np.sum(pred & positive)); fp = int(np.sum(pred & ~positive))
    fn = int(np.sum(~pred & positive)); tn = int(np.sum(~pred & ~positive))
    return {
        'split': split, 'source': source, 'class': 'phishing' if int(label[0]) == 0 else 'legitimate',
        'model': model_name, 'rows': n, 'threshold': threshold,
        'score_mean': float(scores.mean()), 'score_std': float(scores.std()),
        'score_min': float(scores.min()), 'score_p01': float(np.quantile(scores, .01)),
        'score_p05': float(np.quantile(scores, .05)), 'score_p25': float(np.quantile(scores, .25)),
        'score_median': float(np.quantile(scores, .50)), 'score_p75': float(np.quantile(scores, .75)),
        'score_p95': float(np.quantile(scores, .95)), 'score_p99': float(np.quantile(scores, .99)),
        'score_max': float(scores.max()), 'flagged_rate': float(pred.mean()),
        'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
    }


def main():
    if not LR_PATH.is_file():
        raise FileNotFoundError(f'Missing LR bundle: {LR_PATH}')
    lr_bundle = joblib.load(LR_PATH)
    if lr_bundle.get('name') != 'LR_L2_balanced_C10' or lr_bundle.get('features') != FEATURES:
        raise ValueError('LR bundle identity or feature order mismatch.')
    rf_bundle = load_bundle()  # validates original RF checksum and feature schema
    if rf_bundle['features'] != FEATURES or rf_bundle['reference'] != lr_bundle['reference']:
        raise ValueError('LR/RF feature schema or reference tables do not match.')
    rf_threshold = float(json.loads((ROOT / 'results' / 'selection.json').read_text())['thresholds']['low_false_alarms'])
    names = ['training', *VALID, *TEST]
    run_dir = ROOT / 'runs' / f'lr-score-diagnostic-{datetime.now():%Y%m%d-%H%M%S}'
    out = run_dir / 'results'; out.mkdir(parents=True, exist_ok=False)
    rows=[]; prevalence=[]
    print(f'Output: {run_dir}', flush=True)
    for split in names:
        frame = read(split)
        prevalence.append({'split': split, 'rows': len(frame), 'phishing_rows': int((frame.label==0).sum()),
                           'legitimate_rows': int((frame.label==1).sum()),
                           'phishing_prevalence': float((frame.label==0).mean()),
                           'sources': ';'.join(sorted(frame.source.astype(str).unique()))})
        lr_scores_by_source={}; rf_scores_by_source={}; labels_by_source={}
        for start in range(0, len(frame), CHUNK):
            part=frame.iloc[start:start+CHUNK]
            xf=inputs(part, lr_bundle['reference'])
            if list(xf.columns) != FEATURES: raise ValueError(f'Feature order mismatch: {split}')
            with threadpool_limits(limits=1):
                lp=phishing_probability(lr_bundle['model'], xf.to_numpy(dtype=np.float32, copy=False))
                rp=phishing_probability(rf_bundle['model'], xf)
            if not np.isfinite(lp).all() or not np.isfinite(rp).all(): raise ValueError(f'Non-finite score: {split}')
            for src in part.source.astype(str).unique():
                mask=(part.source.astype(str).to_numpy()==src)
                lr_scores_by_source.setdefault(src, []).append(lp[mask]); rf_scores_by_source.setdefault(src, []).append(rp[mask])
                labels_by_source.setdefault(src, []).append(part.label.to_numpy(dtype=np.int8)[mask])
        for src, ys in labels_by_source.items():
            y=np.concatenate(ys); lp=np.concatenate(lr_scores_by_source[src]); rp=np.concatenate(rf_scores_by_source[src])
            for cls in (0,1):
                mask=y==cls
                if not mask.any(): continue
                class_y=np.full(int(mask.sum()), cls, dtype=np.int8)
                rows.append(summarize(split, src, class_y, 'Logistic Regression C=10', lp[mask], LR_THRESHOLD))
                rows.append(summarize(split, src, class_y, 'Original Random Forest', rp[mask], rf_threshold))
        print(f'Scored {split}: {len(frame):,} rows', flush=True)
        del frame
    pd.DataFrame(rows).to_csv(out/'score_distributions_by_split_source_class.csv', index=False)
    pd.DataFrame(prevalence).to_csv(out/'dataset_prevalence.csv', index=False)
    metadata={'purpose':'Frozen score-distribution diagnostic; no fitting, calibration, or threshold selection',
              'LR_model':'LR_L2_balanced_C10','LR_threshold':LR_THRESHOLD,
              'RF_threshold':rf_threshold,'datasets':names,'external_data_used_for_training':False,
              'external_data_used_for_threshold_selection':False,'features':len(FEATURES)}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(f'Completed. Results: {out}', flush=True)

if __name__=='__main__': main()
