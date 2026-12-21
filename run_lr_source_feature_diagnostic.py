"""Fit-free source/feature/error diagnostic for PhishGuard.

Run from project root:
    python run_lr_source_feature_diagnostic.py

Reads existing train/validation/external partitions and frozen LR/RF bundles.
Does NOT fit models, change thresholds, alter datasets, or modify shipped models.
"""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
import json
import warnings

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
EPS = 1e-12


def phishing_probability(model, x):
    classes = list(model.classes_) if hasattr(model, 'classes_') else list(model.named_steps['logisticregression'].classes_)
    return model.predict_proba(x)[:, classes.index(0)]


def get_lr_coefficients(model):
    """Return model-space coefficients; preserve feature order and avoid claiming causality."""
    estimator = model
    if hasattr(model, 'named_steps'):
        estimator = model.named_steps.get('logisticregression', model.steps[-1][1])
    if not hasattr(estimator, 'coef_'):
        raise ValueError('Could not locate LogisticRegression coef_ in saved LR model.')
    coef = np.asarray(estimator.coef_)
    if coef.shape[0] != 1 or coef.shape[1] != len(FEATURES):
        raise ValueError(f'Unexpected LR coefficient shape: {coef.shape}')
    return pd.DataFrame({'feature': FEATURES, 'coefficient_for_phishing_class': coef[0],
                         'absolute_coefficient': np.abs(coef[0]),
                         'direction': np.where(coef[0] >= 0, 'raises_phishing_score', 'lowers_phishing_score')})


def make_accumulator():
    return {'n': 0, 'sum': np.zeros(len(FEATURES), dtype=np.float64),
            'sumsq': np.zeros(len(FEATURES), dtype=np.float64),
            'zero': np.zeros(len(FEATURES), dtype=np.int64)}


def add(acc, x):
    a = np.asarray(x, dtype=np.float64)
    acc['n'] += len(a)
    acc['sum'] += a.sum(axis=0)
    acc['sumsq'] += np.square(a).sum(axis=0)
    acc['zero'] += np.count_nonzero(a == 0, axis=0)


def stats(acc):
    n = acc['n']
    if n == 0:
        return None
    mean = acc['sum'] / n
    var = np.maximum(acc['sumsq'] / n - np.square(mean), 0.0)
    return mean, np.sqrt(var), acc['zero'] / n


def smd(m1, s1, m2, s2):
    denom = np.sqrt((np.square(s1) + np.square(s2)) / 2.0)
    return (m1 - m2) / np.maximum(denom, EPS)


def main():
    if not LR_PATH.is_file():
        raise FileNotFoundError(f'Missing LR model: {LR_PATH}')
    lr = joblib.load(LR_PATH)
    if lr.get('name') != 'LR_L2_balanced_C10' or lr.get('features') != FEATURES:
        raise ValueError('LR model identity or feature order mismatch.')
    rf = load_bundle()  # verifies original RF checksum and feature schema
    if rf['features'] != FEATURES or rf['reference'] != lr['reference']:
        raise ValueError('LR/RF feature schema or reference tables do not match.')
    selection = json.loads((ROOT / 'results' / 'selection.json').read_text(encoding='utf-8'))
    rf_threshold = float(selection['thresholds']['low_false_alarms'])
    coef = get_lr_coefficients(lr['model'])

    # Aggregates by split/source/class and by LR error/correct status.
    groups = {}
    errors = {}
    composition = []
    names = ['training', *VALID, *TEST]
    run = ROOT / 'runs' / f'lr-source-feature-diagnostic-{datetime.now():%Y%m%d-%H%M%S}'
    out = run / 'results'
    out.mkdir(parents=True, exist_ok=False)
    print(f'Output: {run}', flush=True)

    for split in names:
        frame = read(split)
        composition.append({'split': split, 'rows': len(frame),
            'phishing_rows': int((frame.label == 0).sum()),
            'legitimate_rows': int((frame.label == 1).sum()),
            'phishing_prevalence': float((frame.label == 0).mean()),
            'sources': ';'.join(sorted(frame.source.astype(str).unique()))})
        for start in range(0, len(frame), CHUNK):
            part = frame.iloc[start:start + CHUNK]
            xf = inputs(part, lr['reference'])
            if list(xf.columns) != FEATURES:
                raise ValueError(f'Feature order mismatch in {split}')
            x = xf.to_numpy(dtype=np.float32, copy=False)
            with threadpool_limits(limits=1):
                lp = phishing_probability(lr['model'], x)
                rp = phishing_probability(rf['model'], xf)
            if not np.isfinite(lp).all() or not np.isfinite(rp).all():
                raise ValueError(f'Non-finite predictions in {split}')
            y = part.label.to_numpy(dtype=np.int8)
            srcs = part.source.astype(str).to_numpy()
            lr_pred = lp >= LR_THRESHOLD
            lr_error = lr_pred != (y == 0)
            rf_error = (rp >= rf_threshold) != (y == 0)
            for src in np.unique(srcs):
                sm = srcs == src
                for cls in (0, 1):
                    cm = sm & (y == cls)
                    if not cm.any():
                        continue
                    key = (split, src, cls)
                    acc = groups.setdefault(key, make_accumulator())
                    add(acc, x[cm])
                    for status, mask in [('lr_error', lr_error), ('lr_correct', ~lr_error),
                                         ('rf_error', rf_error), ('rf_correct', ~rf_error)]:
                        em = cm & mask
                        if em.any():
                            eacc = errors.setdefault((split, src, cls, status), make_accumulator())
                            add(eacc, x[em])
        print(f'Processed {split}: {len(frame):,} rows', flush=True)
        del frame

    # Feature-level group stats.
    stat_rows = []
    cache = {}
    for (split, src, cls), acc in groups.items():
        m, sd, zr = stats(acc)
        cache[(split, src, cls)] = (m, sd, zr, acc['n'])
        for j, feature in enumerate(FEATURES):
            stat_rows.append({'split': split, 'source': src,
                'class': 'phishing' if cls == 0 else 'legitimate', 'rows': acc['n'],
                'feature': feature, 'mean': m[j], 'std': sd[j], 'zero_rate': zr[j]})
    pd.DataFrame(stat_rows).to_csv(out / 'feature_group_statistics.csv', index=False)

    # Compare each non-training group with same-source training where available;
    # otherwise use pooled training for the same class. This is descriptive only.
    shift_rows = []
    training_sources = sorted({src for (sp, src, cls) in groups if sp == 'training'})
    for (split, src, cls), (m, sd, zr, n) in cache.items():
        if split == 'training':
            continue
        ref_key = ('training', src, cls) if ('training', src, cls) in cache else None
        ref_label = f'training_same_source:{src}'
        if ref_key is None:
            # pooled training stats weighted by row counts, preserving within-source variation
            candidates = [(k, v) for k, v in cache.items() if k[0] == 'training' and k[2] == cls]
            if not candidates:
                continue
            total = sum(v[3] for _, v in candidates)
            rm = sum(v[0] * v[3] for _, v in candidates) / total
            second = sum((np.square(v[1]) + np.square(v[0])) * v[3] for _, v in candidates) / total
            rsd = np.sqrt(np.maximum(second - np.square(rm), 0.0))
            rzero = sum(v[2] * v[3] for _, v in candidates) / total
            rn = total
            ref_label = 'training_pooled_same_class'
        else:
            rm, rsd, rzero, rn = cache[ref_key]
        z = smd(m, sd, rm, rsd)
        for j, feature in enumerate(FEATURES):
            shift_rows.append({'split': split, 'source': src,
                'class': 'phishing' if cls == 0 else 'legitimate', 'feature': feature,
                'reference': ref_label, 'rows': n, 'reference_rows': rn,
                'split_mean': m[j], 'reference_mean': rm[j],
                'split_zero_rate': zr[j], 'reference_zero_rate': rzero[j],
                'standardized_mean_difference': z[j], 'absolute_smd': abs(z[j])})
    shifts = pd.DataFrame(shift_rows)
    shifts.to_csv(out / 'feature_shift_by_source.csv', index=False)
    if not shifts.empty:
        top = (shifts.sort_values(['split', 'source', 'class', 'absolute_smd'], ascending=[True, True, True, False])
               .groupby(['split', 'source', 'class'], as_index=False, sort=False).head(25))
        top.to_csv(out / 'feature_shift_top25_by_group.csv', index=False)

    # Error-vs-correct feature differences within each dataset/source/class.
    err_rows = []
    for (split, src, cls, status), acc in errors.items():
        m, sd, zr = stats(acc)
        for j, feature in enumerate(FEATURES):
            err_rows.append({'split': split, 'source': src,
                'class': 'phishing' if cls == 0 else 'legitimate', 'status': status,
                'rows': acc['n'], 'feature': feature, 'mean': m[j], 'std': sd[j], 'zero_rate': zr[j]})
    err_df = pd.DataFrame(err_rows)
    err_df.to_csv(out / 'feature_error_group_statistics.csv', index=False)
    assoc_rows = []
    for split in names:
        for src in sorted({k[1] for k in groups if k[0] == split}):
            for cls in (0, 1):
                for model_name in ('lr', 'rf'):
                    ek = errors.get((split, src, cls, f'{model_name}_error'))
                    ck = errors.get((split, src, cls, f'{model_name}_correct'))
                    if ek is None or ck is None or ek['n'] < 2 or ck['n'] < 2:
                        continue
                    em, es, ez = stats(ek); cm, cs, cz = stats(ck)
                    z = smd(em, es, cm, cs)
                    for j, feature in enumerate(FEATURES):
                        assoc_rows.append({'split': split, 'source': src,
                            'class': 'phishing' if cls == 0 else 'legitimate', 'model': model_name,
                            'error_rows': ek['n'], 'correct_rows': ck['n'], 'feature': feature,
                            'error_mean': em[j], 'correct_mean': cm[j],
                            'error_zero_rate': ez[j], 'correct_zero_rate': cz[j],
                            'error_vs_correct_smd': z[j], 'absolute_smd': abs(z[j])})
    assoc = pd.DataFrame(assoc_rows)
    assoc.to_csv(out / 'feature_error_association.csv', index=False)
    if not assoc.empty:
        assoc.sort_values(['split', 'source', 'class', 'model', 'absolute_smd'], ascending=[True, True, True, True, False]).groupby(
            ['split', 'source', 'class', 'model'], as_index=False, sort=False).head(25).to_csv(
                out / 'feature_error_association_top25.csv', index=False)

    coef.sort_values('absolute_coefficient', ascending=False).to_csv(out / 'lr_feature_coefficients.csv', index=False)
    pd.DataFrame(composition).to_csv(out / 'dataset_composition.csv', index=False)
    metadata = {'purpose': 'Fit-free source-specific feature shift and error association diagnostic',
        'LR_model': 'LR_L2_balanced_C10', 'LR_threshold': LR_THRESHOLD,
        'RF_threshold': rf_threshold, 'features': len(FEATURES), 'datasets': names,
        'external_data_used_for_training': False, 'external_data_used_for_threshold_selection': False,
        'models_modified': False, 'datasets_modified': False,
        'interpretation_warning': 'Feature shifts and error associations are descriptive, not causal; do not remove features solely from these rankings.'}
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Completed. Results: {out}', flush=True)

if __name__ == '__main__':
    main()
