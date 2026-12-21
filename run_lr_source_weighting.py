"""Controlled source-weighting experiment for PhishGuard Logistic Regression.

Run from the PhishGuard_Submission project root:
    python run_lr_source_weighting.py

Uses training + validation only. Does not read external/test splits, modify the
shipped model, or alter existing results. All weights are computed separately
inside each training fold / final training fit partition.
"""
import gc, json, warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data import ROOT, VALID, checked, groups, identify, inputs, part, read, subset, tables
from src.predict import FEATURES

C = 10.0
MAX_ITER = 5000
SEED = 21


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=C, solver="lbfgs", max_iter=MAX_ITER, tol=1e-4,
        random_state=SEED, class_weight=None
    ))


def class_balanced_weights(y):
    counts = np.bincount(y, minlength=2).astype(float)
    return len(y) / (2.0 * counts[y])


def source_equal_weights(source, y):
    """Rake weights to equal source and class marginals, preserving total N."""
    frame = pd.DataFrame({"source": source.astype(str), "label": y.astype(int)})
    src_codes, src_levels = pd.factorize(frame.source, sort=True)
    cls_codes = y.astype(int)
    ns, nc = len(src_levels), 2
    cell = np.zeros((ns, nc), dtype=float)
    np.add.at(cell, (src_codes, cls_codes), 1.0)
    checked((cell > 0).all(), "Every training source must contain both classes for raking")
    # Iterative proportional fitting: equal source mass and equal class mass.
    w = np.ones(len(y), dtype=float)
    target_source = len(y) / ns
    target_class = len(y) / nc
    for _ in range(1000):
        sums_s = np.bincount(src_codes, weights=w, minlength=ns)
        w *= (target_source / sums_s)[src_codes]
        sums_c = np.bincount(cls_codes, weights=w, minlength=nc)
        w *= (target_class / sums_c)[cls_codes]
        w *= len(y) / w.sum()
        if max(np.max(np.abs(np.bincount(src_codes, weights=w, minlength=ns) - target_source)),
               np.max(np.abs(np.bincount(cls_codes, weights=w, minlength=nc) - target_class))) < 1e-6:
            break
    return w


def source_class_cell_weights(source, y):
    """Give every observed source x class cell equal total mass."""
    frame = pd.DataFrame({"source": source.astype(str), "label": y.astype(int)})
    counts = frame.groupby(["source", "label"], observed=True).size()
    n_cells = len(counts)
    key = pd.MultiIndex.from_arrays([frame.source, frame.label])
    denom = counts.reindex(key).to_numpy(dtype=float)
    checked(np.isfinite(denom).all() and (denom > 0).all(), "Invalid source/class cell counts")
    w = len(y) / n_cells / denom
    return w


def metrics(y, p, threshold=0.5):
    truth = (y == 0)
    pred = (p >= threshold)
    tp = int(np.sum(pred & truth)); fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth)); tn = int(np.sum(~pred & ~truth))
    return {"TP":tp,"FP":fp,"FN":fn,"TN":tn,
            "precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),
            "f1":2*tp/max(1,2*tp+fp+fn),"fpr":fp/max(1,fp+tn),
            "roc_auc":roc_auc_score(truth,p),"pr_auc":average_precision_score(truth,p)}


def get_p(model, x):
    clf = model.named_steps["logisticregression"]
    return model.predict_proba(x)[:, list(clf.classes_).index(0)]


def weight_for(kind, frame, y):
    if kind == "baseline_class_balanced":
        return class_balanced_weights(y)
    if kind == "source_equal_raked":
        return source_equal_weights(frame.source.to_numpy(), y)
    if kind == "source_class_equal_cells":
        return source_class_cell_weights(frame.source.to_numpy(), y)
    raise ValueError(kind)


def fit_one(kind, x, y, frame):
    w = weight_for(kind, frame, y)
    model = make_model()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with threadpool_limits(limits=1):
            model.fit(x, y, logisticregression__sample_weight=w)
    clf = model.named_steps["logisticregression"]
    return model, w, [str(z.message) for z in caught], int(np.max(clf.n_iter_)), bool(np.max(clf.n_iter_) < clf.max_iter)


def main():
    run_dir = ROOT / "runs" / ("lr-source-weighting-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out = run_dir / "results"; out.mkdir(parents=True, exist_ok=False)
    print(f"Output folder: {run_dir}", flush=True)
    data = identify(read("training"))
    _, sample_idx = subset(groups(data), 0.10, 714)
    dev = data.iloc[sample_idx].copy()
    group_ids = groups(dev); labels = dev.label.to_numpy(dtype=int)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = ["baseline_class_balanced", "source_equal_raked", "source_class_equal_cells"]
    fold_rows=[]
    for fold, (tr, hv) in enumerate(cv.split(dev, labels, group_ids), 1):
        fold_train=dev.iloc[tr].copy(); held=dev.iloc[hv].copy()
        fit_rows, ref_rows = part(fold_train, group_ids[tr])
        ref=tables(ref_rows); xf=inputs(fit_rows,ref); xh=inputs(held,ref)
        checked(list(xf.columns)==FEATURES and list(xh.columns)==FEATURES, "148-feature order mismatch")
        x=xf.to_numpy(dtype=np.float64); z=xh.to_numpy(dtype=np.float64)
        y=fit_rows.label.to_numpy(dtype=int); yh=held.label.to_numpy(dtype=int)
        print(f"Fold {fold}/5: fit={len(y):,}, reference={len(ref_rows):,}, held={len(yh):,}", flush=True)
        for kind in candidates:
            model,w,warns,iters,conv=fit_one(kind,x,y,fit_rows)
            p=get_p(model,z); m=metrics(yh,p)
            row={"fold":fold,"candidate":kind,"iterations":iters,"converged":int(conv),"warning_count":len(warns),"warnings":" | ".join(warns[:2]),"weight_min":float(w.min()),"weight_max":float(w.max()),"weight_cv":float(w.std()/w.mean()),**m}
            fold_rows.append(row)
            print(f"  {kind}: F1={m['f1']:.4f}, recall={m['recall']:.4f}, FPR={m['fpr']:.4f}, converged={conv}, warnings={len(warns)}",flush=True)
            del model,p,w; gc.collect()
        pd.DataFrame(fold_rows).to_csv(out/"cv_fold_metrics.csv",index=False)
    cvf=pd.DataFrame(fold_rows)
    summary=cvf.groupby("candidate").agg(cv_f1_mean=("f1","mean"),cv_f1_sd=("f1","std"),cv_precision_mean=("precision","mean"),cv_recall_mean=("recall","mean"),cv_fpr_mean=("fpr","mean"),cv_roc_auc_mean=("roc_auc","mean"),cv_pr_auc_mean=("pr_auc","mean"),converged_folds=("converged","sum"),warning_folds=("warning_count",lambda s:int((s>0).sum()))).reset_index().sort_values("cv_f1_mean",ascending=False)
    summary.to_csv(out/"cv_summary.csv",index=False)
    print("\n=== CV SUMMARY ===\n"+summary.to_string(index=False),flush=True)

    print("\nFitting each weighting policy on the prescribed full training fit/reference partition...",flush=True)
    fit_rows,ref_rows=part(data,groups(data)); ref=tables(ref_rows); xf=inputs(fit_rows,ref)
    checked(list(xf.columns)==FEATURES,"Training feature order mismatch")
    x=xf.to_numpy(dtype=np.float64); y=fit_rows.label.to_numpy(dtype=int)
    val_rows=[]
    for split in VALID:
        d=read(split); xv=inputs(d,ref); checked(list(xv.columns)==FEATURES,f"Validation feature order mismatch: {split}")
        val_rows.append((split,d.label.to_numpy(dtype=int),xv.to_numpy(dtype=np.float64)))
        print(f"Loaded validation {split}: {len(d):,} rows",flush=True)
    val_metrics=[]
    for kind in candidates:
        model,w,warns,iters,conv=fit_one(kind,x,y,fit_rows)
        print(f"\n{kind}: iterations={iters}, converged={conv}, warnings={len(warns)}",flush=True)
        for split,yv,xv in val_rows:
            p=get_p(model,xv); m=metrics(yv,p)
            val_metrics.append({"candidate":kind,"split":split,"threshold":0.5,"iterations":iters,"converged":int(conv),"warning_count":len(warns),**m})
            print(f"  {split}: F1={m['f1']:.4f}, precision={m['precision']:.4f}, recall={m['recall']:.4f}, FPR={m['fpr']:.4f}",flush=True)
        del model,w; gc.collect()
    vf=pd.DataFrame(val_metrics); vf.to_csv(out/"validation_metrics_threshold_0_5.csv",index=False)
    pooled=vf.groupby("candidate")[ ["TP","FP","FN","TN"] ].sum().reset_index()
    pooled["precision"]=pooled.TP/(pooled.TP+pooled.FP).clip(lower=1)
    pooled["recall"]=pooled.TP/(pooled.TP+pooled.FN).clip(lower=1)
    pooled["f1"]=2*pooled.TP/(2*pooled.TP+pooled.FP+pooled.FN).clip(lower=1)
    pooled["fpr"]=pooled.FP/(pooled.FP+pooled.TN).clip(lower=1)
    pooled.to_csv(out/"validation_pooled_metrics.csv",index=False)
    metadata={"experiment":"source weighting for LR; no feature selection or threshold sweep","C":C,"class_encoding":"0=phishing, 1=legitimate","positive_class_for_metrics":0,"cv":"same deterministic 10% grouped sample and 5-fold StratifiedGroupKFold as prior LR experiments","sample_seed":714,"fold_seed":SEED,"weighting":"all weights computed using each training fit partition only; validation/external labels never used for weights","external_splits_read":[],"models_modified":False,"threshold":0.5,"candidates":candidates}
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(f"\nResults saved to: {out}",flush=True)

if __name__=="__main__": main()
