"""Chapter 6. Identical grouped folds and positive-class F1 for every candidate."""

from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from .boost import KEYS, fit_model, probabilities
from .data import DATA, checked, checks, groups, inputs, part, subset, tables


def forest(depth, leaf, jobs, trees=200, features="sqrt"):
    return RandomForestClassifier(
        n_estimators=trees,
        random_state=0,
        n_jobs=jobs,
        max_depth=depth,
        min_samples_leaf=leaf,
        max_features=features,
    )


def grid(jobs):
    for dep, leaf in product([3, 6, None], [1, 5, 20]):
        yield "Random Forest", f"RF-{dep}-{leaf}", forest(dep, leaf, jobs)
    yield "Random Forest", "RF-26-2", forest(26, 2, jobs)
    yield "Random Forest", "RF-26-2-16", forest(26, 2, jobs, features=16)
    yield "Random Forest", "RF-26-2-100", forest(26, 2, jobs, trees=100)
    yield "43 features", "RF-43", forest(26, 2, jobs)
    for dep in [1, 3, 5, 8, 12, 20]:
        yield (
            "Decision Tree",
            f"DT-{dep}",
            DecisionTreeClassifier(max_depth=dep, random_state=0),
        )
    yield (
        "Logistic Regression",
        "LR",
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500)),
    )
    yield (
        "k-NN",
        "KNN-5",
        make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5, n_jobs=1, algorithm="brute"),
        ),
    )


def assess(m, x, y, z, v):
    m.fit(x, y)
    return {
        "train_f1": f1_score(y, m.predict(x), pos_label=0),
        "held_f1": f1_score(v, m.predict(z), pos_label=0),
    }


def assess_boost(key, x, y, z, v, jobs):
    model = fit_model(key, x, y, jobs)
    return {
        "train_f1": f1_score(y == 0, probabilities(model, x) >= 0.5),
        "held_f1": f1_score(v == 0, probabilities(model, z) >= 0.5),
    }


def compare(data, out, jobs, rerun_baselines=False):
    # Fixed random selection of whole linked groups keeps the exact k-NN grid laptop-sized.
    _, ii = subset(groups(data), 0.10, 714)
    d = data.iloc[ii].copy()
    g = groups(d)
    labels = d.label.to_numpy()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=21)
    records = []
    audit = []
    curve = []
    sizes = []
    assignment = np.zeros(len(d), dtype="int8")
    print("CV development sample", len(d), flush=True)
    for fold, (tr, va) in enumerate(cv.split(d, labels, g), 1):
        assignment[va] = fold
        a, b = d.iloc[tr], d.iloc[va]
        fit, ref = part(a, g[tr])
        for u, t, r, s in [
            (a, b, "training", "held"),
            (fit, ref, "trees", "reference"),
        ]:
            audit.append({"fold": fold, **checks(u, t, r, s)})
        sizes.append(
            {
                "fold": fold,
                "fit": len(fit),
                "reference": len(ref),
                "held": len(b),
                "held_phishing": int((b.label == 0).sum()),
                "fit_phishing": int((fit.label == 0).sum()),
            }
        )
        weights = tables(ref)
        x = inputs(fit, weights).to_numpy()
        z = inputs(b, weights).to_numpy()
        y = fit.label.to_numpy(dtype=int)
        v = b.label.to_numpy(dtype=int)
        print(
            "fold",
            fold,
            "trees / reference / held",
            len(y),
            len(ref),
            len(v),
            flush=True,
        )
        for family, key, m in grid(jobs) if rerun_baselines else []:
            n = 43 if key == "RF-43" else 148
            with (
                threadpool_limits(
                    limits=jobs if key == "KNN-5" else 1, user_api="openmp"
                ),
                threadpool_limits(limits=1, user_api="blas"),
            ):
                scores = assess(m, x[:, :n], y, z[:, :n], v)
            records.append(dict(fold=fold, family=family, key=key, **scores))
        for key in KEYS:
            scores = assess_boost(key, x, y, z, v, jobs)
            records.append(dict(fold=fold, family="XGBoost", key=key, **scores))
            print(fold, key, scores, flush=True)
            curve.append(dict(fold=fold, key=key, fraction=1.0, rows=len(y), **scores))
        for fraction in [0.25, 0.50]:
            _, jj = subset(groups(fit), fraction, 4100 + fold)
            for key in KEYS:
                scores = assess_boost(key, x[jj], y[jj], z, v, jobs)
                curve.append(
                    dict(fold=fold, key=key, fraction=fraction, rows=len(jj), **scores)
                )
        pd.DataFrame(records).to_csv(out / "fold_scores.csv", index=False)
        pd.DataFrame(curve).to_csv(out / "learning_curve.csv", index=False)
        pd.DataFrame(audit).to_csv(out / "fold_overlap.csv", index=False)
        pd.DataFrame(sizes).to_csv(out / "fold_sizes.csv", index=False)
    checked((assignment > 0).all(), "Missed CV row")
    pd.DataFrame({"training_index": ii, "fold": assignment}).to_csv(
        out / "folds.csv", index=False
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(out / "folds.csv"), pd.read_csv(DATA / "rf_submission/folds.csv")
    )
    frame = pd.DataFrame(records)
    if not rerun_baselines:
        # Reuse only the uploaded comparison rows, after verifying every fold ID.
        previous = pd.read_csv(
            DATA / "rf_submission/fold_scores.csv", float_precision="round_trip"
        )
        frame = pd.concat([previous, frame], ignore_index=True)
    frame.to_csv(out / "fold_scores.csv", index=False)
    return summarize(frame, out)


def summarize(frame, out):
    rows = []
    for (name, key), d in frame.groupby(["family", "key"], sort=False):
        s = d.held_f1.to_numpy()
        rows.append(
            dict(
                model=name,
                key=key,
                cv_mean=s.mean(),
                cv_sd=s.std(),
                train_mean=d.train_f1.mean(),
                gap=d.train_f1.mean() - s.mean(),
                **{f"fold_{j + 1}": x for j, x in enumerate(s)},
            )
        )
    all_scores = pd.DataFrame(rows).sort_values(
        "cv_mean", ascending=False, kind="stable"
    )
    all_scores.to_csv(out / "grid.csv", index=False)
    lecture = all_scores[all_scores.key.isin(["RF-None-1", "DT-5", "KNN-5", "LR"])]
    lecture.to_csv(out / "lecture_settings.csv", index=False)
    ranked = all_scores[all_scores.model != "43 features"].drop_duplicates("model")
    ranked.to_csv(out / "comparison.csv", index=False)
    cols = [f"fold_{f}" for f in range(1, 6)]
    pairs = []
    for a, b in list(combinations(ranked.key, 2)) + [("RF-26-2", "RF-43")]:
        ix = all_scores.set_index("key")
        u = ix.loc[a, cols].to_numpy(float)
        v = ix.loc[b, cols].to_numpy(float)
        diff = u - v
        t, p = ttest_rel(u, v) if diff.std() > 0 else (None, None)
        pairs.append(
            dict(
                A=a,
                B=b,
                mean_delta=diff.mean(),
                sd_delta=diff.std(ddof=1),
                t=t,
                df=4,
                p_two_sided=p,
                wins=int((diff > 0).sum()),
                **dict(zip(cols, diff)),
            )
        )
    pd.DataFrame(pairs).to_csv(out / "paired.csv", index=False)
    return ranked
