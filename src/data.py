"""Read local data. Only the three URL, class and provenance columns are stored.
All inputs and grouping keys are derived from the unmodified URL text offline.
"""

import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupShuffleSplit

from .context_signals import build_ref
from .domains import normalize_host, parent_domain
from .feature_extraction import hostname_of, model_inputs
from .predict import feature_table
from .url_signals import make_ref

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
VALID = ("iv", "dev", "validation")
TEST = ("it", "august", "confirm", "blind", "other_source", "fresh")
KEYS = ["URL", "host", "domain", "vector"]


def checked(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(name):
    d = pd.read_parquet(DATA / f"{name}.parquet")
    checked(
        set(d) == {"URL", "label", "source"}
        and not d.isna().any().any()
        and d.URL.is_unique
        and set(d.label.unique()) == {0, 1},
        "Unexpected rows in " + name,
    )
    return d


def identify(d):
    h = d.URL.map(hostname_of).map(normalize_host)
    checked(h.ne("").all(), "Missing hostname")
    v = np.concatenate(
        [
            pd.util.hash_pandas_object(
                model_inputs(d.URL.iloc[i : i + 25000]), index=False
            ).to_numpy()
            for i in range(0, len(d), 25000)
        ]
    )
    return d.assign(host=h, domain=h.map(parent_domain), vector=v)


def codes(s):
    return pd.factorize(s, sort=False)[0]


def groups(d):
    """A component links all parent domains and all matching 43-feature profiles."""
    a = codes(d.domain)
    b = codes(d.vector) + int(a.max()) + 1
    n = int(b.max()) + 1
    edges = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    _, labels = connected_components(edges, directed=False)
    return codes(labels[a])


def subset(g, fraction, seed):
    return next(
        GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(
            g, groups=g
        )
    )


def checks(a, b, left, right):
    counts = {k: int(a[k].isin(b[k]).sum()) for k in KEYS}
    checked(not any(counts.values()), f"Overlap {left} / {right}  {counts}")
    return {"a": left, "b": right, **counts}


def tables(ref):
    return make_ref(ref) + build_ref(ref)


def inputs(d, ref):
    return pd.concat(
        [
            feature_table(d.URL.iloc[i : i + 5000], {"reference": ref})
            for i in range(0, len(d), 5000)
        ],
        ignore_index=True,
    )


def part(d, g):
    fit, reference = subset(g, 0.29, 202)
    return d.iloc[fit], d.iloc[reference]


def audit(out):
    """Data steward check. No fitting, tuning or model evaluation here."""
    sets = {}
    counts = []
    for n in ["training", *VALID, *TEST]:
        d = identify(read(n))
        for s, f in d.groupby("source"):
            counts.append(
                {
                    "split": n,
                    "source": s,
                    "rows": len(f),
                    "phishing": int((f.label == 0).sum()),
                    "legitimate": int(f.label.sum()),
                    "domains": f.domain.nunique(),
                }
            )
        sets[n] = d[KEYS]
    pd.DataFrame(counts).to_csv(out / "datasets.csv", index=False)
    rows = [checks(sets[a], sets[b], a, b) for a, b in combinations(sets, 2)]
    pd.DataFrame(rows).to_csv(out / "overlap.csv", index=False)
    return rows
