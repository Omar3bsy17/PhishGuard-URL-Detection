"""Domain and path fragment frequencies estimated on a disjoint training subset."""

import math
import re
from collections import Counter

import numpy as np

from .url_signals import split_url


def grams(s, k):
    if not s:
        return ()
    s = "^" + s + "$"
    return [s[i : i + k] for i in range(len(s) - k + 1)]


nums = re.compile("[0-9]+")
letters = re.compile("[a-z]{2,18}")


def groups(url, host, domain):
    _p, h, name, _prefix, _suffix, path, _ext = split_url(url, host, domain)
    name = nums.sub("0", name)
    root = nums.sub("0", h[:100])
    path = nums.sub("0", path[:120])
    return (
        grams(name, 3),
        grams(root, 5),
        grams(path, 5),
        letters.findall(root),
        [path.split("/")[1][:22]] if len(path) > 1 else [],
    )


tabnames = [
    "domain_triples",
    "host_fives",
    "path_fives",
    "host_terms",
    "initial_folder",
]
context_cols = [
    n + "_" + s
    for n in tabnames
    for s in [
        "mean_ratio",
        "min_ratio",
        "max_ratio",
        "fraction_seen",
        "mean_frequency",
        "max_frequency",
        "unseen_run",
        "unknown_count",
        "neutral_mean",
    ]
]


def build_ref(d):
    pairs = [(Counter(), Counter()) for _ in tabnames]
    totals = [0, 0]
    for url, h, dom, y in d[["URL", "host", "domain", "label"]].itertuples(
        index=False, name=None
    ):
        for ab, items in zip(pairs, groups(url, h, dom)):
            ab[y].update(set(items))
        totals[y] += 1
    tables = []
    for a, b in pairs:
        table = {}
        for key in a.keys() | b.keys():
            n = a[key] + b[key]
            if n < 10:
                continue
            r = math.log((a[key] + 3) / (b[key] + 3) * totals[1] / totals[0])
            table[key] = (round(r, 5), round(math.log1p(n), 5))
        tables.append(table)
    return tables


def context(url, host, domain, tables):
    out = []
    for items, m in zip(groups(url, host, domain), tables):
        rates = []
        freqs = []
        run = longest = 0
        for item in items:
            entry = m.get(item)
            if entry:
                rates.append(entry[0])
                freqs.append(entry[1])
                run = 0
            else:
                run += 1
                longest = max(longest, run)
        n = len(rates)
        k = len(items)
        out.extend(
            [
                sum(rates) / max(1, n),
                min(rates, default=0),
                max(rates, default=0),
                n / max(k, 1),
                sum(freqs) / max(n, 1),
                max(freqs, default=0),
                longest,
                k - n,
                sum(rates) / max(k, 1),
            ]
        )
    return out


def extra_matrix(items, tables):
    return np.asarray([context(*t, tables) for t in items], np.float32)
