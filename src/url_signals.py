"""Extra URL statistics. All frequency tables are frozen before classifier fitting."""

import itertools
import math
import re
from collections import Counter
from urllib.parse import urlparse

import numpy as np

alpha = re.compile("[a-z]+")
digits = re.compile(r"[0-9]+")
tokens = re.compile("[a-z]{3,18}")
digit = re.compile("[0-9]")
non_latin = re.compile("[^a-z0-9./_-]")


def charseq(s):
    s = "^" + digit.sub("0", s.lower()) + "$"
    return [s[j : j + 3] for j in range(len(s) - 2)]


def split_url(url, host, parent):
    p = urlparse(url if "://" in url else "http://" + url)
    h = host.removeprefix("www.")
    prefix = h[: -len(parent)].rstrip(".") if h.endswith(parent) else h
    main, _, suffix = parent.partition(".")
    path = p.path.lower()
    last = path.rsplit("/", 1)[-1]
    extension = last.rsplit(".", 1)[-1] if "." in last else ""
    return p, h, main, prefix, suffix, path, extension


def pieces(h, main, prefix, suffix, path, extension):
    return [
        charseq(h),
        charseq(path[:160]) if path else [],
        tokens.findall(path[:160]),
        [suffix] if suffix else [],
        [extension] if extension and len(extension) < 9 else [],
    ]


def make_ref(frame):
    pairs = [(Counter(), Counter()) for k in range(5)]
    totals = [0, 0]
    for url, h, d, y in frame[["URL", "host", "domain", "label"]].itertuples(
        index=False, name=None
    ):
        _p, *parts = split_url(url, h, d)
        totals[y] += 1
        for (a, b), items in zip(pairs, pieces(*parts)):
            (a if y == 0 else b).update(set(items))
    tables = []
    for idx, (a, b) in enumerate(pairs):
        table = {}
        # Smoothed log ratio of training frequencies. Omit rare strings.
        for key in sorted(a.keys() | b.keys()):
            n = a[key] + b[key]
            if n < 10:
                continue
            r = math.log((a[key] + 4) / (b[key] + 4) * totals[1] / totals[0])
            table[key] = (float(round(r, 5)), float(round(math.log1p(n), 5)))
        tables.append(table)
    return tables


base = [
    "name_length",
    "suffix_length",
    "prefix_length",
    "max_host_label",
    "host_digits",
    "name_digits",
    "longest_digit_run",
    "host_hyphens",
    "prefix_dots",
    "host_unique_fraction",
    "name_entropy",
    "name_vowel_fraction",
    "name_letter_fraction",
    "name_digit_fraction",
    "digit_letter_changes",
    "max_alpha_run",
    "has_unicode_or_idn",
    "path_depth",
    "path_digits",
    "path_hyphens",
    "path_underscores",
    "path_dots",
    "longest_path_piece",
    "path_extension_len",
    "path_alpha_words",
    "path_escapes",
    "path_entropy",
    "query_len",
    "query_parameter_count",
    "fragment_len",
    "path_to_host_length",
    "user_info_present",
    "separators_in_host",
    "path_non_ascii",
    "trailing_slash",
    "has_www",
    "is_country_code",
    "is_com",
    "is_org",
    "is_net",
    "is_edu_or_gov",
]
FREQ = ["host_grams", "path_grams", "path_terms", "suffix", "file_type"]
columns = base + [
    n + "_" + s
    for n in FREQ
    for s in (
        [
            "mean_log_ratio",
            "max_log_ratio",
            "min_log_ratio",
            "known_fraction",
            "mean_support",
        ]
        if n not in ["suffix", "file_type"]
        else ["log_ratio", "support"]
    )
]


def entropy(s):
    if len(s) < 2:
        return 0.0
    n = len(s)
    return math.log2(n) - sum(c * math.log2(c) for c in Counter(s).values()) / n


def values(url, host, domain, ref):
    p, h, name, prefix, suffix, path, ext = split_url(url, host, domain)
    n = max(1, len(name))
    parts = path.split("/")
    hd = digits.findall(h)
    nd = sum(c.isdigit() for c in name)
    ans = [
        len(name),
        len(suffix),
        len(prefix),
        max(map(len, h.split("."))),
        sum(map(len, hd)),
        nd,
        max(map(len, hd), default=0),
        h.count("-"),
        prefix.count("."),
        len(set(h)) / max(1, len(h)),
        entropy(name),
        sum(c in "aeiou" for c in name) / n,
        sum(c.isalpha() for c in name) / n,
        nd / n,
        sum(a.isdigit() != b.isdigit() for a, b in itertools.pairwise(name)),
        max(map(len, alpha.findall(name)), default=0),
        int(not h.isascii() or "xn--" in h),
        sum(bool(a) for a in parts),
        sum(c.isdigit() for c in path),
        path.count("-"),
        path.count("_"),
        path.count("."),
        max(map(len, parts)),
        len(ext),
        len(alpha.findall(path)),
        path.count("%"),
        entropy(path[:256]),
        len(p.query),
        p.query.count("&") + int(bool(p.query)),
        len(p.fragment),
        len(path) / max(1, len(h)),
        int("@" in p.netloc),
        len(non_latin.findall(h)),
        int(not path.isascii()),
        int(path.endswith("/")),
        int(host.startswith("www.")),
        int(len(suffix.split(".")[-1]) == 2),
        int(suffix == "com"),
        int(suffix == "org"),
        int(suffix == "net"),
        int(suffix in ("edu", "gov")),
    ]
    for j, (group, m) in enumerate(
        zip(pieces(h, name, prefix, suffix, path, ext), ref)
    ):
        if j >= 3:
            ans.extend(m.get(group[0], (0.0, 0.0)) if group else (0.0, 0.0))
            continue
        v = [m[s] for s in group if s in m]
        if not v:
            ans.extend([0.0] * 5)
            continue
        a, b = zip(*v)
        ans.extend(
            [sum(a) / len(a), max(a), min(a), len(a) / len(group), sum(b) / len(b)]
        )
    return ans


def matrix(items, ref):
    return np.asarray([values(u, h, d, ref) for u, h, d in items], dtype=np.float32)
