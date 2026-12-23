"""Resample independent units after aggregation, never tokens or expert pairs."""

import numpy as np
from pathlib import Path
import csv


def average(groups, x):
    u, j = np.unique(groups, return_inverse=True)
    out = np.zeros((len(u),) + x.shape[1:])
    np.add.at(out, j, x)
    return u, out / np.bincount(j).reshape((-1,) + (1,) * (x.ndim - 1))


def ci(x, seed=501, R=5000):
    x = np.array(x, dtype="d")
    assert x.ndim == 1 and np.isfinite(x).all() and len(x)
    rng = np.random.default_rng(seed)
    draws = x[rng.integers(len(x), size=(R, len(x)))].mean(1)
    return (x.mean(), *np.percentile(draws, [2.5, 97.5]))


def display(label, x, scale=1):
    r = ci(np.asarray(x) * scale)
    print(label, " ".join(f"{k:.6g}" for k in r))


def dump(f, rows):
    f = Path(f)
    f.parent.mkdir(exist_ok=True, parents=True)
    with f.open("w", encoding="utf-8-sig", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
