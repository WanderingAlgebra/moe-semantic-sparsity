"""Build triples from the two kinds of labelled WiC edges; all inference uses only individual sentences."""

from collections import defaultdict
from pathlib import Path
import json, itertools, hashlib
import numpy as np
import pyarrow.parquet as pq
import granite as g


def triples():
    f = Path("gr/wic_tr.parquet")
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest()
        == "d6d2231730f52800dba48219790ee9b76381bbba7c99ea76047081631877ec80"
    )
    data = pq.read_table(f).to_pylist()
    e = defaultdict(lambda: [set(), set()])
    conflict = 0
    for r in data:
        w = r["word"]
        a, b = r["sentence1"], r["sentence2"]
        e[w, a][r["label"]].add(b)
        e[w, b][r["label"]].add(a)
    rows = []
    keys = {}

    def index(w, x):
        return keys.setdefault((w, x), len(keys))

    for (w, x), (neg, pos) in sorted(e.items()):
        if not (neg and pos):
            continue
        if neg & pos:
            conflict += 1
        for s, d in itertools.product(sorted(pos - neg), sorted(neg - pos)):
            if x == s or x == d:
                continue
            rows.append([index(w, x), index(w, s), index(w, d)])
    words = sorted(set(w for w, x in keys))
    rng = np.random.default_rng(20261220)
    calibration = set(rng.choice(words, size=len(words) // 4, replace=False))
    print(
        "counts",
        len(data),
        len(keys),
        len(rows),
        len(words),
        len(calibration),
        conflict,
        flush=True,
    )
    return (
        list(keys),
        np.array(rows, dtype=np.int32),
        np.array([w in calibration for w, x in keys]),
    )


def prompts(keys, style):
    if style == "means":
        return [
            g.enc("Context: " + x + '\nIn this context, the word "' + w + '" means')
            for w, x in keys
        ]
    if style == "word":
        return [g.enc("Text: " + x + "\nWord: " + w) for w, x in keys]
    raise ValueError(style)


from concurrent.futures import ThreadPoolExecutor
import os

def capture(out, style, bs=36, keep=(23,)):
    workers=int(os.environ.get("WIC_WORKERS","7"))
    pool=ThreadPoolExecutor(workers)
    import time

    keys, rows, cal = triples()
    seq = prompts(keys, style)
    val = {}
    N = len(seq)
    order = np.argsort(list(map(len, seq)), kind="stable")
    E = g.tensor("embed_tokens")
    batch = []
    for start in range(0, N, bs):
        ix = order[start : start + bs]
        lens = np.array([len(seq[j]) for j in ix])
        toks = np.array([seq[j] + [0] * (max(lens) - len(seq[j])) for j in ix])
        batch.append([ix, lens, E[toks] * 12])
    st = time.time()
    for l in range(24):
        L = g.layer(l)
        def process(b):
            ix, lens, x = b
            end = np.arange(len(ix)) * x.shape[1] + lens - 1
            y = g.attention(x, L).reshape(-1, 1024)
            z = g.rms(y, L[5])
            p = z @ L[6].T
            ids = np.argsort(-p, axis=1, kind="stable")[:, :8]
            if l in keep:
                for key, t in [
                    ("y", y),
                    ("z", z),
                    ("p", p),
                    ("ids", ids.astype(np.int16)),
                ]:
                    nm = key + str(l)
                    if nm not in val:
                        val[nm] = np.empty((N, t.shape[1]), dtype=t.dtype)
                    val[nm][ix] = t[end]
            if l < 23:
                b[2] = (y + 0.22 * g.moe(z, p, ids, L)).reshape(x.shape)
        # The first batch allocates the arrays, then each job owns disjoint rows.
        process(batch[0])
        list(pool.map(process,batch[1:]))
        print(style, "layer",l+1,"elapsed", round(time.time()-st,2),flush=True)
    pool.shutdown()
    assert all(np.isfinite(t).all() for t in val.values())
    np.savez(
        out,
        **val,
        rows=rows,
        cal=cal,
        words=[w for w, _ in keys],
        lengths=list(map(len, seq)),
        last=[s[-1] for s in seq]
    )


if __name__ == "__main__":
    import sys

    for style in sys.argv[1:]:
        capture("wic_" + style + ".npz", style)
