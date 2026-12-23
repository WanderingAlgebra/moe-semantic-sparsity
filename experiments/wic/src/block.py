"""Frozen Granite: conditional reuse of contiguous groups of intermediate channels.
Input comes from wicdata.py. Each record is an observed labelled WiC triple.
No anchors used for the global templates. One layout per expert, no changes to routing.
"""

from pathlib import Path
import json, sys, re
import numpy as np
import granite as g
from wicdata import triples


def normalize(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-20)


def half_mask(score, frac=2):
    a = score.shape[1]
    assert a % 2 == 0
    order = np.argsort(-score, axis=1, kind="stable")
    mask = np.zeros(score.shape, bool)
    np.put_along_axis(mask, order[:, : a // frac], True, 1)
    return mask


def jac(a, b):
    return len(a & b) / (len(a | b) or 1)


def probe(file, src, layer=23, block=16, layout="original", do_head=True, extra=False):
    a = np.load(src + ".npz")
    L = g.layer(layer)
    z = a[f"z{layer}"]
    y = a[f"y{layer}"]
    p = a[f"p{layer}"]
    ids = a[f"ids{layer}"]
    letters = a["words"]
    cal = a["cal"]
    rows = a["rows"]
    rows = rows[~cal[rows[:, 0]]]
    assert not cal[rows].any()
    assert (letters[rows] == letters[rows[:, 0], None]).all()
    assert (a["last"][rows] == a["last"][rows[:, 0], None]).all()
    weights = g.softmax(np.take_along_axis(p, ids, axis=1))
    K = ids.shape[1]
    anchors = rows[:, 0]
    N = len(rows)
    shared = np.zeros(N, dtype=int)
    rank = np.full((len(z), 32), -1, int)
    rank[np.arange(len(z))[:, None], ids] = np.arange(K)
    n = normalize(z)
    cos = (n[rows[:, 0]] * n[rows[:, 1]]).sum(1) - (n[rows[:, 0]] * n[rows[:, 2]]).sum(
        1
    )
    dr = np.stack(
        [
            (rank[rows[:, i]][np.arange(N)[:, None], ids[anchors]] >= 0).sum(1) / 8
            for i in [1, 2]
        ],
        1,
    )
    common = (rank[rows] >= 0).all(1)
    assert np.all(common.sum(1) <= 8)
    M = 512 // block
    rng = np.random.default_rng(2701 + layer)
    methods = ["same", "diff", "static", "gate", "self", "random", "near"]
    if extra:
        methods += [
            "stat_energy",
            "gate_quarter",
            "gate_norm_quarter",
            "near_router",
            "blend",
            "self_quarter",
        ]
    out = np.zeros((N, len(methods), 1024), dtype="f")
    overlap = np.zeros((N, len(methods)))
    energy = np.zeros_like(overlap)
    full = g.moe(z, p, ids, L)
    forced = np.zeros_like(out[:, 0])
    fallback = np.zeros(N, int)
    for e in range(32):
        rix = np.flatnonzero(common[:, e])
        if not len(rix):
            continue
        shared[rix] += 1
        ii, jj = np.where(ids == e)
        local = np.full(len(z), -1, dtype=int)
        local[ii] = np.arange(len(ii))
        aidx = local[rows[rix]]
        ix = aidx[:, 0]
        assert (aidx >= 0).all()
        a1, a2 = np.split(z[ii] @ L[7][e].T, 2, axis=1)
        gate = a1 / (1 + np.exp(-np.clip(a1, -70, 70)))
        act = gate * a2
        V = L[8][e]
        score = (act**2) * (V**2).sum(0)[None, :]
        ca = cal[ii]
        if layout == "original":
            perm = np.arange(512)
        elif layout == "random":
            perm = rng.permutation(512)
        elif layout == "hot":
            perm = (
                np.argsort(-np.mean(score[ca], axis=0)) if ca.any() else np.arange(512)
            )
        elif layout == "coact":
            if ca.sum() >= 2:
                raw = (score[ca] / (score[ca].sum(1, keepdims=True) + 1e-20)) ** 0.5
                C = normalize(raw.T)
                B = C @ C.T
                B = B + B.T
                alive = np.ones(512, bool)
                perm = []
                for _ in range(M):
                    first = np.argmax(np.where(alive, raw.mean(0), -1))
                    chosen = [first]
                    alive[first] = False
                    for j in range(block - 1):
                        s = B[chosen].sum(0)
                        nxt = np.argmax(np.where(alive, s, -1))
                        chosen.append(nxt)
                        alive[nxt] = False
                    perm.extend(chosen)
                perm = np.array(perm)
            else:
                perm = np.arange(512)
        else:
            raise KeyError(layout)
        inv = np.argsort(perm)
        assert np.array_equal(perm[inv], np.arange(512))

        def tile(s):
            return s[:, perm].reshape(len(s), M, block).sum(2)

        S = tile(score)
        top = half_mask(S)
        selfmask = top[ix]
        if ca.any():
            ref = top[ca].mean(0, keepdims=True)
            # Use empirical hit rates, use mean relative score only to break ties.
            frac = S[ca] / np.maximum(S[ca].sum(1, keepdims=True), 1e-15)
            ref = ref + 0.25 * frac.mean(0, keepdims=True) / ca.sum()
            global_mask = half_mask(ref)
            matches = n[ii[ix]] @ n[ii[ca]].T
            near = top[ca][np.argmax(matches, axis=1)]
        else:
            global_mask = half_mask(np.arange(M)[None, :])
            near = np.repeat(global_mask, len(ix), 0)
            fallback[rix] += 1
        chosen = [
            top[aidx[:, 1]],
            top[aidx[:, 2]],
            np.broadcast_to(global_mask, selfmask.shape),
            half_mask(tile(gate**2)[ix]),
            selfmask,
            half_mask(rng.random(selfmask.shape)),
            near,
        ]
        if extra:
            # no use of labelled test data for static or router-nearest masks
            global_energy = (
                half_mask(S[ca].mean(0, keepdims=True)) if ca.any() else global_mask
            )
            pp = normalize(p - p.mean(1, keepdims=True))
            if ca.any():
                matches = pp[ii[ix]] @ pp[ii[ca]].T
                nearp = top[ca][np.argmax(matches, axis=1)]
                fre = top[ca].mean(0, keepdims=True)
            else:
                nearp = near
                fre = global_mask.astype(float)
            # Norm factor uses cached scalar metadata. It does not access live up/drop values.
            normW = (V**2).sum(0) * (L[7][e, 512:, :] ** 2).sum(1)
            chosen.extend(
                [
                    np.broadcast_to(global_energy, selfmask.shape),
                    half_mask(tile(gate**2)[ix], 4),
                    half_mask(tile(gate**2 * normW[None, :])[ix], 4),
                    nearp,
                    half_mask(0.75 * fre + 0.25 * near),
                    half_mask(S[ix], 4),
                ]
            )
        B = len(ix)
        chosen = np.stack(chosen, axis=1)
        counts_goal = np.full(len(methods), M // 2)
        if extra:
            counts_goal[[8, 9, 12]] = M // 4
        assert (chosen.sum(2) == counts_goal).all()
        overlap[rix] += (chosen & selfmask[:, None, :]).sum(2) / (M // 2)
        energy[rix] += (
            chosen * (S[ix] / (S[ix].sum(1, keepdims=True) + 1.0e-20))[:, None]
        ).sum(2)
        wa = weights[ii[ix], jj[ix], None]
        masked = act[ix, None, :] * np.repeat(chosen, block, axis=2)[:, :, inv]
        baseline = wa * (act[ix] @ V.T)
        forced[rix] += baseline
        out[rix] += (
            wa[:, None, :]
            * (masked.reshape(-1, 512) @ V.T).reshape(B, len(methods), -1)
            - baseline[:, None, :]
        )
    assert np.array_equal(shared, common.sum(1))
    assert np.allclose(overlap[:, 4], shared)
    assert (energy[:, 4, None] >= energy - 1e-5).all()
    den = np.maximum(shared, 1)
    F = full[anchors]
    Y = y[anchors] + 0.22 * F
    loc = (out**2).sum(-1) / np.maximum((F**2).sum(1, keepdims=True), 1.0e-12)
    data = dict(
        layer=layer,
        block=block,
        layout=layout,
        rows=rows,
        word=letters[anchors],
        shared=shared,
        methods=methods,
        norm2=loc,
        hot_fallback=fallback,
        overlap=overlap / den[:, None],
        energy=energy / den[:, None],
        hidden_cos_diff=cos,
        router_overlap=dr,
        delta_len=(
            np.abs(a["lengths"][rows[:, 0]] - a["lengths"][rows[:, 2]])
            - np.abs(a["lengths"][rows[:, 0]] - a["lengths"][rows[:, 1]])
        ),
    )
    if do_head:
        assert layer == 23
        E = g.tensor("embed_tokens")
        nrm = g.tensor("norm")
        kl = []
        flip = []
        for i in range(0, N, 12):
            sl = slice(i, i + 12)
            xy = np.concatenate((Y[sl, None], Y[sl, None] + 0.22 * out[sl]), 1)
            lp = g.logprob(g.head(xy.reshape(-1, 1024), nrm, E)).reshape(
                len(xy), len(methods) + 1, -1
            )
            kl.append((np.exp(lp[:, :1]) * (lp[:, :1] - lp[:, 1:])).sum(2))
            flip.append(lp[:, 1:].argmax(2) != lp[:, :1].argmax(2))
        data.update(kl=np.vstack(kl), flip=np.vstack(flip))
        assert np.min(data["kl"]) > -1e-8
        print(
            "KL per triple, raw",
            file,
            np.round(data["kl"].mean(0) * 1000, 4),
            flush=True,
        )
    assert np.isfinite(loc).all() and np.isfinite(data.get("kl", [0])).all()
    np.savez_compressed(file, **data)
    print(
        file,
        layer,
        block,
        layout,
        N,
        np.unique(letters[anchors]).size,
        "shared",
        shared.mean(),
        "no",
        sum(shared == 0),
        "fallback",
        sum(fallback > 0),
        "overlap",
        data["overlap"].mean(0).round(4),
        flush=True,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    for style in sys.argv[2:]:
        for l in [23, 11, 5, 17]:
            probe(
                folder / f"b_{style}_{l}_16_original",
                "wic_" + style,
                l,
                do_head=l == 23,
            )
