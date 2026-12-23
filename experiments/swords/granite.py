"""Small, inference-only Granite 3.1 MoE base reader. Promotes public BF16 tensors to FP32 one layer at a time."""

import json, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

root = Path("gr")
tok = Tokenizer.from_file(str(root / "tokenizer.json"))


def enc(s):
    return tok.encode(s).ids


def word(s):
    a = enc(" " + s)
    assert len(a) == 1, (s, a)
    return a[0]


def softmax(x):
    a = np.exp(x - x.max(axis=-1, keepdims=True))
    return a / a.sum(axis=-1, keepdims=True)


def logprob(x):
    y = x.astype(np.float64)
    y -= y.max(-1, keepdims=True)
    return y - np.log(np.exp(y).sum(-1, keepdims=True))


def rms(x, w):
    return x * w / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1.0e-6)


def index():
    files = {}
    for file in root.glob("*.safetensors"):
        with file.open("rb") as fo:
            off = int.from_bytes(fo.read(8), "little") + 8
            header = json.loads(fo.read(off - 8))
        for name, m in header.items():
            if name == "__metadata__":
                continue
            assert m["dtype"] == "BF16"
            a, b = m["data_offsets"]
            shape = tuple(m["shape"])
            assert 2 * np.prod(shape) == b - a
            files[name] = file, off + a, shape
    return files


files = index()


def tensor(key):
    file, offset, shape = files["model." + key + ".weight"]
    v = np.memmap(file, mode="r", offset=offset, dtype="<u2", shape=shape)
    return (v.astype("uint32") << 16).view("float32")


def layer(i):
    def t(s):
        return tensor(f"layers.{i}." + s)

    return [
        t(k)
        for k in [
            "input_layernorm",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "post_attention_layernorm",
            "block_sparse_moe.router.layer",
            "block_sparse_moe.input_linear",
            "block_sparse_moe.output_linear",
        ]
    ]


def attention(x, L):
    B, T, D = x.shape
    a = rms(x, L[0])

    def head(w):
        return (a @ w.T).reshape(B, T, -1, 64).transpose(0, 2, 1, 3)

    q, k, v = map(head, L[1:4])
    fr = (
        np.arange(T, dtype="f")[:, None]
        * np.power(np.float32(1500000), -np.arange(32, dtype="f") / 32)[None, :]
    )
    cs = np.cos(fr)
    sn = np.sin(fr)

    def rot(x):
        u, v = np.split(x, 2, axis=-1)
        return np.concatenate((cs * u - sn * v, cs * v + sn * u), axis=-1)

    q = rot(q)
    k = rot(k)
    scores = (q @ np.repeat(k, 2, axis=1).swapaxes(-1, -2)) * (1.0 / 64)
    scores[:, :, *np.triu_indices(T, k=1)] = -np.inf
    out = (
        (softmax(scores) @ np.repeat(v, 2, axis=1))
        .transpose(0, 2, 1, 3)
        .reshape(B, T, D)
    )
    return x + 0.22 * (out @ L[4].T)


def activate(z, U, V):
    m = z @ U.T
    a, b = np.split(m, 2, axis=-1)
    return ((a / (1 + np.exp(-np.clip(a, -70, 70)))) * b) @ V.T


def moe(z, p, ids, L):
    out = np.zeros_like(z)
    w = softmax(np.take_along_axis(p, ids, axis=1))
    for e in range(32):
        i, j = np.where(ids == e)
        if len(i):
            out[i] += w[i, j, None] * activate(z[i], L[7][e], L[8][e])
    return out


def head(x, n, embed):
    return (rms(x, n) @ embed.T) / 6


def forward(seqs, save=None, bs=32, access=(5, 11, 17, 23), previous=False):
    n = len(seqs)
    order = np.argsort(list(map(len, seqs)), kind="stable")
    data = {}
    embed = tensor("embed_tokens")
    batch = []
    st = time.time()
    for start in range(0, n, bs):
        ix = order[start : start + bs]
        b = len(ix)
        u = [seqs[j] for j in ix]
        pos = np.array(list(map(len, u))) - 1
        t = pos.max() + 1
        assert pos.min() >= 1
        tokens = np.array([s + [0] * (t - len(s)) for s in u])
        batch.append([ix, pos, embed[tokens] * 12.0])

    def store(name, ix, arr):
        if name not in data:
            data[name] = np.empty((n, *arr.shape[1:]), arr.dtype)
        data[name][ix] = arr

    for l in range(24):
        L = layer(l)
        for item in batch:
            ix, pos, x = item
            end = np.arange(len(ix)) * x.shape[1] + pos
            y = attention(x, L).reshape(-1, 1024)
            if l == 23 and not previous:
                y = y[end]
                end = np.arange(len(ix))
            z = rms(y, L[5])
            p = z @ L[6].T
            ids = np.argsort(-p, axis=-1, kind="stable")[:, :8]
            if l in access:
                store("p%d" % l, ix, p[end])
                store("ids%d" % l, ix, ids[end])
                if previous:
                    store("h%d" % l, ix, ids[end - 1])
                if l == 23:
                    store("y", ix, y[end])
                    store("z", ix, z[end])
                else:
                    store("z%d" % l, ix, z[end])
            if l == 23:
                continue
            item[2] = (y + 0.22 * moe(z, p, ids, L)).reshape(x.shape)
        if l % 4 == 3:
            print(
                "forward", l + 1, n, "elapsed", round(time.time() - st, 2), flush=True
            )
    if save is not None:
        np.savez(save, **data)
    return data


def pred(d):
    L = layer(23)
    n = tensor("norm")
    embed = tensor("embed_tokens")
    return head(d["y"] + 0.22 * moe(d["z"], d["p23"], d["ids23"], L), n, embed)


if __name__ == "__main__":
    prompts = [
        "The capital of France is",
        "The capital of England is",
        "The opposite of hot is",
        "Two plus two equals",
        "In the United States of",
        "Water freezes at",
        "The largest planet in our solar system is",
        "Once upon a",
    ]
    seqs = list(map(enc, prompts))
    d = forward(seqs, bs=8)
    a = pred(d)
    for s, v in zip(prompts, a):
        print(
            s,
            [
                (tok.decode([i]), round(float(softmax(v)[i]), 3))
                for i in np.argsort(-v)[:4]
            ],
        )
    d2 = forward(seqs, bs=1, previous=True)
    b = pred(d2)
    print("padding", np.abs(a - b).max(), (d["ids23"] == d2["ids23"]).mean())
