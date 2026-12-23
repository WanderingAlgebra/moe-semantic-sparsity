from pathlib import Path
import numpy as np
import granite as g
import gzip, json, hashlib
from collections import Counter


def sources(split="test"):
    p = Path("gr") / ("swords_" + split + ".json.gz")
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == {
            "test": "f94b6b73c52fd4bd549180bc119d44e9f9097ec78240a8b42363add158e58480",
            "dev": "bc3570786455a05f11fcb4fc7f54e117642d5fb5e98f19355028c5c7ee00c954",
        }[split]
    )
    d = json.load(gzip.open(p))
    from collections import defaultdict

    lex = defaultdict(list)
    for k, item in d["substitutes"].items():
        w = item["substitute"]
        tid = item["target_id"]
        label = d["substitute_labels"][k]
        ids = g.enc(" " + w)
        if (
            len(ids) != 1
            or not w.isalpha()
            or d["targets"][tid]["target"].lower() == w.lower()
        ):
            continue
        lex[tid].append((label.count("TRUE") / len(label), w, ids[0]))
    rows = []
    seen = set()
    for tid, t in sorted(d["targets"].items()):
        w = t["target"]
        text = d["contexts"][t["context_id"]]["context"]
        a = t["offset"]
        b = a + len(w)
        if (
            w.lower() in seen
            or a < 1
            or text[a - 1] != " "
            or text[a:b].lower() != w.lower()
        ):
            continue
        ids = g.enc(" " + text[a:b])
        pre = g.enc(text[: a - 1])
        nxt = g.enc(text[b:])
        if (
            len(ids) != 1
            or len(pre) < 8
            or len(nxt) < 5
            or (pre + ids + nxt) != g.enc(text)
        ):
            continue
        cand = [
            r
            for r in lex[tid]
            if r[2] != ids[0]
            and g.enc(text[:a] + r[1] + text[b:]) == pre + [r[2]] + nxt
        ]
        pos = sorted((r for r in cand if r[0] > 0.5), key=lambda z: (-z[0], z[1]))
        neg = [r for r in cand if r[0] == 0]
        if not pos or not neg:
            continue
        good = pos[0]
        bad = min(
            neg,
            key=lambda z: (
                abs(len(z[1]) - len(good[1])),
                abs(np.log1p(z[2]) - np.log1p(good[2])),
                z[1],
            ),
        )
        rows.append((tid, pre[-24:], [ids[0], good[2], bad[2]], nxt[:5]))
        seen.add(w.lower())
    order = np.random.default_rng(22252).permutation(len(rows))
    print("eligible", len(rows), "kept", len(rows) // 8 * 8, flush=True)
    return [rows[i] for i in order[: len(rows) // 8 * 8]]


