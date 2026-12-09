"""Signature table (current build).

One verdict bit per signature, no bucketing: the table is a 1-byte space
header plus a bitmap, so 128 signatures fit in 17 bytes, well under the
24-byte slot ceiling.  ``fit`` counts attack and total hits per signature
from the training samples, then blocks the prefix of signatures ranked by
observed attack share that maximises the F1 of the training traffic — so
low-confidence signatures stay open instead of flooding the duty channel
with self-made false positives.
"""

from __future__ import annotations

# 1 header byte + 23 bitmap bytes = 24 byte ceiling, so up to 184 signatures.
_MAX_SPACE = 184


def fit(samples):
    max_sig = -1
    for sample in samples:
        sig = int(sample["sig"])
        if sig > max_sig:
            max_sig = sig
    space = min(max_sig + 1, _MAX_SPACE)
    attack = [0] * space
    total = [0] * space
    n_attack = 0
    for sample in samples:
        sig = int(sample["sig"])
        if sig >= space:
            continue
        total[sig] += 1
        if sample["attack"]:
            attack[sig] += 1
            n_attack += 1

    # Rank signatures by observed attack share and grow the block set while
    # the training F1 keeps improving; deterministic tie-break on the id.
    order = sorted(
        (i for i in range(space) if attack[i]),
        key=lambda i: (-attack[i] / total[i], i),
    )
    best_block = []
    best_f1 = 0.0
    tp = fp = 0
    chosen = []
    for i in order:
        tp += attack[i]
        fp += total[i] - attack[i]
        fn = n_attack - tp
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn)
        chosen.append(i)
        if f1 > best_f1:
            best_f1 = f1
            best_block = list(chosen)
    blocked = set(best_block)
    return {"space": space, "block": [1 if i in blocked else 0 for i in range(space)]}


def score(model, queries):
    space = model["space"]
    block = model["block"]
    preds = []
    for query in queries:
        sig = int(query["sig"])
        preds.append(int(block[sig]) if 0 <= sig < space else 0)
    return preds


def serialize(model):
    space = model["space"]
    out = bytearray([space])
    bits = 0
    for index in range(space):
        if model["block"][index]:
            bits |= 1 << (index & 7)
        if index & 7 == 7:
            out.append(bits)
            bits = 0
    if space & 7:
        out.append(bits)
    return bytes(out)


def deserialize(data):
    if not data or len(data) > 24:
        raise ValueError("bad signature table")
    space = data[0]
    if len(data) != 1 + (space + 7) // 8:
        raise ValueError("bad signature table")
    block = [(data[1 + index // 8] >> (index & 7)) & 1 for index in range(space)]
    return {"space": space, "block": block}
