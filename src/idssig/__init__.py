"""Signature table (current build).

One verdict per signature id, learned from observed traffic.  Each signature
draws attack and benign traffic with a stationary, signature-specific mix, so a
single bit per signature is enough to separate the attack-heavy ids from the
benign-heavy ids without any modulo bucketing.

Fit counts, per signature, how often it fired on attack versus benign samples,
ranks signatures by their observed attack rate and picks the prefix of that
ranking whose block decisions maximise the empirical F1 score (the same metric
the acceptance run uses).  The shipped table is a compact bitmask: a four-byte
magic followed by one bit per signature, so a 128-signature library fits in
twenty bytes, under the 24-byte ceiling.
"""

from __future__ import annotations

_MAGIC = b"IDS1"


def fit(samples):
    space = 0
    attack_count = []
    benign_count = []
    for sample in samples:
        sig = int(sample["sig"])
        if sig >= space:
            grow = sig + 1 - space
            attack_count.extend([0] * grow)
            benign_count.extend([0] * grow)
            space = sig + 1
        if sample["attack"]:
            attack_count[sig] += 1
        else:
            benign_count[sig] += 1

    total_count = [a + b for a, b in zip(attack_count, benign_count)]
    # Never-seen signatures rate 0.0 and sort last; ties break on id so the
    # table is fully deterministic across repeated fits.
    order = sorted(
        range(space),
        key=lambda s: (
            attack_count[s] / total_count[s] if total_count[s] else 0.0,
            -s,
        ),
        reverse=True,
    )

    total_attacks = sum(attack_count)
    block = [0] * space
    if total_attacks:
        tp = fp = 0
        best_f1 = -1.0
        best_prefix = 0
        for prefix, sig in enumerate(order, start=1):
            tp += attack_count[sig]
            fp += benign_count[sig]
            fn = total_attacks - tp
            f1 = (2.0 * tp) / (2.0 * tp + fp + fn)
            # On a tie keep the smaller blocking set: equal recall with fewer
            # blocked signatures means fewer device-generated false alerts.
            if f1 > best_f1:
                best_f1 = f1
                best_prefix = prefix
        for sig in order[:best_prefix]:
            block[sig] = 1
    return {"space": space, "block": block}


def score(model, queries):
    block = model["block"]
    size = len(block)
    # An id never seen while fitting carries no evidence of attacks, so it
    # defaults to allow rather than indexing past the learned table.
    return [int(block[sig] if (sig := int(q["sig"])) < size else 0) for q in queries]


def serialize(model):
    block = model["block"]
    mask_len = (len(block) + 7) // 8
    mask = bytearray(mask_len)
    for index, value in enumerate(block):
        if value:
            mask[index >> 3] |= 1 << (index & 7)
    return _MAGIC + bytes(mask)


def deserialize(data):
    if len(data) < len(_MAGIC) or not data.startswith(_MAGIC):
        raise ValueError("bad signature table")
    mask = data[len(_MAGIC):]
    block = [(mask[index >> 3] >> (index & 7)) & 1 for index in range(len(mask) * 8)]
    return {"space": len(block), "block": block}
