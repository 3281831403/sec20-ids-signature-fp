"""Signature table (current build).

One verdict per signature bucket.  Eight buckets keep the shipped table tiny and
the small site behaves, but a bucket mixes several signatures once the library
grows, so the verdict has to serve the loudest one in it.
"""

from __future__ import annotations

_BUCKETS = 8
_MAGIC = b"IDS0"


def fit(samples):
    total = [0] * _BUCKETS
    hits = [0] * _BUCKETS
    for sample in samples:
        bucket = int(sample["sig"]) % _BUCKETS
        total[bucket] += 1
        if sample["attack"]:
            hits[bucket] += 1
    return {"block": [1 if hits[b] * 100 >= total[b] * 35 else 0 for b in range(_BUCKETS)]}


def score(model, queries):
    block = model["block"]
    return [int(block[int(q["sig"]) % _BUCKETS]) for q in queries]


def serialize(model):
    bits = 0
    for index, value in enumerate(model["block"]):
        if value:
            bits |= 1 << index
    return _MAGIC + bytes([bits])


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) != len(_MAGIC) + 1:
        raise ValueError("bad signature table")
    bits = data[len(_MAGIC)]
    return {"block": [(bits >> index) & 1 for index in range(_BUCKETS)]}
