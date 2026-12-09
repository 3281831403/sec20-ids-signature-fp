"""Public acceptance tests for sec20-ids-signature-fp.

Every case restores the shipped table from its bytes and only then scores, so
the byte ceiling and the quality floor are both checked in the same run.
"""

from __future__ import annotations

import random

import idssig as mod

QUALITY_MIN = 0.8
SIZE_MAX = 24


def _attack_weight(index):
    return 30 if index % 11 == 0 else (1 if index % 3 == 0 else 0)


def _benign_weight(index):
    return 30 if index % 5 == 1 else (2 if index % 7 == 0 else 0)


def _pick(rng, weights):
    total = sum(weights)
    point = rng.random() * total
    seen = 0.0
    for index, weight in enumerate(weights):
        seen += weight
        if point <= seen:
            return index
    return len(weights) - 1


def make_workload(seed, dist=0, n_samples=None, n_queries=None, space=None):
    if space is None:
        space = 96
    if n_samples is None:
        n_samples = space * 22
    if n_queries is None:
        n_queries = space * 9
    rate = (0.42, 0.28, 0.55, 0.38)[dist % 4]
    scale = (1.0, 0.80, 1.3, 0.90)[dist % 4]
    rng = random.Random(seed)
    attack_weights = [_attack_weight(i) * scale for i in range(space)]
    benign_weights = [_benign_weight(i) * (2.0 - scale) for i in range(space)]
    samples = []
    for _ in range(n_samples):
        hot = rng.random() < rate
        sig = _pick(rng, attack_weights if hot else benign_weights)
        samples.append({"sig": sig, "port": rng.randrange(4), "attack": 1 if hot else 0})
    queries = []
    truth = []
    for _ in range(n_queries):
        hot = rng.random() < rate
        sig = _pick(rng, attack_weights if hot else benign_weights)
        queries.append({"sig": sig, "port": rng.randrange(4)})
        truth.append(1 if hot else 0)
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth, queries):
    tp = fp = fn = 0
    for pred, want in zip(preds, truth):
        if pred and want:
            tp += 1
        elif pred and not want:
            fp += 1
        elif want and not pred:
            fn += 1
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)



def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(module, seed, **kw):
    work = make_workload(seed, **kw)
    model = module.fit(work["samples"])
    data = module.serialize(model)
    assert isinstance(data, (bytes, bytearray)), "serialize must return bytes"
    assert len(data) > 0
    restored = module.deserialize(bytes(data))
    before = module.score(model, work["queries"])
    preds = module.score(restored, work["queries"])
    assert preds == before, "the restored table must behave the same"
    _check_shape(preds, work["queries"])
    return quality_of(preds, work["truth"], work["queries"]), len(data)


def _assert_balanced(seed, **kw):
    quality, size = measure(mod, seed, **kw)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX

def test_mixed_signature_traffic():
    _assert_balanced(51, dist=0, space=96)

def test_low_attack_rate_traffic():
    _assert_balanced(52, dist=1, space=112)

def test_high_attack_rate_traffic():
    _assert_balanced(53, dist=2, space=128)

def test_shifted_signature_traffic():
    _assert_balanced(54, dist=3, space=96, n_samples=2800, n_queries=1200)

def test_table_is_stable():
    first = measure(mod, 55, dist=1, space=96)
    second = measure(mod, 55, dist=1, space=96)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX
