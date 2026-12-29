import hashlib
import struct
from copy import deepcopy

import pytest
from weka import convert

from sglang_simulator_agentx.cache import POLICIES, POOL_BYTES, Cache, CacheLayout
from sglang_simulator_agentx.cli import forecast
from sglang_simulator_agentx.metrics import ledger, score
from sglang_simulator_agentx.trace import (
    load,
    read_trace,
    recorded_history,
    token_digest,
)


def history(ids):
    return recorded_history(
        {
            "conversations": [
                [
                    dict(
                        delta_token_ids=ids, messages=[{"role": "user", "content": "a"}]
                    ),
                ]
            ]
        }
    )


def turn(ids):
    return read_trace(history(ids))["0/m0"]


def test_explicit_keys_cross_block_boundary():
    cache = Cache(POOL_BYTES)
    a = turn(list(range(192)))
    b = turn(list(range(97)) + [333] * 95)
    cache.admit(a)
    cache.finish(a)
    full, idx = cache.match(b)
    assert full == 97 and cache.nodes[idx].depth == 0
    assert cache.match(a)[0] == 191
    other = turn([999] + list(range(1, 192)))
    assert cache.match(other)[0] == 0


def test_short_full_attention():
    cache = Cache(POOL_BYTES, CacheLayout(state_bytes=0))
    a, b = turn([7, 4, 6]), turn([7, 4, 5])
    cache.admit(a)
    cache.finish(a)
    full, idx = cache.match(b)
    assert full == cache.nodes[idx].depth == 2
    assert cache.used == 3 * cache.kv_bytes


def test_tlru_release_path_on_retract():
    cache = Cache(POOL_BYTES)
    t = turn([1] * 12288)
    cache.admit(t)
    for depth in (4096, 8192, 12288):
        cache.publish(t, depth)
    leaf = cache.active[t.key][0]
    parent = cache.nodes[leaf].parent
    cache.retract(t.key)
    assert cache.nodes[parent].history == 12288
    assert cache.reserve_chunk(64, checkpoint=False)
    assert cache.victim("tlru") == leaf
    cache.evict(leaf)
    assert cache.victim("tlru") == parent
    assert cache._priority(parent, "tlru")[0]


def test_prompt_namespace_and_ledger():
    anon = read_trace(convert(load("examples/weka.json")))["0/m0"]
    ids = anon.tokens()
    assert token_digest(ids) == hashlib.sha256(struct.pack("<128I", *ids)).hexdigest()
    assert token_digest(ids) == token_digest(turn(ids).tokens())


@pytest.mark.parametrize(
    "field",
    [
        "assistant_token_ids",
        "output_ids",
        "cached_tokens",
        "full",
        "joint",
        "admit",
        "sent",
        "end",
    ],
)
def test_no_observation_fields(field):
    src = history([1, 2])
    src["conversations"][0][0][field] = 1
    with pytest.raises(ValueError, match="Reference-only"):
        read_trace(src)


def test_recording_cannot_change_first_prediction():
    rows = load("examples/recorded.json")
    seen = []
    for reply in ([1], [3] * 200):
        rows["conversations"][0][0]["assistant_token_ids"] = reply
        doc = recorded_history(rows)
        assert "assistant_token_ids" not in doc["conversations"][0][0]
        pred = forecast(read_trace(doc), [POOL_BYTES])
        seen.append(pred["cells"][0]["requests"][0])
    assert seen[0] == seen[1]


def test_runtime_predictor_hooks():
    class Time:
        @staticmethod
        def prefill_ns(profile, past, width):
            return 100

        @staticmethod
        def decode_ns(profile, contexts):
            return 20

    ts = read_trace(history([1] * 64))
    trial = forecast(
        ts, [POOL_BYTES], stop_sampler=lambda *_: lambda t: 3, time_predictor=Time
    )
    for cell in trial["cells"]:
        (row,) = cell["requests"]
        assert row["out"] == 3
        assert row["end"] - row["admit"] == 140


def matrix(delta):
    ts = read_trace(history([1] * 100))
    cells = [
        dict(
            policy=p,
            capacity=c,
            requests=[
                dict(key="0/m0", inp=100, cached=0, digest=token_digest([1] * 100))
            ],
        )
        for p in POLICIES
        for c in (1, 2, 3)
    ]
    ref = ledger(ts, cells, "server")
    pred = ledger(ts, deepcopy(cells), "cpu")
    for row, value in zip(pred["cells"], delta, strict=True):
        row["requests"][0]["cached"] = value
    return ts, pred, ref


@pytest.mark.parametrize(
    "values,passed,excellent",
    [
        ([1] * 12, True, True),
        ([2] * 12, True, False),
        ([2.000001] * 12, False, False),
        ([5] + [0] * 11, True, True),
        ([5.000001] + [0] * 11, False, False),
    ],
)
def test_exact_local_thresholds(values, passed, excellent):
    ts, pred, ref = matrix(values)
    scores = score([pred], [ref], [1, 2, 3], traces=[ts])
    assert scores["local_check"] == dict(
        capacities=3, passed=passed, excellent=excellent
    )
    assert scores["inputs_verified"] == 12 and len(scores["cells"]) == 12


def test_missing_policy_and_same_size_wrong_prompt():
    ts, pred, ref = matrix([1] * 12)
    ref["cells"][0]["requests"][0]["digest"] = token_digest([2] * 100)
    with pytest.raises(ValueError, match="Input token mismatch"):
        score([pred], [ref], [1, 2, 3], traces=[ts])
    ref["cells"].pop()
    with pytest.raises(ValueError, match="complete"):
        score([pred], [ref], [1, 2, 3])
