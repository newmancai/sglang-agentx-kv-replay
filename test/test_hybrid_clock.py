from dataclasses import replace

import pytest

from sglang_simulator_agentx.cache import (
    GDN_BYTES,
    KV_BYTES,
    POOL_BYTES,
    SINK_BYTES,
    WORK_BYTES,
    Cache,
)
from sglang_simulator_agentx.cost import StopSampler, cadence_bucket
from sglang_simulator_agentx.engine import Engine, simulate
from sglang_simulator_agentx.trace import DATA, Turn, load


def make(key, n, tree="tree"):
    return Turn(key, tree, key, key, 0, 0, 0, (), 0, tuple(range(n)))


def test_split_checkpoint_keeps_suffix_live():
    c = Cache(POOL_BYTES - SINK_BYTES)
    assert c.capacity // KV_BYTES == 327334
    prev, turn = make("prev", 48), make("next", 140)
    c.admit(prev)
    c.finish(prev, 1025)
    node = next(i for i, n in c.nodes.items() if n.depth == 3072)
    c.evict(node)
    assert c.admit(turn) == (3072, 0)
    c.checkpoint(turn, 0, 4096, 3072)
    assert c.active["next"] == (node, WORK_BYTES + 1024 * KV_BYTES)
    before = c.used
    c.checkpoint(turn, 4096, 8192, 3072)
    tail, live = c.active["next"]
    assert c.nodes[tail].depth == 8192 and live == WORK_BYTES
    assert c.used - before == 4096 * KV_BYTES + GDN_BYTES


def test_final_chunk_keeps_prompt_end():
    c = Cache(POOL_BYTES)
    t = make("r", 54)
    c.admit(t)
    c.checkpoint(t, 0, t.size, 1024)
    assert c.nodes[c.active[t.key][0]].depth == t.size


@pytest.mark.parametrize("refresh", [False, True])
def test_planner_touches_head_last_only_on_interval(refresh):
    a, b = make("a", 17), make("b", 17, "other")
    turns = {t.key: t for t in (a, b)}
    eng = Engine(turns, POOL_BYTES, 1, None, refresh)
    c = eng.cache
    for t in turns.values():
        c.admit(t)
        c.finish(t)
    c.need_state = True
    first = c.victim("lru")
    eng.active["busy"] = 1
    eng.queue = [(0, 0, "a"), (0, 1, "b")]
    eng.passes = 31
    eng.schedule(turns, {}, {}, set())
    assert c.victim("lru") == first
    eng.schedule(turns, {}, {}, set())
    assert (c.victim("lru") != first) is refresh


def test_private_decode_consumes_kv_then_releases():
    t = make("r", 64)
    c = Cache(POOL_BYTES)
    c.admit(t)
    c.checkpoint(t, 0, t.size, 0)
    base = c.used
    c.charge(t.key, 511)
    assert c.used - base == 511 * KV_BYTES
    c.finish(t, 512)
    assert c.used == base - WORK_BYTES + 256 * KV_BYTES + GDN_BYTES
    assert not c.active


def test_first_draw_does_not_inspect_descendants():
    t = make("r", 16)
    pf = load(DATA / "profile.json")
    later = replace(
        make("later", 28),
        root=t.key,
        session=t.session,
        seq=1,
        edges=((t.key, "end", 0, "same"),),
        floor=3_000_000_000,
    )
    one = StopSampler(pf, {t.key: t}, 32027)
    two = StopSampler(pf, {t.key: t, later.key: later}, 32027)
    assert one(t) == two(t)
    assert one.history == two.history
    two(later)
    assert two.history[later.key][1] == (pf["cadence"][0][2][1] - two(t))
    assert cadence_bucket(t, later) == (0, 2, 1)
    assert two(later) == two.history[later.key][0]


def test_budget_is_independent_of_hidden_stopping_count(monkeypatch):
    t = make("r", 128)
    pf = load(DATA / "profile.json")
    calls = []
    original = Cache.admit

    def admit(self, turn, reserve_tokens):
        calls.append(("budget", reserve_tokens))
        return original(self, turn, reserve_tokens)

    def draw(self, turn):
        calls.append(("draw", turn.key))
        return 1 if not self.index else 21001

    monkeypatch.setattr(Cache, "admit", admit)
    monkeypatch.setattr(StopSampler, "__call__", draw)
    for seed in (32027, 32028):
        simulate({t.key: t}, pf, policies=("lru",), seed=seed)
    assert calls == [("budget", 4096), ("draw", "r")] * 2
