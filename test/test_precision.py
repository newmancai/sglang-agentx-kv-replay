from dataclasses import replace

from sglang_simulator_agentx.cache import GDN_BYTES, KV_BYTES, POOL_BYTES, Cache
from sglang_simulator_agentx.trace import Turn


def prompt(n=65):
    return Turn("a", "t", "a", "s", 0, 0, 0, (), 0, tuple(range(n)))


def test_radix_splits_last_token_with_no_phantom_state():
    c = Cache(POOL_BYTES)
    t = prompt()
    c.admit(t)
    last = c.finish(t)
    used = c.used
    assert c.match(t) == (4159, c.nodes[c.nodes[last].parent].parent)
    assert c.nodes[c.nodes[last].parent].depth == 4159
    assert c.used == used and c._span(last) == 1
    c.evict(last)
    assert c.used == used - KV_BYTES - GDN_BYTES
    remaining = c.match(t)
    assert remaining[0] == 4159 and c.nodes[remaining[1]].depth == 4096


def test_greedy_continuations_share_only_with_identical_prompts():
    c = Cache(POOL_BYTES)
    t = prompt()
    c.admit(t)
    node = c.finish(t, 389)
    for k in ("b", "c"):
        dup = replace(t, key=k)
        c.admit(dup)
        before = c.seq
        assert c.finish(dup, 389) == node
        assert c.seq == before
    x = replace(t, key="x", blocks=(*t.blocks, 404, 405, 406, 407))
    full, joint = c.match(x)
    assert full == c.nodes[joint].depth == t.size
    assert c.nodes[node].depth == 4352


def test_replayed_prefill_stores_generated_suffix_until_next_grid():
    c = Cache(POOL_BYTES)
    t = prompt(3022)
    c.admit(t)
    c.publish(t, 192512)
    c.retract("a")
    assert c.admit(t, replay=489) == (192512, 192512)
    c.checkpoint(t, 192512, t.size + 489, 0)
    i, work = c.active["a"]
    assert c.nodes[i].depth == 193856
    assert work == c.work_bytes + 41 * KV_BYTES
    assert c.nodes[c.finish(t, 955)].depth == 194304


def test_off_grid_finish_without_a_decode_crossing():
    c = Cache(POOL_BYTES)
    t = prompt(1476)
    c.admit(t)
    c.checkpoint(t, 0, 92823, 0)
    c.checkpoint(t, 92823, t.size, 0)
    assert c.nodes[c.finish(t, 14)].depth == 94423
