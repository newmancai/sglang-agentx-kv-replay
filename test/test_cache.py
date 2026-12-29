from copy import deepcopy
from random import Random

import pytest

from sglang_simulator_agentx.cache import (
    GDN_BYTES,
    KV_BYTES,
    POLICIES,
    Cache,
    CacheLayout,
    Node,
    rank,
)
from sglang_simulator_agentx.trace import Turn


def make(key, blocks, tree="test"):
    return Turn(key, tree, key, key, 0, 0, 0, (), 0, tuple(blocks))


def commit(cache, t):
    answer = cache.admit(t)
    assert answer is not None
    cache.finish(t)
    return answer


@pytest.mark.parametrize("blocks", [3, 4, 5, 7, 8, 9, 63, 64, 65, 130])
def test_prefill_checkpoint_grid(blocks):
    cache = Cache(1 << 30, CacheLayout(checkpoint_grid=256))
    commit(cache, make("a", range(blocks)))
    hit = blocks // 4 * 256
    assert cache.admit(make("b", range(blocks + 8))) == (hit, hit)


def test_grid_rejects_partial_page():
    with pytest.raises(ValueError):
        CacheLayout(checkpoint_grid=192)
    cache = Cache(1 << 30, CacheLayout(checkpoint_grid=256))
    t = make("a", range(70))
    cache.admit(t)
    cache.checkpoint(t, 0, 4032, 0)
    assert cache.nodes[cache.active[t.key][0]].depth == 3840
    assert cache.extend_end(0, 4096, 4096, 4032) == 3840


def test_level_two_branch_and_tail():
    layout = CacheLayout(checkpoint_grid=256, hybrid_cache_checkpoints_level=2)
    cache = Cache(1 << 30, layout)
    first = make("a", range(80))
    peer = make("b", [*range(64), 900, 901, 902, 903])
    cache.admit(first)
    cache.checkpoint(first, 0, 4096, 0)
    assert cache.active["a"][0] == 0
    cache.checkpoint(first, 4096, 5120, 0)
    cache.finish(first)
    assert cache.admit(peer) == (4096, 0)
    cache.checkpoint(peer, 0, 4096, 4096)
    cache.checkpoint(peer, 4096, 4352, 4096)
    cache.finish(peer)
    assert cache.admit(make("c", [*range(64), 910])) == (4096, 4096)


def test_level_two_removes_linear_state_only():
    cache = Cache(
        1 << 30, CacheLayout(checkpoint_grid=256, hybrid_cache_checkpoints_level=2)
    )
    commit(cache, make("a", range(64)))
    commit(cache, make("b", range(128)))
    assert len(cache.states) == 2
    commit(cache, make("c", range(192)))
    assert len(cache.states) == 2
    assert cache.admit(make("d", [*range(64), 910])) == (4096, 0)


def test_shared_partial_page_has_distinct_children():
    layout = CacheLayout(
        page_size=256, checkpoint_grid=256, hybrid_cache_checkpoints_level=2
    )
    cache = Cache(1 << 30, layout)
    first = make("a", range(12))
    second = make("b", [*range(9), 16, 17, 18])
    commit(cache, first)
    assert cache.admit(second) == (512, 0)
    cache.checkpoint(second, 0, 512, 512)
    cache.checkpoint(second, 512, 768, 512)
    cache.finish(second)
    assert cache.admit(make("c", [*range(9), 23])) == (512, 512)


def test_ancestor_state_independent():
    cache = Cache(4096 * 4 * KV_BYTES + 5 * GDN_BYTES)
    commit(cache, make("a", range(128)))
    b = make("b", range(129))
    assert cache.admit(b) == (8192, 8192)
    ancestor = next(i for i, n in cache.nodes.items() if n.depth == 4096)
    # 135/m31 regression: a pinned KV path need not pin ancestor checkpoints.
    assert list(cache.candidates()) == [ancestor]
    cache.capacity = cache.used - 1
    cache.reclaim("lru")
    assert not cache.nodes[ancestor].state
    assert cache.match(make("c", range(65))) == (4159, 0)
    assert cache.nodes[cache.match(b)[1]].depth == 8192


def test_no_future_split_or_cross_tree_hit():
    c = Cache(500000000)
    commit(c, make("a", [1, 2, 3]))
    assert c.match(make("b", [1, 2, 4])) == (128, 0)
    assert c.match(make("c", [1, 2, 3])) == (191, 0)
    assert c.match(make("d", [1, 2, 3, 4], "other")) == (0, 0)
    commit(c, make("b", [1, 2, 4]))
    assert commit(c, make("c", [1, 2, 3, 5])) == (192, 192)


def test_rank():
    cold = Node(0, (1,), 6400, 1, 2, 6400, hits=3)
    fresh = Node(0, (2,), 64, 2, 0, 7000)
    assert rank(cold, "lru", 6336) < rank(fresh, "lru", 0)
    for policy in ("slru", "priority"):
        assert rank(cold, policy, 6336) > rank(fresh, policy, 0)
    # Trimming the deeper branch leaves 6336 tokens, over its 1280-token floor.
    assert rank(cold, "tlru", 6336) < rank(fresh, "tlru", 0)
    cold.last = 3
    assert rank(cold, "tlru", 6336) < rank(fresh, "tlru", 0)


def test_tlru_keeps_exact_parent_depth_after_page_split():
    c = Cache(500000000)
    commit(c, make("peer", range(96), "b"))
    commit(c, make("old", range(144)))
    assert c.match(make("same", range(128)))[0] == 8191
    for depth in (6144, 9216, 8192):
        i = c.victim("tlru")
        assert c.nodes[i].depth == depth
        c.evict(i)
    # Both trim candidates retain their original high-water history.
    # 9216 - 5120 = 4096. Removing the split edge keeps exactly 4096.
    node = c.nodes[c.victim("tlru")]
    assert node.depth == 8191
    assert c.nodes[node.parent].depth == node.history - 5120 == 4096


@pytest.mark.parametrize("policy", POLICIES)
def test_heap_matches_one_at_a_time(policy):
    rng = Random(84)
    c = Cache(240_000_000)
    for i in range(100):
        trace = make(str(i), [0] * rng.randrange(10) + [i] * rng.randrange(1, 91))
        c.admit(trace)
        if c.used > c.capacity:
            c.reclaim(policy)
        c.finish(trace)
        ref = deepcopy(c)
        while ref.used > ref.capacity:
            ref.evict(ref.victim(policy))
        c.reclaim(policy)
        assert c.nodes == ref.nodes and c.used == ref.used
        assert c.used == sum(
            len(n.blocks) * 64 * KV_BYTES + n.state * GDN_BYTES
            for n in c.nodes.values()
        )


def test_oversize():
    with pytest.raises(ValueError):
        Cache(1).admit(make("a", [1]))
