import pytest

from sglang_simulator_agentx.cache import GDN_BYTES, KV_BYTES, POOL_BYTES, Cache
from sglang_simulator_agentx.cli import document
from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.risk import diagnose, recovery_scores, screen, shortlist
from sglang_simulator_agentx.trace import DATA, Turn, load, read_trace


def turn(name, blocks):
    return Turn(name, "tree", name, name, 0, 0, 0, (), 0, tuple(range(blocks)))


def test_checkpoint_before_release_and_after_decode():
    c = Cache(POOL_BYTES)
    t = turn("k", 129)
    c.admit(t)
    assert c.reserve_chunk(4096)
    c.publish(t, 4096)
    f, j = c.match(turn("other", 130))
    assert f == c.nodes[j].depth == 4096
    c.finish(t, 521)
    f, j = c.match(turn("later", 130))
    assert f == c.nodes[j].depth == t.size
    assert max(x.depth for x in c.nodes.values()) == (t.size + 520) // 256 * 256
    assert c.used == sum(
        len(x.blocks) * 64 * KV_BYTES + x.state * GDN_BYTES for x in c.nodes.values()
    )


def test_pressure_between_charges_and_pinned_parent():
    c = Cache(POOL_BYTES)
    a = turn("a", 128)
    c.admit(a)
    c.finish(a)
    b = turn("b", 65)
    c.admit(b)
    c.capacity = c.used + 64 * KV_BYTES
    assert not c.reserve_chunk(64)
    assert c.used == c.capacity + GDN_BYTES and c.need_state
    c.reclaim("lru")
    assert c.reserve_chunk(64)
    assert c.pending == 0 and c.active["b"][0] in c.nodes
    c.publish(b, b.size)
    c.finish(b)
    assert c.used == b.size * KV_BYTES + 2 * GDN_BYTES


def test_screen_matches_joint_run():
    turns = read_trace(document("W2MP"))
    profile = load(DATA / "profile.json")
    runs = [simulate(turns, profile, seed=s)[0]["lru"] for s in range(32027, 32035)]
    plan = screen(turns, POOL_BYTES)
    assert plan["selected"] == shortlist(recovery_scores(runs), 0.2)
    assert diagnose(turns, plan, POOL_BYTES, 32027)["watched"] == plan["budget"]
    with pytest.raises(ValueError):
        diagnose(turns, plan, POOL_BYTES + 1, 32027)


def test_zero_recovery_does_not_mask_exposure():
    rows = [
        dict(key=str(i), inp=1024, sent=0, end=2, full=960, cached=h)
        for i, h in enumerate([0, 960])
    ]
    items = recovery_scores([rows])
    assert items[0]["score"] == 960 * 1024 and items[1]["score"] == 0
