from random import Random

from sglang_simulator_agentx.cache import POLICIES, Cache
from sglang_simulator_agentx.trace import Turn


def test_residency_indices_match_walk():
    rng = Random(312)
    c = Cache(270_000_000)
    for x in range(130):
        blocks = (0,) * rng.randrange(2, 95) + (x + 1,) * rng.randrange(1, 51)
        k = str(x)
        t = Turn(k, "r", k, k, 0, 0, 0, (), x % 3, blocks)
        assert c.admit(t) is not None
        c.finish(t, generated=rng.randrange(900))
        c.reclaim(POLICIES[x % 4])
        assert set(c.states) == {i for i, n in c.nodes.items() if n.state}
        assert c.leaves == {i for i, n in c.nodes.items() if i and not n.children}
        assert c.used <= c.capacity


def test_hx_wheel_inputs():
    from sglang_simulator_agentx.cli import document
    from sglang_simulator_agentx.trace import read_trace

    requests = [t for i in range(1, 5) for t in read_trace(document(f"HX{i}")).values()]
    assert len(requests) == 508
    assert len({r.tree for r in requests}) == 12
    assert sum(t.size for t in requests) == 60074880
