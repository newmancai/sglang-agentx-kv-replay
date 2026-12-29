import pytest
from compare_cost import decisions

from sglang_simulator_agentx.cache import POOL_BYTES
from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.trace import DATA, Turn, load


def case(n=16000):
    pf = load(DATA / "profile.json")
    pf.update(lengths={"all": [n] * 12}, cadence=None)
    ts = {
        k: Turn(k, k, k, k, 0, 0, 0, (), 0, tuple(range(m)))
        for k, m in (("a", 2304), ("b", 2305))
    }
    return ts, pf


def test_release_and_resume():
    ts, pf = case()
    results, counters = simulate(ts, pf)
    for rows in results.values():
        assert len(rows) == 2
        a, b = rows
        assert "retractions" not in a
        assert b["retractions"] == 1 and b["replay_tokens"] == 9820
        assert b["resume_full"] == b["resume_cached"] == 147520
        assert b["cached"] == 0 and b["admit"] < a["end"] <= b["resume_at"] < b["end"]
        assert a["out"] == b["out"] == 16000
    ref, _ = simulate(ts, pf, policies=("lru",), stepwise=True)
    assert decisions(ref) == decisions(dict(lru=results["lru"]))
    assert counters["requests"] > len(ts)


@pytest.mark.parametrize("amount", [8, 4096, 9600])
def test_no_false_alarm(amount):
    ts, pf = case(amount)
    rows, _ = simulate(ts, pf, policies=("lru",))
    assert all("retractions" not in r for r in rows["lru"])


def test_capacity_before_single_prompt():
    ts, pf = case()
    with pytest.raises(ValueError, match="single prompt"):
        simulate(ts, pf, capacity=POOL_BYTES // 4)
