import pytest

from sglang_simulator_agentx.cache import POOL_BYTES
from sglang_simulator_agentx.cli import document
from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.metrics import score
from sglang_simulator_agentx.risk import audit, diagnose
from sglang_simulator_agentx.trace import DATA, load, read_trace


def test_read_only_diagnostics():
    turns = read_trace(document("W2MP"))
    rows = [
        dict(key=t.key, sent=i, end=i + 2, inp=t.size, cached=0)
        for i, t in enumerate(turns.values())
    ]
    plan = audit(rows)
    report = diagnose(turns, plan, POOL_BYTES, 32027)
    keys = {r["key"] for r in plan["selected"]}
    for batch in report["policies"].values():
        assert keys == {r["key"] for r in batch}
        assert all(r["snapshot"]["reserve_bytes"] > 0 for r in batch)
    with pytest.raises(ValueError):
        score([report], [], [POOL_BYTES])
    for r in plan["selected"]:
        r["cached"] = r["inp"]
        r["score"] = 9000000
    assert diagnose(turns, plan, POOL_BYTES, 32027) == report
    plan["selected"][0]["inp"] += 1
    with pytest.raises(ValueError):
        diagnose(turns, plan, POOL_BYTES, 32027)


@pytest.mark.parametrize("share", [True, False])
def test_watch_stops_after_completion(share):
    ts = read_trace(document("W1LN"))
    profile = load(DATA / "profile.json")
    all_rows, full = simulate(ts, profile, share=share, watch=frozenset(ts))
    keys = frozenset(all_rows["lru"][i]["key"] for i in (0, 90, 100))
    rows, cost = simulate(ts, profile, share=share, watch=keys, stop_after_watch=True)
    assert cost["requests"] < full["requests"]
    assert rows == {
        p: [r for r in items if r["key"] in keys] for p, items in all_rows.items()
    }
    for invalid in (frozenset(), frozenset({"missing"})):
        with pytest.raises(ValueError):
            simulate(ts, profile, watch=invalid, stop_after_watch=True)
