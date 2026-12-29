import pytest
from compare_cost import decisions

from bridge.pressure import profile, prompts
from sglang_simulator_agentx.cli import document
from sglang_simulator_agentx.cost import interpolate
from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.trace import DATA, load, read_trace


def test_delayed_commit_and_scan_clock():
    ts = prompts()
    cfg = profile()
    rows, _ = simulate(ts, cfg)
    assert decisions(rows) == decisions(
        simulate(ts, cfg, share=False, stepwise=True)[0]
    )
    # Measured in SGLang Simulator with five tokens and zero client overhead.
    for policy, expected in {
        "lru": (208896, 1664000000),
        "slru": (262144, 1543500000),
        "tlru": (208896, 1664000000),
        "priority": (307200, 1482000000),
    }.items():
        items = rows[policy]
        assert (
            sum(r["cached"] for r in items),
            max(r["end"] for r in items),
        ) == expected


def test_overlap_preserves_stops_and_forward_jumps():
    turns = read_trace(document("W2MP"))
    base = load(DATA / "profile.json")
    cfg = dict(base, overlap=True)
    normal = simulate(turns, base)[0]
    fast = simulate(turns, cfg)[0]
    slow = simulate(turns, cfg, share=False, stepwise=True)[0]
    assert decisions(fast) == decisions(slow)
    for p in normal:
        assert {r["key"]: r["out"] for r in fast[p]} == {
            r["key"]: r["out"] for r in normal[p]
        }


@pytest.mark.parametrize("opts", [{"overlap": "yes"}, {"initial_phase": -1}])
def test_invalid_clock_config(opts):
    with pytest.raises(ValueError, match="phase"):
        simulate(prompts(), dict(profile(), **opts))


def test_constant_profile():
    assert interpolate([[0, 5]], 8192) == 5
