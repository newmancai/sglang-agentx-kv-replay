from compare_cost import decisions

from bridge.pressure import profile, prompts
from sglang_simulator_agentx.engine import simulate


def test_peer_decodes_before_release():
    ts = prompts(mixed=True)
    cfg = profile(mixed=True)
    rows, _ = simulate(ts, cfg)
    assert decisions(rows) == decisions(
        simulate(ts, cfg, share=False, stepwise=True)[0]
    )
    # SRT launches another decode of 20 before releasing 00. Its extra
    # millisecond changes which waiter is visible after 40 completes.
    for policy, (hit, end) in {
        "lru": (315392, 1662750000),
        "slru": (303104, 1677750000),
        "tlru": (274432, 1712750000),
        "priority": (303104, 1677750000),
    }.items():
        items = rows[policy]
        assert [r["key"] for r in items[:4]] == ["00", "20", "40", "01"]
        assert items[2]["end"] == 327000000
        assert sum(r["cached"] for r in items) == hit
        assert max(r["end"] for r in items) == end
        for r in items:
            assert r["sent"] <= r["ready"] <= r["admit"] <= r["end"]
