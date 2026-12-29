from copy import deepcopy

import pytest
from compare_cost import decisions

from sglang_simulator_agentx.cache import POOL_BYTES
from sglang_simulator_agentx.cli import document, forecast
from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.metrics import score
from sglang_simulator_agentx.trace import DATA, load, read_trace


@pytest.mark.parametrize("tag", ["W1MP", "W2MP"])
def test_same_result(tag):
    ts = read_trace(document(tag))
    pf = load(DATA / "profile.json")
    ref, old = simulate(ts, pf, share=False, stepwise=True)
    fast, new = simulate(ts, pf)
    assert decisions(ref) == decisions(fast)
    assert new["requests"] < old["requests"]
    assert new["calls"] < old["calls"]
    for rows in fast.values():
        assert len(rows) == len(ts)
        seen = {r["key"]: r for r in rows}
        for row in rows:
            t = ts[row["key"]]
            assert row["sent"] <= row["ready"] <= row["admit"] <= row["end"]
            assert 0 <= row["cached"] <= row["full"] < t.size
            for p, event, lag, _ in t.edges:
                assert row["sent"] >= seen[p][event] + lag


def test_late_state_recovery():
    ts = read_trace(document("W2LN"))
    pf = load(DATA / "profile.json")
    fast, _ = simulate(ts, pf, seed=32029)
    plain, _ = simulate(ts, pf, seed=32029, share=False)
    assert decisions(fast) == decisions(plain)
    assert all(len(x) == 124 for x in fast.values())


def test_score_and_incomplete_matrix():
    ts = read_trace(document("W2MN"))
    doc = forecast(ts, [POOL_BYTES])
    with pytest.raises(ValueError):
        score([doc], [doc], [POOL_BYTES])
    server = dict(doc, source="server")
    assert score([doc], [server], [POOL_BYTES])["mae_pp"] == 0
    bad = deepcopy(server)
    bad["cells"].pop()
    with pytest.raises(ValueError):
        score([doc], [bad], [POOL_BYTES])
    with pytest.raises(ValueError):
        score([doc], [server], [POOL_BYTES, POOL_BYTES * 2])
    bad = deepcopy(server)
    bad["cells"][0]["requests"][0]["inp"] += 1
    with pytest.raises(ValueError):
        score([doc], [bad], [POOL_BYTES])


def test_corpus_size():
    waves = [read_trace(document(path)) for path in DATA.glob("*.json.gz")]
    turns = [t for w in waves for t in w.values()]
    assert len(turns) == 1174
    assert len({t.tree for t in turns}) == 24
    assert len({t.session for t in turns}) == 89
    assert sum(t.size for t in turns) == 113143744
