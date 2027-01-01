"""Fixed-work contract and post-hoc admission inference."""

import subprocess
import sys
from pathlib import Path

import pytest

from sglang_simulator_agentx.cost import output_limit
from sglang_simulator_agentx.trace import Turn, token_digest

SUITE = Path(__file__).resolve().parents[1] / "evaluation" / "kimi-weka"


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(SUITE))
    import audit
    return audit


def turn(key="a", **kw):
    fields = dict(tree="t", root="a", session="s", seq=0, floor=0,
                  gap=0, edges=(), priority=0, blocks=(1, 2))
    return Turn(key=key, **(fields | kw))


def test_workload_caps():
    profile = dict(context_length=512, max_new_tokens=256)
    assert output_limit(turn(), profile) == 256
    profile["request_budgets"] = {"a": 210, "b": 1}
    assert output_limit(turn(), profile) == 210
    assert output_limit(turn("b"), profile) == 1
    with pytest.raises(KeyError):
        output_limit(turn("c"), profile)
    for invalid in (0, -1, 300, True, 4.5):
        profile["request_budgets"]["a"] = invalid
        with pytest.raises(ValueError):
            output_limit(turn(), profile)


def sample(k, sent, end, hit=0):
    return dict(key=k, inp=128, cached=hit, out=5, sent=sent, end=end, retractions=0,
                digest=token_digest(turn(k).tokens()))


def test_separate_clocks_and_histories(audit):
    ts = {"a": turn(), "b": turn("b", seq=1, floor=3, edges=(("a", "end", 2, "same"),))}
    counts = {"a": 5, "b": 5}
    obs = [sample("a", 1, 8), sample("b", 10, 15, 64)]
    pred = [sample("a", 0, 5), sample("b", 7, 12, 64)]
    for r in pred:
        r["ready"] = r["admit"] = r["sent"]
    audit.check_events(ts, counts, pred, False)
    audit.check_events(ts, counts, obs, True)
    for change in ({"sent": 9}, {"out": 4}, {"digest": "bad"}, {"cached": 1}, {"key": "a"}):
        with pytest.raises(ValueError):
            audit.check_events(ts, counts, [obs[0], obs[1] | change], True)
    with pytest.raises(ValueError):
        audit.check_events(ts, counts, obs[:1], True)


def test_admission_uncertainty(audit):
    first, second = sample("a", 0, 10), sample("b", 1, 11)
    cpu = {"a": {"admit": 2}, "b": {"admit": 1}}
    # Two simultaneous, indistinguishable misses need not follow client order.
    count, orders = audit.ordering([first, second], [[1, 128, 0, 0, 0]]*2, cpu)
    assert count == 2 and orders["a"]["possible_first_prefill_batches"] == "1 2"
    assert not orders["b"]["reversed_predecessors"]
    count, orders = audit.ordering([first, second], [[2, 256, 0, 0, 0]], cpu)
    assert count == 1 and orders["b"]["first_rank_max"] == 2
    assert orders["b"]["strict_predecessors"] == 0
    # Two chunks of A, with B joining the second batch and receiving the only credit.
    second["cached"] = 64
    batches = [[1, 64, 0, 0, 0], [2, 128, 64, 0, 0]]
    count, orders = audit.ordering([first, second], batches, cpu)
    assert count == 1 and orders["b"]["reversed_predecessors"] == "a"
    with pytest.raises(ValueError):
        audit.ordering([first, second], [[1, 64, 0, 0, 0]], cpu)
    second["retractions"] = 1
    assert audit.ordering([first, second], batches, cpu)[0] == 0


def test_unpooled_error(audit):
    panels = [dict(input_tokens=100, requests=1, generated=1, exact_turns=0,
                   abs_token_delta=40, abs_pp=40, cpu_hits=p, sglang_hits=100-p)
              for p in (30, 70)]
    row = audit.group("example", panels)
    assert row["pooled_abs_pp"] == 0
    assert row["panel_mae_pp"] == row["uncancelled_pp"] == 40


def test_sealed_prediction(tmp_path):
    subprocess.run([sys.executable, "-I", "-B", str(SUITE / "verify.py"), "--predict-only"],
                   cwd=tmp_path, check=True)


@pytest.mark.parametrize("script", ["verify.py", "one_page.py"])
def test_published_experiment(tmp_path, script):
    subprocess.run([sys.executable, "-I", "-B", str(SUITE / script)],
                   cwd=tmp_path, check=True)
