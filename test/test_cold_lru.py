import csv
from copy import deepcopy

import cold_lru as cold
import pytest

from sglang_simulator_agentx.cli import forecast
from sglang_simulator_agentx.cost import StopSampler
from sglang_simulator_agentx.metrics import score
from sglang_simulator_agentx.trace import (
    load,
    read_trace,
    recorded_history,
    token_digest,
)


def test_admission_gates_recorded_prompts():
    config = load(cold.PROFILE)
    original = load(cold.EXAMPLES / "recorded.json")
    predictions = []
    for reply in ([1], [2] * 190):
        original["conversations"][0][0]["assistant_token_ids"] = reply
        turns = read_trace(recorded_history(original))
        sampler = StopSampler(config["profile"], turns, 32027)
        assert not sampler.turns
        sampler(turns["0/m0"])
        assert set(sampler.turns) == {"0/m0"}
        assert turns["0/m1"].tokens()[64:-2] == reply
        pred = forecast(turns, [config["capacity"]], ["lru"], profile=config["profile"])
        predictions.append(pred["cells"][0]["requests"][0])
    assert predictions[0] == predictions[1]


@pytest.mark.parametrize(
    "field", ["api_time", "duration_ms", "admit_ns", "cached_tokens", "output_ids"]
)
def test_forbidden_observations(tmp_path, field):
    doc = recorded_history(load(cold.EXAMPLES / "recorded.json"))
    doc["conversations"][0][0][field] = 1
    cold.save(tmp_path / "recorded.json", doc)
    with pytest.raises(ValueError, match="public fields"):
        cold.public_trace(tmp_path, "recorded")
    with pytest.raises(ValueError, match="Reference-only"):
        read_trace(doc)


def test_independent_checkpoint_lru():
    cfg = load(cold.PROFILE)
    layout = cfg["layout"]
    cfg["capacity"] = layout["sink_bytes"] + 2 * (
        64 * layout["kv_bytes"] + layout["state_bytes"]
    )
    cache = cold.Checkpoints(cfg)
    for i in (1, 2):
        assert cache.access([i] * 64) == (0, 0)
    assert cache.access([1] * 65) == (64, 64)
    cache.access([3] * 64)
    assert cache.evictions == 1
    assert cache.access([2] * 65) == (0, 0)


def test_two_cold_services_and_saved_audit(tmp_path, monkeypatch):
    pytest.importorskip("aiohttp.web")
    monkeypatch.setenv("PYTHONPATH", str(cold.EXAMPLES.parent / "src"))
    run = tmp_path / "cold"
    cold.prepare(run)
    cold.predict(run)
    assert not (run / "loopback").exists()
    result = cold.verify(run)
    assert result == cold.verify(run, audit=True)
    assert result["source"] == "cpu_loopback"
    for case, counts in (("weka", (5, 640, 192)), ("recorded", (2, 132, 64))):
        stats = result["cases"][case]
        assert (
            stats["verified_inputs"],
            stats["inputs"],
            stats["ref_cached"],
        ) == counts
        assert stats["request_abs_pp"] == 0
        assert stats["first_hit_difference"] is None
        with (run / "loopback" / f"{case}.csv").open(encoding="utf8", newline="") as f:
            rows = {r["key"]: r for r in csv.DictReader(f)}
        assert all(r["input_sha256"] == r["wire_sha256"] for r in rows.values())
        if case == "weka":
            assert rows["0/g0_0"]["ref_full"] == "64"
            assert rows["0/g0_0"]["ref_cached"] == "0"
            assert int(rows["0/m1"]["ref_sent_ns"]) >= int(rows["0/g0_0"]["ref_end_ns"])
        else:
            assert (
                int(rows["0/m1"]["ref_sent_ns"])
                >= int(rows["0/m0"]["ref_end_ns"]) + 2_000_000
            )
            assert rows["0/m1"]["wire_sha256"] == token_digest(
                [426] * 64 + [1021, 902, 507, 1350]
            )

    pred = load(run / "recorded.pred.json")
    ref = load(run / "loopback" / "recorded.ref.json")
    turns = cold.public_trace(run, "recorded")
    cap = result["capacity"]
    with pytest.raises(ValueError, match="server"):
        score([pred], [ref], [cap])
    for field, value in (
        ("sent", 0),
        ("wire_digest", "bad"),
        ("order", 1),
        ("out", 99),
    ):
        bad = deepcopy(ref)
        bad["cells"][0]["requests"][1][field] = value
        with pytest.raises(ValueError):
            cold.compare(turns, pred, bad, cap)
    bad = deepcopy(pred)
    bad["cells"][0]["requests"][1]["cached"] = 0
    _, stats = cold.compare(turns, bad, ref, cap)
    assert stats["first_hit_difference"] == "0/m1"
    with pytest.raises(FileExistsError):
        cold.verify(run)
    (run / "loopback" / "weka.csv").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Report changed"):
        cold.verify(run, audit=True)
    (run / "weka.pred.json").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Sealed"):
        cold.verify(run)
