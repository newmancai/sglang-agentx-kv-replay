"""Check the synthetic HiSim run on CPU, with or without a fresh SRT checkout."""

import argparse
import json
from pathlib import Path

from check_runner import inputs
from hisim import replay_table
from prepare import layouts
from verify_boundaries import reconstruct

from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.trace import DATA, Turn, load


def read(path):
    if path.is_file():
        return load(path)
    doc = {"metrics": load(path / "metrics.json")}
    for name in ("request", "iteration"):
        with (path / (name + ".jsonl")).open(encoding="utf-8") as f:
            doc[name] = list(map(json.loads, f))
    return doc


def verify(path):
    turns = {}
    for rid, ids, start in inputs():
        k = rid[3:]
        turns[k] = Turn(
            k, "smoke", k, k, 0, round(start * 1e9), 0, (), 0, tuple(ids[::64])
        )
    cfg = load(DATA / "profile.json")
    # Fixed synthetic lengths, no client or network overhead on either side.
    cfg.update(
        cadence=None, short_roots=[5] * 12, lengths={"all": [5] * 12}, max_new_tokens=5
    )
    cfg["ingress"].update(submit_ns=0, wire_ns_per_token=0, cold_ms=0)
    table = replay_table(cfg, layouts())
    predicted = simulate(turns, cfg, policies=("lru",), seed=32027)[0]["lru"]
    doc = read(path)
    stats = doc["metrics"]
    assert stats["replay_miss_steps"] == 0
    assert len(doc["iteration"]) == stats["replay_exact_match_steps"] == 21
    for step in doc["iteration"]:
        key = json.dumps(sorted(step["requests"]))
        assert abs(step["forward_latency"] - table[key]) < 1e-12

    native = {r["rid"][3:]: r for r in doc["request"]}
    assert stats["completed"] == len(native) == len(predicted) == 6
    errors = []
    for pred in predicted:
        r = native[pred["key"]]
        assert r["input_length"] == pred["inp"]
        assert r["output_length"] == pred["out"]
        assert r["final_device_hit_len"] == pred["cached"]
        delay = round(1e9 * (r["queue_start"] - r["created_time"]))
        diff = round(1e9 * r["last_event_time"]) - pred["end"]
        assert delay == diff and 0 <= diff <= 1000
        errors.append(diff)
    hits = sum(p["cached"] for p in predicted)
    tokens = sum(p["inp"] for p in predicted)
    assert stats["prefix_cache_reused_ratio"] == hits / tokens
    print(
        len(table),
        "shapes, 21 exact steps,",
        hits,
        "/",
        tokens,
        "hits, max offset (ns)",
        max(errors),
    )
    if "targets" in doc:
        actual = reconstruct(turns, doc)
        for name, rows in doc["targets"].items():
            assert actual[name] == rows, name
        print("Boundary replay:", {k: len(v) for k, v in doc["targets"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "path", nargs="?", type=Path, default=Path(__file__).with_name("native.json")
    )
    verify(p.parse_args().path)
