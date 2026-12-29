"""Compare simulated forward shapes and evictions with the CPU SRT reference."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from pressure import profile, prompts

from sglang_simulator_agentx.cache import POLICIES, Cache
from sglang_simulator_agentx.engine import Engine, simulate
from sglang_simulator_agentx.trace import load


def predict(mixed, policy):
    ts = prompts(mixed)
    frees, shapes = [], []
    launch, decode, evict = Engine._launch_extend, Engine._decode, Cache.evict

    def extend(e, turns):
        shapes.append([[b - a, a] for _, a, b in e.batch])
        return launch(e, turns)

    def step(e, keys, dt, count, work):
        for i in range(count):
            shapes.append([[1, ts[k].size + e.active[k] - 1 + i] for k in keys])
        return decode(e, keys, dt, count, work)

    def release(c, idx):
        if idx is not None:
            node = c.nodes[idx]
            if not node.children:
                frees.append(["FULL", c._span(idx), idx])
            if node.state:
                frees.append(["MAMBA", 1, idx])
        return evict(c, idx)

    with (
        patch.object(Engine, "_launch_extend", extend),
        patch.object(Engine, "_decode", step),
        patch.object(Cache, "evict", release),
    ):
        result, _ = simulate(ts, profile(mixed), policies=(policy,))
    return result[policy], shapes, frees


def compact(metrics, requests, iterations, events=None):
    assert metrics["replay_miss_steps"] == 0
    assert metrics["replay_exact_match_steps"] == len(iterations)
    rows = {
        r["rid"][3:]: [
            r["input_length"],
            r["output_length"],
            r["final_device_hit_len"],
            round(r["created_time"] * 1e9),
            round(r["last_event_time"] * 1e9),
        ]
        for r in requests
    }
    shapes = [r["requests"] for r in iterations]
    for batch, r in zip(shapes, iterations, strict=True):
        assert r["forward_latency"] == (0.001 if batch[0][0] == 1 else 0.005)
    ref = dict(rows=rows, shapes=shapes)
    if events:
        shift = next(r[5] - 1 for r in events if r[2] == "state")
        ref["frees"] = [[r[3], r[5], r[4] - shift] for r in events if r[2] == "free"]
    return ref


def read(root):
    def records(name):
        with (root / (name + ".jsonl")).open(encoding="utf-8") as f:
            return list(map(json.loads, f))

    return compact(
        load(root / "metrics.json"),
        records("request"),
        records("iteration"),
        records("events") if (root / "events.jsonl").exists() else None,
    )


def verify(name, policy, fresh=None):
    rows, shapes, frees = predict(name == "mixed", policy)
    if fresh:
        ref = read(fresh / policy)
    else:
        ref = load(Path(__file__).with_name("pressure.json.gz"))[name][policy]
    assert {r["key"] for r in rows} == ref["rows"].keys()
    for r in rows:
        expected = ref["rows"][r["key"]]
        assert [r[k] for k in ("inp", "out", "cached", "sent")] == expected[:4]
        assert abs(r["end"] - expected[4]) <= 1000
    assert shapes == ref["shapes"]
    if "frees" in ref:
        assert frees == ref["frees"]
    print(name, policy, len(rows), len(shapes), len(ref.get("frees", [])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--case", choices=("equal", "mixed"))
    opts = parser.parse_args()
    if opts.root and not opts.case:
        parser.error("choose --case when reading a new run")
    for case in [opts.case] if opts.case else ("equal", "mixed"):
        for p in POLICIES:
            verify(case, p, opts.root)
