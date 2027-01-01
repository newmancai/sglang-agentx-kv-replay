"""LRU predictions from the public fixed-workload contract, before reading any server labels."""
import argparse
from pathlib import Path

from common import HERE, PANELS, SRC, load, read_panel, require, sha, token_digest, write_json
from sglang_simulator_agentx.cache import CacheLayout
from sglang_simulator_agentx.engine import simulate

LAYOUT = CacheLayout(
    kv_bytes=1, state_bytes=1, sink_bytes=0, track=256, checkpoint_grid=64,
    hybrid_cache_checkpoints_level=2, page_size=64, chunked_prefill_size=4096,
    max_mamba_cache_size=24, tracking_slots=2,
)
CAPACITY = 262144


class RecordedBudget:
    """The public source workload declares exact generation counts, including early ones."""

    def __init__(self, profile, turns, seed):
        self.lengths = profile["request_budgets"]

    def __call__(self, turn):
        return self.lengths[turn.key]


def estimate(ts, budgets):
    profile = dict(load(HERE / "profile.json"),
                   request_budgets=budgets, max_new_tokens=max(budgets.values()))
    require(not profile.get("project_decode") and profile["context_length"] == 196608,
            "Unexpected device profile")
    results, _ = simulate(
        ts, profile, CAPACITY, ("lru",), slots=2, schedule_policy="fcfs",
        layout=LAYOUT, stop_sampler=RecordedBudget, watch=set(ts),
    )
    rows = results["lru"]
    require(len(rows) == len(ts) and {r["key"] for r in rows} == ts.keys(), "Incomplete forecast")
    for row in rows:
        k = row["key"]
        require(row["out"] == budgets[k] and row["inp"] == ts[k].size, k)
        row["digest"] = token_digest(ts[k].tokens())
    return rows


def build(inputs, dest):
    dest.mkdir(exist_ok=True, parents=True)
    predict = {}
    for name in PANELS:
        ts, budgets = read_panel(inputs, name)
        rows = estimate(ts, budgets)
        predict[name] = rows
        n = sum(r["inp"] for r in rows)
        hits = sum(r["cached"] for r in rows)
        print(name, len(rows), n, sum(budgets.values()), hits,
              round(100 * hits / n, 6), round(max(r["end"] for r in rows) / 1e9, 3))
    write_json(dest / "predictions.json", predict)
    code = [HERE / x for x in ("common.py", "prepare.py", "predict.py", "profile.json")]
    code += [SRC / "sglang_simulator_agentx" / (m + ".py")
             for m in ("cache", "cost", "clock", "engine", "trace", "srt", "schedule_policy", "replay")]
    seal = {
        "workload": "Weka recorded budget / cold LRU / independent gate clocks",
        "inputs": {x: sha(inputs / x) for x in ("prompts.json", "budgets.json")},
        "source": {str(f.relative_to(HERE.parents[1]).as_posix()): sha(f) for f in code},
        "predictions_sha256": sha(dest / "predictions.json"),
    }
    write_json(dest / "seal.json", seal)
    print("Prediction SHA-256", seal["predictions_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    build(args.inputs, args.dest)
