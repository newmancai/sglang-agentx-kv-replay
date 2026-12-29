"""Time independent one-step, independent event, and shared event executions."""

import argparse
import csv
import time
from pathlib import Path

from sglang_simulator_agentx.cache import POOL_BYTES
from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.trace import DATA, load, read_trace


def decisions(res):
    return {
        (p, r["key"]): tuple(
            r[k]
            for k in ("inp", "sent", "ready", "admit", "full", "cached", "out", "end")
        )
        for p, rs in res.items()
        for r in rs
    }


def measure(rotation=0):
    prof = load(DATA / "profile.json")
    for i, file in enumerate(sorted(DATA.glob("*.json.gz"))):
        turns = read_trace(load(file))
        for j, capacity in enumerate((POOL_BYTES, POOL_BYTES * 3 // 2, POOL_BYTES * 2)):
            reference = None
            modes = ["steps", "events", "shared"]
            offset = (i + j + rotation) % 3
            for mode in modes[offset:] + modes[:offset]:
                start = time.perf_counter()
                hit, cost = simulate(
                    turns,
                    prof,
                    capacity,
                    stepwise=mode == "steps",
                    share=mode == "shared",
                )
                elapsed = time.perf_counter() - start
                current = decisions(hit)
                if reference is None:
                    reference = current
                if current != reference:
                    raise AssertionError((file.name, capacity, mode))
                yield dict(
                    panel=file.name.split(".")[0],
                    capacity=capacity,
                    mode=mode,
                    n=len(current),
                    seconds=elapsed,
                    **cost,
                )
        print(file.name, "matched", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--rotation", type=int, default=0)
    args = parser.parse_args()
    path = args.output
    rows = list(measure(args.rotation))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
