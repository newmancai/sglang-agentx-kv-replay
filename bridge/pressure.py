"""Synthetic L3 pressure fixture with closed-loop client timing from our CPU model."""

import argparse
import json
from pathlib import Path

from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.trace import DATA, Turn, load

# Initial delay (ms), initial chunks, priority and (tool wait, new chunks).
CHAINS = (
    (0, 24, 2, ((40.5, 2), (180.5, 1), (100.5, 2))),
    (35.5, 21, 1, ((130.5, 2), (55.5, 1), (180.5, 1))),
    (120.5, 19, 0, ((34.5, 1), (150.5, 2), (55.5, 2))),
    (255.5, 18, 3, ((125.5, 1), (55.5, 2), (136.5, 2))),
)


# Second workload, fixed separately after the equal-length test.
MIXED = (
    (0, 19, 1, ((85.25, 2), (23.5, 1), (130.75, 3))),
    (7.5, 16, 0, ((55.75, 2), (45.25, 2))),
    (48.25, 28, 2, ((14.5, 1), (75.25, 2))),
    (97.5, 12, 0, ((98.25, 1), (200.25, 3), (45.5, 1))),
    (211.75, 18, 1, ((58.5, 3), (198.25, 2))),
)


def prompts(mixed=False):
    turns = {}
    for i, (delay, chunks, priority, pairs) in enumerate(MIXED if mixed else CHAINS):
        for j, (wait, add) in enumerate(((0, 0), *pairs)):
            chunks += add
            key = f"{i}{j}"
            gap = round(wait * 1e6)
            deps = ((f"{i}{j - 1}", "end", gap, "same"),) if j else ()
            turns[key] = Turn(
                key,
                str(i),
                f"{i}0",
                str(i),
                j,
                round(delay * 1e6),
                gap,
                deps,
                priority,
                (1024 + i,) * (64 * chunks),
            )
    return turns


def profile(mixed=False):
    cfg = load(DATA / "profile.json")
    cfg.update(
        initial_phase=0,
        overlap=True,
        cadence=None,
        short_roots=[5] * 12,
        lengths={"all": [5] * 12},
        max_new_tokens=5,
        chunk=[[0, 5], [262144, 5]],
        decode={k: [[0, 1], [262144, 1]] for k in ("1", "2")},
        extend_scale=1.0,
        decode_scale=1.0,
        alpha=0,
    )
    cfg["ingress"].update(
        submit_ns=0, wire_ns_per_token=0, cold_ms=0, short_prefill_ms=5
    )
    if mixed:
        cfg.update(
            max_new_tokens=32,
            lengths={"all": [1, 1, 2, 2, 3, 5, 7, 9, 11, 13, 16, 20, 25, 32]},
        )
    return cfg


def arrivals(ts, rows, mixed=False):
    items = []
    for r in sorted(rows, key=lambda r: (r["sent"], r["key"])):
        t = ts[r["key"]]
        items.append([t.key, t.size, r["sent"], t.priority, t.blocks[0]])
        if mixed:
            items[-1].append(r["out"])
    return items


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--mixed", action="store_true")
    args = p.parse_args()
    ts = prompts(args.mixed)
    predictions, _ = simulate(ts, profile(args.mixed), share=False)
    with args.out.open("x") as f:
        json.dump(
            {p: arrivals(ts, rows, args.mixed) for p, rows in predictions.items()}, f
        )
