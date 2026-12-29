"""Rebuild native cache events from anonymous request boundaries on one CPU."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from sglang_simulator_agentx.boundary_replay import Ledger, simulate_order
from sglang_simulator_agentx.trace import load, read_trace

EVIDENCE = Path(__file__).resolve().parents[1] / "evaluation"


def observe(turns, stream, policy, phase, capacity):
    """Quadratic falsification test only. Production needs just one pass."""
    visible = {}
    log = Ledger.log
    prefix = []
    for row in stream:
        step, kind, k = row
        prefix.append(row)
        if kind == "queue":
            visible[k] = turns[k]
        if kind != "admit":
            continue
        with patch.object(Ledger, "log", until_admission(log, step, k)):
            try:
                simulate_order(visible, prefix, policy, phase=phase, capacity=capacity)
            except Admitted as target:
                result = target.args
            else:
                raise ValueError("Missing requested admission")
        yield result


class Admitted(Exception):
    pass


def until_admission(log, step, k):
    def check(self, s, op, name, *args):
        if (s, op, name) == (step, "admit", k):
            raise Admitted(s, name, *args)
        log(self, s, op, name, *args)

    return check


def reconstruct(turns, spec):
    c = simulate_order(
        turns,
        spec["actions"],
        spec["policy"],
        phase=spec["phase"],
        capacity=spec["capacity"],
    )
    output = defaultdict(list)
    for step, kind, *values in c.records:
        if kind in ("launch", "refresh"):
            values[-1] = list(values[-1])
        output[kind].append([step, *values])
    output["free"] = [[s, t, count, i] for s, t, i, _, count in c.frees]
    if output["state"]:
        # UnifiedTreeNode IDs are process-local. Only the origin may differ.
        base = output["state"][0][-1]
        for name in ("state", "free"):
            for row in output[name]:
                row[-1] -= base
    return output


def compare(observed, expected):
    scores = {}
    for kind, rows in expected.items():
        got = observed.get(kind, [])
        scores[kind] = len(rows)
        scores["wrong_" + kind] = sum(a != b for a, b in zip(got, rows)) + abs(
            len(got) - len(rows)
        )
    return scores


def verify(root, wave, *, prefixes=False):
    files = sorted((root / "boundaries" / wave).glob("*.json.gz"))
    if len(files) != (48 if wave == "W5" else 16):
        raise ValueError(f"Missing captures for {wave}")
    totals = Counter()
    previous = Counter()
    failures = 0
    for f in files:
        spec = load(f)
        turns = read_trace(load(root / "inputs" / (spec["panel"] + ".json.gz")))
        actual = reconstruct(turns, spec)
        if prefixes:
            arrivals = observe(
                turns, spec["actions"], spec["policy"], spec["phase"], spec["capacity"]
            )
            if list(map(list, arrivals)) != actual["admit"]:
                raise ValueError(f"Future actions changed an admission in {f.name}")
        # Reference counters never enter the simulator.
        truth = load(root / "events" / wave / f.name)
        scores = compare(actual, truth["targets"])
        previous.update(truth["comparison"])
        if any(v for k, v in scores.items() if k.startswith("wrong_")):
            raise ValueError(
                f"Unexpected reconstruction difference in {f.name}: {scores}"
            )
        totals.update(scores)
        failures += any(v for k, v in scores.items() if k.startswith("wrong_"))
    print(wave, len(files), "captures,", failures, "with differences", dict(totals))
    print(
        "Previous mismatches",
        {k: v for k, v in previous.items() if k.startswith("wrong_") and v},
    )
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=EVIDENCE)
    parser.add_argument(
        "--wave", nargs="+", choices=("W3", "W4", "W5"), default=("W3", "W4", "W5")
    )
    parser.add_argument("--prefixes", action="store_true")
    args = parser.parse_args()
    for wave in args.wave:
        verify(args.root, wave, prefixes=args.prefixes)
