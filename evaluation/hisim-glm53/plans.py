"""Rebuild anonymous inputs independently of the H200 receipts."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H200 = HERE.parent / "h200-glm53"
sys.path[:0] = [str(H200), str(ROOT / "src")]

from forecast import hardware_cost, prepare, request_plan
from sglang_simulator_agentx.cost import quantiles
from sglang_simulator_agentx.trace import load

CASES = (
    "forks-serial",
    "mixed-serial",
    "mixed-parallel",
    "churn-serial",
    "churn-parallel",
    "short-serial",
    "short-parallel",
    "long-serial",
    "long-parallel",
)


def build(kind):
    if kind not in ("sampled", "fixed", "weka"):
        raise ValueError(kind)
    recorded = (
        load(HERE.parent / "kimi-weka/inputs/recorded.lengths.json.gz")
        if kind == "weka"
        else None
    )
    cost = hardware_cost(H200 / "calibration.jsonl")
    base = median(x[1] for x in cost["decode"]["1"])
    slope = (sum(x[1] for x in cost["chunk"]) - 16 * base) / 65536
    cases = {}
    for case in CASES:
        turns = prepare(case)
        plan = request_plan(turns)
        caps = (
            (192, 384, 256, 512, 128, 320)
            if case.startswith("long")
            else (16, 48, 32, 96, 24, 64)
        )
        for i, row in enumerate(plan):
            key = row["key"]
            t = turns[key]
            if kind == "sampled":
                cap = max(caps)
                outputs = [1 + int(q * cap) for q in quantiles(key)] + [cap // 2]
            elif kind == "fixed":
                outputs = [caps[i % len(caps)]]
            else:
                outputs = [recorded[key]]
                if outputs[0] <= 0 or row["n"] + outputs[0] > 98304:
                    raise ValueError(
                        f"{key}: check zero or context overflow before replay"
                    )
            row.update(tree=t.tree, blocks=t.blocks, outputs=outputs)
        cases[case] = plan
    return dict(cases=cases, linear=[base, slope], blobs=load(HERE / "upstream.json"))


def encode(info):
    return json.dumps(info, separators=(",", ":")).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["sampled", "fixed", "weka"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = encode(build(args.kind))
    with args.output.open("xb") as stream:
        stream.write(payload)
