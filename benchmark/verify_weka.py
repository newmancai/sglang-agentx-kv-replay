"""Check the full Weka v7 projection against archived AgentX counts and panels."""

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from sglang_simulator_agentx.metrics import verify_inputs
from sglang_simulator_agentx.trace import DATA, load, read_trace

EVALUATION = Path(__file__).resolve().parents[1] / "evaluation"
SOURCE = "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"


def verify(path, check_inputs=False):
    doc = load(path)
    if doc["metadata"]["source_sha256"] != SOURCE:
        raise ValueError("Expected the pinned cc-traces-weka-062126-256k source")
    trees = defaultdict(list)
    for chain in doc["conversations"]:
        trees[chain[0]["root"]].append(chain)

    # Archived priorities are scenario parameters, not properties of Weka.
    panels = [*DATA.rglob("*.json.gz"), *(EVALUATION / "inputs").glob("*.json.gz")]
    archived = {}
    reference_keys = {}
    for panel in panels:
        for key, turn in read_trace(load(panel)).items():
            archived[key] = replace(turn, priority=0)
            if panel.parent == EVALUATION / "inputs":
                reference_keys[key] = panel.name, turn.priority

    counts = Counter()
    projected = defaultdict(dict)
    checked = 0
    with (EVALUATION / "tables" / "weka-v7.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            root = row.pop("root")
            chains = trees.pop(root)
            turns = read_trace({"conversations": chains})
            actual = Counter(e[3] for t in turns.values() for e in t.edges)
            actual.update(turns=len(turns), chains=len(chains))
            if actual != Counter({k: int(v) for k, v in row.items()}):
                raise ValueError(f"AgentX count mismatch in {root}")
            counts.update(actual)
            for key, turn in turns.items():
                if key in archived:
                    if turn != archived.pop(key):
                        raise ValueError(f"Changed request {key}")
                    checked += 1
                    if check_inputs and key in reference_keys:
                        name, priority = reference_keys[key]
                        projected[name][key] = replace(turn, priority=priority)
    if trees or archived:
        raise ValueError("Unexpected trees or missing archived requests")
    print(f"{len(panels)} panels, {checked} exact requests")
    print(dict(counts))
    if check_inputs:
        refs = [load(p) for p in (EVALUATION / "references").glob("W*.json.gz")]
        print("Verified server input digests", verify_inputs(projected.values(), refs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="Also expand anonymous IDs and compare with W3–W5 client digests",
    )
    args = parser.parse_args()
    verify(args.trace, args.check_inputs)
