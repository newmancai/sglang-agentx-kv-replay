"""Report panel sensitivity after the W5 predictions have been sealed."""

import argparse
import csv
import hashlib
from pathlib import Path

from evaluate import POOLS, ROOT

from sglang_simulator_agentx.metrics import score
from sglang_simulator_agentx.trace import load


def panel_scores(directory):
    seals = load(ROOT / "predictions.json")
    paths = sorted(directory.glob("W5S?.json"))
    expected = {name for name in seals if name.startswith("W5")}
    if len(paths) != 4 or {p.name for p in paths} != expected:
        raise ValueError("Expected all four registered W5 predictions")
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != seals[path.name]:
            raise ValueError(f"Changed prediction {path.name}")

    rows = []
    for path in paths:
        ref = load(ROOT / "references" / (path.name + ".gz"))
        result = score([load(path)], [ref], POOLS)
        rows.extend(dict(panel=path.stem, **r) for r in result["cells"])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = panel_scores(args.directory)
    with args.output.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
