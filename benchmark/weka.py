"""Compatibility entry point for already extracted AgentX plans."""

import argparse
import json
from pathlib import Path

from sglang_simulator_agentx.trace import load
from sglang_simulator_agentx.weka import convert

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    doc = convert(load(args.plan))
    with args.output.open("x", encoding="utf8") as out:
        json.dump(doc, out, separators=(",", ":"))
