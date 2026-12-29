"""Project one public AgentX tree or one recorded conversation for OFFLINE."""

import argparse
import json
from pathlib import Path

from sglang_simulator_agentx.trace import load, read_trace, recorded_history


def project(doc, index, recorded=False):
    turns = read_trace(recorded_history(doc) if recorded else doc)
    prefix = f"{index}/"
    root = turns[prefix + "m0"]
    rows, content = {}, {}
    previous = ()
    for key, turn in turns.items():
        if not key.startswith(prefix):
            continue
        name = key.removeprefix(prefix)
        if turn.root != root.key or (turn.input_ids is not None) != recorded:
            raise ValueError(key)
        rows[name] = {
            "seq": turn.seq,
            "floor": turn.floor - root.floor,
            "delay": turn.gap,
            "session": "root" if recorded else turn.session.removeprefix(prefix),
            "inp": turn.size,
            "edges": [
                [parent.removeprefix(prefix), event, lag, kind]
                for parent, event, lag, kind in turn.edges
            ],
        }
        if recorded:
            if turn.input_ids[: len(previous)] != previous:
                raise ValueError("Recorded turns must extend the same history")
            content[name] = list(turn.input_ids[len(previous) :])
            previous = turn.input_ids
        else:
            content[name] = list(turn.blocks)
    plan = {"idx": index, "trace": root.tree, "root": "m0", "rows": rows}
    return {"plan": plan, "parts" if recorded else "blocks": content}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tree", type=int, required=True)
    p.add_argument("--recorded", action="store_true")
    args = p.parse_args()
    result = project(load(args.path), args.tree, args.recorded)
    args.out.mkdir()
    for field, value in result.items():
        (args.out / f"{field}{args.tree}.json").write_text(json.dumps(value))
