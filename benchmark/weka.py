"""Project precomputed AgentX plans and block IDs without reference labels."""

import argparse
import json
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

from sglang_simulator_agentx.trace import BLOCK, load, read_trace


def arrange(tree, rows):
    # The graph can come from a separate AgentX chain detector. Build fresh
    # suffixes against the longest earlier prefix, without reading any label.
    seen = []
    for r in rows:
        key = r["id"]
        blocks = tree[key]["hash_ids"]
        pos = bisect_left(seen, (blocks, key))
        n, parent = 0, ""
        for other, prev in seen[max(0, pos - 1) : pos + 1]:
            width = next(
                (i for i, (a, b) in enumerate(zip(blocks, other)) if a != b),
                min(len(blocks), len(other)),
            )
            if width > n:
                n, parent = width, prev
        seen.insert(pos, (blocks, key))
        if tree[key]["in"] != len(blocks) * BLOCK:
            raise ValueError(f"Non-integral Weka block count {key}")
        yield dict(
            r,
            parent=parent,
            shared_blocks=n,
            new_blocks=blocks[n:],
            prompt_tokens=len(blocks) * 64,
            messages=[
                dict(role="user", content=f"[Weka {key} +{len(blocks) - n} blocks]")
            ],
        )


def convert(doc):
    sessions = defaultdict(list)
    for plan in doc["trees"]:
        idx, blocks = plan["idx"], plan["blocks"]
        raw, turns = {}, []
        for k, r in plan["rows"].items():
            if set(r) != {"seq", "session", "edges", "floor", "delay", "inp"}:
                raise ValueError(f"Unexpected public fields in {idx}/{k}")
            key = f"{idx}/{k}"
            raw[key] = {"in": r["inp"], "hash_ids": blocks[k]}
            turns.append(
                dict(
                    id=key,
                    tree=plan["trace"],
                    root=f"{idx}/{plan['root']}",
                    session_id=f"{idx}/{r['session']}",
                    seq=r["seq"],
                    priority=plan["priority"],
                    arrival_ns=r["floor"],
                    tool_gap_ns=r["delay"],
                    edges=[[f"{idx}/{p}", *rest] for p, *rest in r["edges"]],
                )
            )
        for r in arrange(raw, turns):
            sessions[r["session_id"]].append(r)
    doc = dict(
        metadata=dict(
            format="agentx-weka-v1",
            panel=doc["panel"],
            block_size=BLOCK,
            source_sha256=doc["source_sha256"],
        ),
        conversations=[sorted(c, key=lambda x: x["seq"]) for c in sessions.values()],
    )
    read_trace(doc)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    doc = convert(load(args.plan))
    with args.output.open("x", encoding="utf8") as out:
        json.dump(doc, out, separators=(",", ":"))
