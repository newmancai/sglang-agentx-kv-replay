"""Convert raw Weka JSONL and precomputed plans to the same agentic-trace format."""

import gzip
import hashlib
import json
from bisect import bisect_left
from collections import defaultdict
from contextlib import nullcontext

from .trace import BLOCK, read_trace
from .weka_chains import build_plan, common_prefix


def _conversations(plan):
    idx = plan["idx"]
    sessions = defaultdict(list)
    seen = []
    for k, row in plan["rows"].items():
        key = f"{idx}/{k}"
        if set(row) != {"seq", "session", "edges", "floor", "delay", "inp"}:
            raise ValueError(f"Unexpected public fields in {key}")
        blocks = plan["blocks"][k]
        if row["inp"] != len(blocks) * BLOCK:
            raise ValueError(f"Non-integral Weka block count {key}")

        # Either lexicographic neighbour may own the longest stored prefix.
        pos = bisect_left(seen, (blocks, key))
        n, parent = 0, ""
        for other, prev in seen[max(0, pos - 1) : pos + 1]:
            width = common_prefix(blocks, other)
            if width > n:
                n, parent = width, prev
        seen.insert(pos, (blocks, key))

        session = f"{idx}/{row['session']}"
        content = f"[Weka {key} +{len(blocks) - n} blocks]"
        sessions[session].append(
            {
                "id": key,
                "tree": plan["trace"],
                "root": f"{idx}/{plan['root']}",
                "session_id": session,
                "seq": row["seq"],
                "priority": plan["priority"],
                "arrival_ns": row["floor"],
                "tool_gap_ns": row["delay"],
                "edges": [[f"{idx}/{p}", *rest] for p, *rest in row["edges"]],
                "parent": parent,
                "shared_blocks": n,
                "new_blocks": blocks[n:],
                "prompt_tokens": row["inp"],
                "messages": [{"role": "user", "content": content}],
            }
        )
    return [sorted(c, key=lambda x: x["seq"]) for c in sessions.values()]


def _metadata(panel, digest):
    return {
        "format": "agentx-weka-v1",
        "panel": panel,
        "block_size": BLOCK,
        "source_sha256": digest,
    }


def convert(doc):
    """Project a legacy plan with the same encoder as the raw JSONL reader."""
    result = {
        "metadata": _metadata(doc["panel"], doc["source_sha256"]),
        "conversations": [c for t in doc["trees"] for c in _conversations(t)],
    }
    read_trace(result)
    return result


def _records(stream, trees, digest):
    # Stream the entire corpus once. Only seek when selecting a panel in
    # explicit benchmark order. Store byte offsets, never unselected requests.
    offsets = []
    for i, line in enumerate(stream):
        digest.update(line)
        if trees is None:
            yield i, line
        else:
            offsets.append(stream.tell() - len(line))
    if trees:
        for i in trees:
            if i >= len(offsets):
                raise ValueError(f"Weka tree {i} is outside the input")
            stream.seek(offsets[i])
            yield i, stream.readline()


def _write(stream, out, trees, priorities, panel):
    digest = hashlib.sha256()
    seen = set()
    chains = turns = 0
    out.write(b'{"conversations":[')
    for pos, (i, line) in enumerate(_records(stream, trees, digest)):
        try:
            plan = build_plan(json.loads(line), i, priorities[pos] if priorities else 0)
            if plan["trace"] in seen:
                raise ValueError("Repeated Weka trace ID")
            seen.add(plan["trace"])
            conversations = _conversations(plan)
            read_trace({"conversations": conversations})
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Weka tree {i}: {exc}") from exc
        for chain in conversations:
            if chains:
                out.write(b",")
            out.write(json.dumps(chain, separators=(",", ":")).encode())
            chains += 1
            turns += len(chain)
        del plan, conversations
    if not seen:
        raise ValueError("Empty Weka input")
    meta = _metadata(panel, digest.hexdigest())
    out.write(
        b'],"metadata":' + json.dumps(meta, separators=(",", ":")).encode() + b"}"
    )
    return len(seen), chains, turns


def convert_file(source, output, *, trees=None, priorities=None, panel="weka"):
    """Read raw JSONL one tree at a time. A failed conversion leaves no partial trace."""
    if trees is not None and (
        not trees or min(trees) < 0 or len(set(trees)) != len(trees)
    ):
        raise ValueError("Expected distinct, nonnegative tree indices")
    if priorities is not None and (not trees or len(priorities) != len(trees)):
        raise ValueError("Supply one priority per selected tree")
    reader = gzip.open if source.suffix == ".gz" else open
    with reader(source, "rb") as stream:
        file = output.open("xb")
        try:
            with file:
                writer = (
                    gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0)
                    if output.suffix == ".gz"
                    else nullcontext(file)
                )
                with writer as out:
                    return _write(stream, out, trees, priorities, panel)
        except BaseException:
            output.unlink(missing_ok=True)
            raise
