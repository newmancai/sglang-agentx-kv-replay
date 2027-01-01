"""Read an agentic-trace projection with exact, anonymized Weka input blocks."""

import gzip
import hashlib
import json
import sys
from array import array
from dataclasses import dataclass, field
from functools import lru_cache
from graphlib import TopologicalSorter
from pathlib import Path

DATA = Path(__file__).parent / "data"
BLOCK = 64
MASK = (1 << 64) - 1


def load(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=8192)
def block_tokens(tree, block):
    # Same deterministic anonymous token namespace as the reference server.
    seed = int.from_bytes(
        hashlib.blake2b(tree.encode(), digest_size=8).digest(), "little"
    )
    x = (seed + block * 0x9E3779B97F4A7C15) & MASK
    values = []
    for _ in range(BLOCK):
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & MASK
        x = (x ^ (x >> 27)) * 0x94D049BB133111EB & MASK
        x ^= x >> 31
        values.append(1000 + x % 30000)
    return tuple(values)


@dataclass(frozen=True, slots=True)
class Turn:
    key: str
    tree: str
    root: str
    session: str
    seq: int
    floor: int
    gap: int
    edges: tuple
    priority: int
    blocks: tuple
    input_ids: tuple | None = None
    size: int = field(init=False)

    def __post_init__(self):
        size = (
            len(self.input_ids)
            if self.input_ids is not None
            else len(self.blocks) * BLOCK
        )
        object.__setattr__(self, "size", size)

    def tokens(self):
        if self.input_ids is not None:
            return list(self.input_ids)
        return [v for block in self.blocks for v in block_tokens(self.tree, block)]

    @property
    def fingerprint(self):
        # No expansion of an anonymous long prompt on the CPU scoring path.
        data = (
            self.tree,
            self.input_ids if self.input_ids is not None else self.blocks,
        )
        return hashlib.sha256(
            json.dumps(data, separators=(",", ":")).encode()
        ).hexdigest()


def token_digest(ids):
    """SHA-256 of the exact input IDs on the reference client's wire path."""
    words = array("I", ids)
    if words.itemsize != 4:
        raise ValueError("Expected uint32 token IDs")
    if sys.byteorder != "little":
        words.byteswap()
    return hashlib.sha256(words).hexdigest()


def recorded_history(doc):
    """Compile supplied deltas once. Strip the current reply before simulation."""
    conversations = []
    for j, conv in enumerate(doc["conversations"]):
        history = []
        rows = []
        for i, t in enumerate(conv):
            sid = str(t.get("session_id", j))
            key = f"{j}/m{i}"
            delta = t["delta_token_ids"]
            history = history + delta
            if (
                not history
                or not t["messages"]
                or any(type(x) is not int or x < 0 for x in history)
            ):
                raise ValueError(f"Invalid token delta {key}")
            gap = t.get("tool_gap_ns", 0)
            rows.append(
                dict(
                    id=key,
                    session_id=sid,
                    seq=i,
                    tree="explicit",
                    root=f"{j}/m0",
                    priority=t.get("priority", 0),
                    arrival_ns=t.get("arrival_ns", 0),
                    tool_gap_ns=gap,
                    messages=t["messages"],
                    prompt_tokens=len(history),
                    edges=[[rows[-1]["id"], "end", gap, "same"]] if rows else [],
                    parent="",
                    shared_blocks=0,
                    input_ids=history,
                )
            )
            if i + 1 < len(conv):
                reply = t.get("assistant_token_ids")
                if not isinstance(reply, list):
                    raise ValueError(f"Missing recorded assistant history after {key}")
                history = history + reply
        conversations.append(rows)
    return {"metadata": {"format": "recorded-ids-v1"}, "conversations": conversations}


def read_trace(doc):
    if doc.get("metadata", {}).get("block_size", BLOCK) != BLOCK:
        raise ValueError("Unsupported Weka block size")
    turns, refs = {}, {}
    sessions = set()
    for conv in doc["conversations"]:
        if not conv or conv[0]["session_id"] in sessions:
            raise ValueError("Empty or repeated conversation")
        sessions.add(conv[0]["session_id"])
        for i, t in enumerate(conv):
            k = t["id"]
            if k in turns or i != t["seq"] or not t["messages"]:
                raise ValueError(f"Invalid turn {k}")
            if t.keys() & {
                "out",
                "api",
                "api_time",
                "duration_ms",
                "duration_ns",
                "latency_ms",
                "ttft",
                "ttft_ms",
                "cached",
                "completion_tokens",
                "assistant_token_ids",
                "output_ids",
                "output_len",
                "output_tokens",
                "cached_tokens",
                "full",
                "joint",
                "admit",
                "admit_ns",
                "ready",
                "sent_ns",
                "end_ns",
                "sent",
                "end",
                "stop",
                "lengths",
            }:
                raise ValueError("Reference-only fields in public input")
            if any(
                type(t[f]) is not int
                for f in (
                    "seq",
                    "arrival_ns",
                    "tool_gap_ns",
                    "shared_blocks",
                    "prompt_tokens",
                    "priority",
                )
            ):
                raise ValueError(f"Invalid clock, size or priority for {k}")
            edges = tuple(tuple(e) for e in t["edges"])
            same = [
                p for p, event, _, kind in edges if kind == "same" and event == "end"
            ]
            if same != ([conv[i - 1]["id"]] if i else []):
                raise ValueError(f"Broken session dependency {k}")
            if i and t["session_id"] != conv[0]["session_id"]:
                raise ValueError("One session per conversation")
            refs[k] = t
            turns[k] = None
    if not turns:
        raise ValueError("Empty trace")
    storage = {k: ([v["parent"]] if v["parent"] else []) for k, v in refs.items()}
    if any(t["parent"] and t["parent"] not in refs for t in refs.values()):
        raise ValueError("Missing storage parent")
    for k in TopologicalSorter(storage).static_order():
        t = refs[k]
        n = t["shared_blocks"]
        prev = turns[t["parent"]] if t["parent"] else None
        if n < 0 or (
            n and (not prev or n > len(prev.blocks) or prev.tree != t["tree"])
        ):
            raise ValueError(f"Invalid prefix {k}")
        ids = t.get("input_ids")
        if ids is not None:
            if t["parent"] or n or "new_blocks" in t:
                raise ValueError(f"Ambiguous prompt encoding {k}")
            if any(type(x) is not int or not 0 <= x < 2**32 for x in ids):
                raise ValueError(f"Invalid token id {k}")
            ids = tuple(ids)
            path = tuple(
                ids[i : i + BLOCK] for i in range(0, len(ids) - BLOCK + 1, BLOCK)
            )
            size = len(ids)
        else:
            if any(type(b) is not int for b in t["new_blocks"]):
                raise ValueError(f"Invalid Weka block ID {k}")
            path = (prev.blocks[:n] if n else ()) + tuple(t["new_blocks"])
            size = len(path) * BLOCK
        if not 0 < size <= 262141 or size != t["prompt_tokens"]:
            raise ValueError(f"Length mismatch {k}")
        turns[k] = Turn(
            k,
            t["tree"],
            t["root"],
            t["session_id"],
            t["seq"],
            t["arrival_ns"],
            t["tool_gap_ns"],
            tuple(tuple(e) for e in t["edges"]),
            t["priority"],
            path,
            ids,
        )
    graph = {}
    for k, t in turns.items():
        if (
            t.root not in turns
            or (t.root == k and t.edges)
            or min(t.floor, t.gap) < 0
            or t.tree != turns[t.root].tree
        ):
            raise ValueError(f"Bad root or clock {k}")
        graph[k] = [t.root] if t.root != k else []
        for p, event, delay, _ in t.edges:
            if (
                p not in turns
                or event not in ("sent", "end")
                or type(delay) is not int
                or delay < 0
            ):
                raise ValueError(f"Invalid dependency {k}")
            graph[k].append(p)
    tuple(TopologicalSorter(graph).static_order())
    return turns
