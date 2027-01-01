# SPDX-License-Identifier: Apache-2.0
# Adapted from SemiAnalysisAI/agentx-harness (see NOTICE).
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Infer finite AgentX dependencies from one Weka v7 tree, without output labels."""

import math
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise

from .trace import BLOCK

EPSILON = 1e-6


@dataclass(slots=True)
class Request:
    key: str
    index: int
    model: str
    start: float
    duration: float
    blocks: list[int]
    edges: list = field(default_factory=list)

    @property
    def end(self):
        return self.start + self.duration

    def offset_ns(self, parent):
        # The finite AgentX barrier truncates the difference in milliseconds.
        return int((self.start * 1000 - parent.start * 1000) * 1e6)


def _seconds(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid Weka time {value!r}")
    return value


def _request(row, key, index):
    blocks = row["hash_ids"]
    if (
        row["type"] not in ("s", "n")
        or not isinstance(row["model"], str)
        or not isinstance(blocks, list)
        or not blocks
        or type(row["in"]) is not int
        or row["in"] != len(blocks) * BLOCK
        or any(type(b) is not int or b < 0 for b in blocks)
    ):
        raise ValueError(f"Invalid Weka request or block count {key}")
    return Request(
        key, index, row["model"], _seconds(row["t"]), _seconds(row["api_time"]), blocks
    )


def common_prefix(a, b):
    if not a or not b or a[0] != b[0]:
        return 0
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    return next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)


def _chains(requests):
    """Extend the longest eligible tail, then splice continuations of dead tails."""
    if not requests or any(a.start > b.start for a, b in pairwise(requests)):
        raise ValueError("Expected nonempty, chronological Weka requests")
    # An isolated title call belongs to the main agent. Never consult 'out'.
    first, *rest = requests
    first_blocks = set(first.blocks)
    if rest and all(first_blocks.isdisjoint(r.blocks) for r in rest):
        requests = rest

    chains = []
    forks = defaultdict(list)
    owner = {}
    for r in requests:
        best = (0, 0)
        parent = target = None
        for chain in chains:
            tail = chain[-1]
            n = common_prefix(tail.blocks, r.blocks)
            if n and (n, len(tail.blocks)) > best:
                best, parent = (n, len(tail.blocks)), tail
            if (
                n == len(tail.blocks)
                and tail.model == r.model
                and tail.end <= r.start + EPSILON
                and (target is None or n > len(target[-1].blocks))
            ):
                target = chain
        if target is None:
            target = []
            chains.append(target)
            if parent:
                forks[parent.key].append((len(chains) - 1, best[0]))
        target.append(r)
        owner[r.key] = target

    for r in requests:
        chain = owner[r.key]
        if chain[-1] is not r or r.key not in forks:
            continue
        candidates = []
        for i, depth in forks[r.key]:
            child = chains[i][0]
            gap = child.start - r.end
            if child.model != r.model or gap < -EPSILON:
                continue
            if gap > 3600 and depth * 2 < len(r.blocks):
                continue
            candidates.append((-depth, child.start, i))
        if not candidates:
            continue
        _, _, chosen = min(candidates)
        for child in chains[chosen]:
            owner[child.key] = chain
        chain.extend(chains[chosen])
        chains[chosen].clear()
        # A second compaction may now continue the newly extended chain.
        tail = chain[-1]
        for i, _ in forks[r.key]:
            if i != chosen:
                depth = common_prefix(tail.blocks, chains[i][0].blocks)
                if depth:
                    forks[tail.key].append((i, depth))
    if first is not requests[0]:
        chains[0].insert(0, first)
    return [c for c in chains if c]


def _frontiers(chains):
    """Join only the latest, non-transitive completions in this capture scope."""
    if len(chains) == 1:
        return
    for chain in chains:
        for r in chain:
            start = r.start * 1000
            frontier = []
            for other in chains:
                if other is chain:
                    continue
                latest = None
                for p in other:
                    if p.start >= r.start:
                        break
                    end = p.start * 1000 + p.duration * 1000
                    if end <= start and (latest is None or end >= latest[0]):
                        latest = end, p
                if latest:
                    frontier.append(latest)
            last_start = max((p.start * 1000 for _, p in frontier), default=0)
            for end, p in frontier:
                if p.start * 1000 == last_start or end > last_start:
                    r.edges.append((p.key, "end", 0, "frontier"))


def build_plan(tree, idx, priority=0):
    """Weka uses absolute child timestamps in seconds, group durations in ms."""
    if not isinstance(tree, dict) or not isinstance(tree.get("requests"), list):
        raise TypeError("Expected a Weka tree with a requests array")
    if tree["block_size"] != BLOCK or tree["hash_id_scope"] != "local":
        raise ValueError("Expected local 64-token Weka blocks")
    if not isinstance(tree["id"], str) or not tree["id"]:
        raise ValueError("Missing Weka trace ID")
    parents, groups = [], []
    for i, row in enumerate(tree["requests"]):
        if row["type"] != "subagent":
            parents.append(_request(row, f"m{len(parents)}", i))
            continue
        name = f"g{len(groups)}"
        inner = [_request(x, f"{name}_{j}", j) for j, x in enumerate(row["requests"])]
        chains = _chains(inner)
        _frontiers(chains)
        start = _seconds(row["t"])
        if inner[0].start < start - EPSILON:
            raise ValueError(f"Expected absolute timestamps in {name}")
        duration = row.get("duration_ms")
        end = (
            start + _seconds(duration) / 1000
            if duration is not None
            else max(r.end for r in inner)
        )
        groups.append((name, i, end, chains))

    top = _chains(parents)
    _frontiers(top)
    main = top[0]
    for i, chain in enumerate(top[1:]):
        groups.append((f"w{i}", chain[0].index, max(r.end for r in chain), [chain]))

    sessions = {"root": main}
    siblings = defaultdict(list)
    for name, index, end, chains in groups:
        parent = next((r for r in reversed(main) if r.index < index), None)
        if parent is None:
            raise ValueError(f"No main request precedes {name}")
        join = next(
            (r for r in main if r.index > index and r.start + EPSILON >= end), None
        )
        for j, chain in enumerate(chains):
            sessions[f"{name}.{j}"] = chain
            head = chain[0]
            head.edges.append((parent.key, "sent", head.offset_ns(parent), "spawn"))
            siblings[name[0], parent.key, join.key if join else None].append(head)
            if join:
                join.edges.append((chain[-1].key, "end", 0, "join"))

    # Only non-overlapping groups need to wait for the parent response.
    by_key = {r.key: r for r in main}
    for (_, key, _), heads in siblings.items():
        if min(round(r.start * 1e9) for r in heads) >= round(by_key[key].end * 1e9):
            for head in heads:
                head.edges.append((key, "end", 0, "parent_eof"))

    rows, blocks = {}, {}
    for session, chain in sessions.items():
        for seq, r in enumerate(chain):
            delay = 0
            if seq:
                previous = chain[seq - 1]
                r.edges.append((previous.key, "end", 0, "same"))
                delay = round(max(0, r.start - previous.end) * 1e9)
            rows[r.key] = {
                "seq": seq,
                "session": session,
                "edges": sorted(r.edges),
                "floor": r.offset_ns(main[0]),
                "delay": delay,
                "inp": len(r.blocks) * BLOCK,
            }
            blocks[r.key] = r.blocks
    return {
        "idx": idx,
        "trace": tree["id"],
        "root": main[0].key,
        "priority": priority,
        "rows": rows,
        "blocks": blocks,
    }
