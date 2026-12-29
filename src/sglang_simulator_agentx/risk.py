"""Rank requests from public CPU samples or one explicitly supplied LRU log."""

from hashlib import sha256
from heapq import heappop, heappush
from itertools import groupby
from math import ceil
from operator import itemgetter


def pressure(rows):
    """Find the largest other input in flight at dispatch on the same worker."""
    active = []
    seen = set()
    for sent, group in groupby(
        sorted(rows, key=itemgetter("sent")), itemgetter("sent")
    ):
        batch = list(group)
        for r in batch:
            key = r["key"]
            if not key or key in seen or not isinstance(key, str):
                raise ValueError("Expected unique string keys")
            if (
                any(
                    type(r[name]) is not int
                    for name in ("sent", "end", "inp", "cached")
                )
                or not 0 <= sent < r["end"]
                or not 0 <= r["cached"] <= r["inp"]
                or not r["inp"]
            ):
                raise ValueError(f"Invalid counts or timestamps for {key}")
            seen.add(key)
            heappush(active, (-r["inp"], r["end"], key))

        # Only the two largest live entries matter. If the largest is the
        # request itself, its rival is the second. End times are exclusive.
        while active[0][1] <= sent:
            heappop(active)
        best = heappop(active)
        while active and active[0][1] <= sent:
            heappop(active)
        second = active[0] if active else (0, 0, None)
        heappush(active, best)
        for r in batch:
            size, _, peer = second if r["key"] == best[2] else best
            yield dict(
                key=r["key"],
                inp=r["inp"],
                cached=r["cached"],
                peer=peer,
                peer_tokens=-size,
                score=-size * r["cached"],
            )


def shortlist(rows, fraction, method="score"):
    if not rows or not 0 < fraction <= 1:
        raise ValueError("Expected records and a fraction in (0,1]")
    order = sorted(rows, key=lambda r: (-r[method], sha256(r["key"].encode()).digest()))
    return order[: ceil(fraction * len(order))]


def audit(doc, fraction=0.2):
    """Read an LRU server ledger or the equivalent list of five public fields."""
    trace = doc.get("trace") if isinstance(doc, dict) else None
    if isinstance(doc, dict):
        cells = doc.get("cells", [])
        if (
            doc.get("source") not in {"server", "archived_5090"}
            or len(cells) != 1
            or cells[0]["policy"] != "lru"
        ):
            raise ValueError("Use a single LRU server run")
        doc = cells[0]["requests"]
    if not isinstance(doc, list):
        raise ValueError("Expected a request list")
    rows = list(pressure(doc))
    selected = shortlist(rows, fraction)
    return dict(
        source="lru_audit",
        trace=trace,
        requests=len(rows),
        budget=len(selected),
        positive_scores=sum(r["score"] > 0 for r in rows),
        selected=selected,
    )


def recovery_scores(samples):
    """Keep the recoverability gap separate from in-flight pressure."""
    totals = {}
    for count, rows in enumerate(samples, 1):
        by_key = {r["key"]: r for r in rows}
        if count > 1 and totals.keys() != by_key.keys():
            raise ValueError("Unpaired LRU samples")
        for row in pressure(rows):
            k = row["key"]
            t = totals.setdefault(
                k, dict(key=k, inp=row["inp"], full=0, cached=0, peer_tokens=0)
            )
            if row["inp"] != t["inp"]:
                raise ValueError("Unpaired inputs")
            t["full"] += by_key[k]["full"]
            t["cached"] += row["cached"]
            t["peer_tokens"] += row["peer_tokens"]
    for t in totals.values():
        for key in ("full", "cached", "peer_tokens"):
            t[key] /= count
        t["score"] = (t["full"] - t["cached"]) * t["peer_tokens"]
    return list(totals.values())


def screen(turns, capacity, fraction=0.2):
    """No history is needed. Only run the LRU policy for this shortlist."""
    from .engine import simulate
    from .metrics import signature
    from .trace import DATA, load

    profile = load(DATA / "profile.json")
    samples = (
        simulate(turns, profile, capacity, ("lru",), seed)[0]["lru"]
        for seed in range(32027, 32035)
    )
    rows = recovery_scores(samples)
    selected = shortlist(rows, fraction)
    return dict(
        source="cpu_screen",
        trace=signature(turns),
        capacity=capacity,
        requests=len(rows),
        budget=len(selected),
        positive_scores=sum(r["score"] > 0 for r in rows),
        selected=selected,
    )


def diagnose(turns, plan, capacity, seed):
    """The engine receives an immutable set of keys, never the observed hits."""
    from .engine import simulate
    from .metrics import signature
    from .trace import DATA, load

    if plan.get("source") not in ("lru_audit", "cpu_screen") or plan["requests"] != len(
        turns
    ):
        raise ValueError("Expected an audit or screen plan for this panel")
    if plan.get("capacity", capacity) != capacity:
        raise ValueError("Capacity mismatch")
    if plan.get("trace") and plan["trace"] != signature(turns):
        raise ValueError("Trace mismatch")
    watch = frozenset(r["key"] for r in plan["selected"])
    if (
        not watch
        or len(watch) != plan["budget"]
        or len(watch) != len(plan["selected"])
        or any(
            r["key"] not in turns or turns[r["key"]].size != r["inp"]
            for r in plan["selected"]
        )
    ):
        raise ValueError("Selected keys or input lengths do not match")
    outputs, work = simulate(
        turns,
        load(DATA / "profile.json"),
        capacity,
        seed=seed,
        watch=watch,
        stop_after_watch=True,
    )
    return dict(
        source="cpu_diagnostic",
        capacity=capacity,
        seed=seed,
        requests=len(turns),
        watched=len(watch),
        work=work,
        policies=outputs,
    )
