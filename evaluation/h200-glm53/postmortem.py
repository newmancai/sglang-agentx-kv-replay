"""Only retrospective diagnostics may feed measured completions back into replay."""

from dataclasses import replace
from statistics import mean

from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.trace import DATA, load


def replay(turns, data, doc, force_arrivals, *, layout):
    if force_arrivals:
        # Client sends, not server admission. This destroys closed-loop timing.
        turns = {
            k: replace(t, root=k, floor=data[k]["sent"], edges=())
            for k, t in turns.items()
        }
    profile = dict(
        load(DATA / "profile.json"),
        overlap=True,
        max_new_tokens=doc["budget"],
        **doc["costs"],
    )
    result, _ = simulate(
        turns,
        profile,
        doc["tokens"] * 1024 + 128,
        ("lru",),
        slots=2,
        layout=layout,
        stop_sampler=lambda *_: lambda t: data[t.key]["completion_tokens"],
    )
    return {r["key"]: r for r in result["lru"]}


def metrics(rows, data):
    tokens = sum(t["prompt_tokens"] for t in data.values())
    delta = [
        mean(d[k]["cached"] for d in rows) - r["cached_tokens"] for k, r in data.items()
    ]
    return (
        100 * sum(delta) / tokens,
        100 * sum(map(abs, delta)) / tokens,
        mean(max(t["end"] for t in d.values()) / 1e9 for d in rows),
    )
