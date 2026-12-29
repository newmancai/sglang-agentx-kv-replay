"""Freeze CPU-only GLM transfer predictions before starting any reference traffic."""

import json
import time
from dataclasses import replace
from pathlib import Path
from statistics import median

from sglang_simulator_agentx.cache import CacheLayout
from sglang_simulator_agentx.cost import StopSampler
from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.trace import DATA, Turn, load, read_trace, token_digest

INPUT = Path(__file__).resolve().parents[1] / "inputs"
# Fixed, disjoint split on session identity across fit, pressure and branches.
TRACES = {
    "fit": ("W5S2", ["79/root", "88/root"], 8),
    "pressure": ("W5S4", ["308/root", "89/root", "220/root"], 6),
    "branch": ("W3LP", ["332/g0.0", "332/g1.0"], 7),
    "transfer": ("W5S3", ["188/root", "35/g0.0", "130/root"], 6),
    "shift": ("W5S1", ["62/root", "269/root", "72/root"], 6),
    "siblings": ("W4MP", [f"364/g{i}.0" for i in range(4)], 4),
    "linked": ("W3MP", [f"198/g{i}.0" for i in range(4)], 5),
    "narrow": ("W4MN", ["194/root", "237/root", "74/root"], 6),
    "roomy": ("W3MN", ["21/root", "321/root", "58/root"], 6),
    "forks": ("W4LP", ["172/g1.0", "172/g2.0", "172/g4.0"], 6),
    "mixed": ("W3LN", ["138/g0.0", "138/g1.0", "343/root"], 6),
    "churn": ("W4LN", ["305/g0.0", "305/g1.0", "280/root"], 5),
    "short": ("W3MP", ["156/root", "352/root", "117/root"], 6),
    "long": ("W3MP", ["156/root", "352/root", "117/root"], 6),
}
PAGE = 256
SEEDS = range(32027, 32035)


def sessions(trace):
    if trace in ("fork", "tail"):
        # Four independent prompts with the same 24,576-token prefix.
        # Only the first prompt's stopping point differs between the arms.
        for j in range(4):
            prefix = tuple(range(384))
            suffix = tuple(range(1000 + j * 16, 1016 + j * 16))
            blocks = prefix if trace == "tail" and j == 0 else prefix + suffix
            key = f"test{j}/m0"
            yield [Turn(key, "control", key, f"test{j}/root", 0, 0, 0, (), 0, blocks)]
        return
    if trace == "boundary":
        for j, n in enumerate((192, 256, 320, 448, 512, 576, 4032, 4096, 4160, 8320)):
            yield [
                Turn(
                    f"p{j}/m{i}",
                    f"p{j}",
                    f"p{j}/m0",
                    f"p{j}/root",
                    i,
                    0,
                    0,
                    (),
                    0,
                    tuple(range(size // 64)),
                )
                for i, size in enumerate((n, n + 512))
            ]
        return
    name, ids, n = TRACES[trace]
    turns = read_trace(load(INPUT / f"{name}.json.gz"))
    if trace in ("short", "long"):
        other = read_trace(load(INPUT / "W4MP.json.gz"))
        assert turns.keys().isdisjoint(other)
        turns.update(other)
        assert len({t.tree for t in turns.values() if t.session in ids}) == 3
    for session in ids:
        group = sorted(
            (t for t in turns.values() if t.session == session), key=lambda t: t.seq
        )[:n]
        assert [t.seq for t in group] == list(range(n))
        yield group


def prepare(case):
    trace, mode = case.split("-")
    chains = list(sessions(trace))
    ordered = [t for group in zip(*chains, strict=True) for t in group]
    if trace == "boundary":
        ordered = [t for chain in chains for t in chain]
    turns = {}
    last = {}
    roots = {c[0].session: (c[0].key, i * 30_000_000) for i, c in enumerate(chains)}
    for i, t in enumerate(ordered):
        deps = []
        lag = 10_000_000
        if t.seq:
            deps.append((last[t.session], "end", lag, "same"))
        if mode == "serial":
            root, floor = ordered[0].key, 0
            if i and (not deps or deps[0][0] != ordered[i - 1].key):
                deps.append((ordered[i - 1].key, "end", lag, "join"))
        elif mode == "parallel":
            root, floor = roots[t.session]
        else:
            raise ValueError(mode)
        assert t.size < 98000
        turns[t.key] = replace(
            t, priority=0, root=root, edges=tuple(deps), floor=floor, gap=0
        )
        last[t.session] = t.key
    return turns


def hardware_cost(path):
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
    ]
    points = {(r["n"], r["rep"], r["out"]): r["ms"] for r in rows if r["rep"]}
    assert len(points) == 18
    chunks, decode = [], []
    prev_n, prev_ms = 0, 0
    for n in (4096, 16384, 65536):
        first = median(points[n, i, 1] for i in (1, 2, 3))
        step = median((points[n, i, 49] - points[n, i, 1]) / 48 for i in (1, 2, 3))
        chunk = (first - prev_ms) * 4096 / (n - prev_n)
        assert step > 0 and chunk > 0
        chunks.extend((k, chunk) for k in range(prev_n, n, 4096))
        decode.append((n, step))
        prev_n, prev_ms = n, first
    # A single-sequence probe only identifies BS1. Keep BS2 as a stated proxy.
    return {
        "chunk": chunks,
        "decode": {"1": decode, "2": [(2 * n, v) for n, v in decode]},
        "decode_scale": 1,
        "extend_scale": 1,
    }


def request_plan(turns):
    return [
        {
            "key": k,
            "n": t.size,
            "sha256": token_digest(t.tokens()),
            "start": t.floor,
            "wait": [(p, lag) for p, event, lag, tag in t.edges],
        }
        for k, t in turns.items()
    ]


def forecast(
    case, tokens, cap, costs=None, grid=None, level=None, page=None, prior=None
):
    turns = prepare(case)
    # v0.8.1 has a single byte pool. Preserve the native KV token limit and
    # checkpoint eligibility, assuming nonbinding separate KDA capacity.
    # 1024:1 are accounting units, NOT the physical bytes/token of GLM.
    layout = CacheLayout(kv_bytes=1024, state_bytes=1, sink_bytes=0, track=PAGE)
    if grid:
        layout = replace(layout, checkpoint_grid=grid)
    if level:
        layout = replace(layout, hybrid_cache_checkpoints_level=level)
    if page:
        layout = replace(layout, page_size=page)
    profile = dict(load(DATA / "profile.json"), overlap=True)
    if cap:
        profile["max_new_tokens"] = cap
    if costs:
        profile.update(costs)
    sampler = StopSampler
    if prior == "uniform":
        assert cap and cap > 1
        bank = list(range(1, cap + 1))
        profile.update(lengths={"all": bank}, short_roots=bank, cadence=None)
    elif prior == "midpoint":
        assert cap and cap > 1

        def sampler(profile, turns, seed):
            return lambda t: cap // 2

    draws, timings = [], []
    for seed in SEEDS[:1] if prior == "midpoint" else SEEDS:
        start = time.perf_counter_ns()
        rows, _ = simulate(
            turns,
            profile,
            tokens * 1024 + 128,
            ("lru",),
            seed,
            slots=2,
            layout=layout,
            stop_sampler=sampler,
            watch=set(turns),
        )
        timings.append(time.perf_counter_ns() - start)
        draws.append({r["key"]: r for r in rows["lru"]})
    return {"plan": request_plan(turns), "draws": draws, "cpu_ns": timings}
