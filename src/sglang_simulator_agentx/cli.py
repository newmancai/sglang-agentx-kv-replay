"""CLI for the CPU model, the opt-in GPU reference and paired rescoring."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean, median

from . import cost
from .cache import HYBRID, POLICIES, POOL_BYTES, CacheLayout
from .engine import simulate
from .metrics import ledger, score
from .replay import server_replay
from .trace import DATA, load, read_trace, recorded_history


def document(name):
    path = Path(name)
    if not path.is_file() and name in ("HX1", "HX2", "HX3", "HX4"):
        return load(DATA / "hx" / f"{name}.json.gz")
    return load(path if path.is_file() else DATA / f"{name}.json.gz")


def forecast(
    turns,
    capacities,
    policies=POLICIES,
    seeds=1,
    slots=2,
    steps=False,
    share=True,
    *,
    schedule_policy="fcfs",
    profile=None,
    layout=HYBRID,
    stop_sampler=cost.StopSampler,
    time_predictor=cost,
):
    if (
        not 1 <= seeds <= 8
        or not capacities
        or min(capacities) <= 0
        or len(set(capacities)) != len(capacities)
    ):
        raise ValueError("Expected 1–8 seeds and distinct capacities")
    if profile is None:
        profile = load(DATA / "profile.json")
    cells = []
    stats = []
    for capacity in capacities:
        samples = {p: [] for p in policies}
        for seed in range(32027, 32027 + seeds):
            result, cost = simulate(
                turns,
                profile,
                capacity,
                policies,
                seed,
                slots,
                steps,
                share,
                layout=layout,
                stop_sampler=stop_sampler,
                time_predictor=time_predictor,
                schedule_policy=schedule_policy,
            )
            stats.append(dict(capacity=capacity, seed=seed, **cost))
            for p, rows in result.items():
                samples[p].append({r["key"]: r for r in rows})
        for p, runs in samples.items():
            if seeds == 1:
                items = list(runs[0].values())
            else:
                fields = ("full", "cached", "out", "sent", "ready", "admit", "end")
                items = [
                    dict(
                        key=k,
                        inp=t.size,
                        **{f: mean(r[k][f] for r in runs) for f in fields},
                    )
                    for k, t in turns.items()
                ]
            completion = median(max(r["end"] for r in run.values()) for run in runs)
            cells.append(
                dict(
                    policy=p,
                    capacity=capacity,
                    completion_ns=completion,
                    requests=items,
                )
            )
    return dict(
        **ledger(turns, cells, "cpu"),
        runs=stats,
        slots=slots,
        schedule_policy=schedule_policy,
    )


def reconstruct(turns, path, policy, capacity):
    from .boundary_replay import simulate_order

    with path.open(encoding="utf-8") as f:
        first = json.loads(next(f))
        if first[:2] != [0, "phase"]:
            raise ValueError("Missing initial waiting phase")
        cache = simulate_order(
            turns, map(json.loads, f), policy, phase=first[2], capacity=capacity
        )
    return dict(
        source="conditional",
        policy=policy,
        capacity=capacity,
        events=cache.records,
        frees=cache.frees,
    )


def write(data, path):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if "mae_pp" in data:
        print(
            f"MAE {data['mae_pp']:.3f} pp, max {data['worst_pp']:.3f} pp, pairs {data['pairs_correct']}/{data['pairs']}"
        )
        print(
            "Local thresholds",
            data["local_check"],
            "verified inputs",
            data["inputs_verified"],
        )
    elif "cells" in data:
        for cell in data["cells"]:
            rows = cell["requests"]
            pct = 100 * sum(r["cached"] for r in rows) / sum(r["inp"] for r in rows)
            print(cell["capacity"], cell["policy"], len(rows), f"{pct:.4f}%")
    else:
        print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("convert", help="Convert raw AgentX Weka JSONL to agentic-trace")
    p.add_argument("source", type=Path, help="Weka v7 traces.jsonl[.gz]")
    p.add_argument(
        "--trees",
        nargs="+",
        type=int,
        help="Zero-based tree indices in panel order (default: all)",
    )
    p.add_argument(
        "--priorities",
        nargs="+",
        type=int,
        help="One priority per selected tree (default: 0)",
    )
    p.add_argument("--panel", default="weka")
    p.add_argument(
        "-o", "--output", required=True, type=Path, help="New .json or .json.gz file"
    )
    p = sub.add_parser("resolve", help="Resolve local HF and SRT JSON snapshots")
    p.add_argument("server_info", type=Path)
    p.add_argument("--model-config", type=Path, required=True)
    p.add_argument(
        "--profile", type=Path, help="Explicit device calibration and length prior"
    )
    p.add_argument("-o", "--output", required=True, type=Path)
    for name in (
        "export",
        "history",
        "simulate",
        "reconstruct",
        "replay",
        "score",
        "audit",
        "screen",
        "diagnose",
    ):
        p = sub.add_parser(name)
        p.add_argument("-o", "--output", required=True, type=Path)
        if name == "audit":
            p.add_argument("ledger", type=Path)
            p.add_argument("--fraction", type=float, default=0.2)
            p.add_argument("--panel", help="Select one panel from an archive")
        elif name != "score":
            p.add_argument("trace", help="Bundled panel such as W2MP or JSON[.gz] path")
        if name == "screen":
            p.add_argument("--fraction", type=float, default=0.2)
            p.add_argument("--capacity", type=int, default=POOL_BYTES)
        if name in ("simulate", "score"):
            p.add_argument(
                "--capacities",
                type=int,
                nargs="+",
                default=[POOL_BYTES] if name == "score" else None,
                help="Pool bytes",
            )
        if name == "simulate":
            p.add_argument("--schedule-policy", choices=("fcfs", "lpm"))
            p.add_argument(
                "--profile",
                type=Path,
                help="Calibrated JSON profile and optional cache layout",
            )
            p.add_argument(
                "--project-decode",
                action="store_true",
                help="Estimate clipped reserve on memory refusal",
            )
            p.add_argument("--policies", choices=POLICIES, nargs="+")
            p.add_argument("--seeds", type=int, default=1)
            p.add_argument("--slots", type=int, choices=(1, 2))
            p.add_argument(
                "--overlap",
                action="store_true",
                help="Overlap scheduler scans and deferred prefill commits with the next forward",
            )
            p.add_argument("--stepwise", action="store_true")
            p.add_argument("--independent", action="store_true")
        if name == "reconstruct":
            p.add_argument("--boundaries", type=Path, required=True)
            p.add_argument("--policy", choices=POLICIES, required=True)
            p.add_argument("--capacity", type=int, default=POOL_BYTES)
        if name == "diagnose":
            p.add_argument("--plan", type=Path, required=True)
            p.add_argument("--seed", type=int, default=32027)
            p.add_argument("--capacity", type=int, default=POOL_BYTES)
        if name == "replay":
            p.add_argument("--url", required=True)
            p.add_argument("--lengths", type=Path)
            p.add_argument("--policy", choices=POLICIES, required=True)
            p.add_argument("--capacity", type=int, required=True)
        if name == "score":
            p.add_argument("--pred", nargs="+", required=True)
            p.add_argument("--ref", nargs="+", required=True)
            p.add_argument(
                "--check-inputs",
                nargs="+",
                metavar="TRACE",
                help="Verify the server client token digests",
            )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Existing output {args.output}")
    if args.cmd == "convert":
        from .weka import convert_file

        try:
            trees, chains, turns = convert_file(
                args.source,
                args.output,
                trees=args.trees,
                priorities=args.priorities,
                panel=args.panel,
            )
        except (OSError, EOFError, ValueError) as exc:
            parser.error(str(exc))
        print(f"{trees} trees, {chains} conversations, {turns} turns -> {args.output}")
        return
    if args.cmd == "resolve":
        from .server_config import resolve

        calibration = load(args.profile) if args.profile else {}
        try:
            result = resolve(
                load(args.model_config),
                load(args.server_info),
                calibration.get("profile", calibration),
            )
        except ValueError as exc:
            parser.error(str(exc))
    elif args.cmd == "audit":
        from .risk import audit

        doc = load(args.ledger)
        result = audit(doc[args.panel] if args.panel else doc, args.fraction)
        print(f"Audit {result['budget']} / {result['requests']} LRU requests")
    elif args.cmd == "score":
        result = score(
            list(map(load, args.pred)),
            list(map(load, args.ref)),
            args.capacities,
            traces=(read_trace(document(p)) for p in args.check_inputs)
            if args.check_inputs
            else None,
        )
    else:
        doc = document(args.trace)
        if args.cmd == "history":
            doc = recorded_history(doc)
        turns = read_trace(doc)
        if args.cmd == "simulate":
            config = load(args.profile) if args.profile else {}
            profile = (
                config.get("profile", config) if config else load(DATA / "profile.json")
            )
            if not profile or not {"lengths", "chunk", "decode", "ingress"}.issubset(
                profile
            ):
                parser.error("Expected a device profile and length bank")
            if args.overlap:
                profile = dict(profile, overlap=True)
            if args.project_decode:
                profile = dict(profile, project_decode=True)
            result = forecast(
                turns,
                args.capacities or [config.get("capacity", POOL_BYTES)],
                args.policies or config.get("policies", POLICIES),
                args.seeds,
                args.slots or config.get("slots", 2),
                args.stepwise,
                not args.independent,
                schedule_policy=args.schedule_policy
                or config.get("schedule_policy", "fcfs"),
                profile=profile,
                layout=CacheLayout(**config.get("layout", {})),
            )
        elif args.cmd == "reconstruct":
            result = reconstruct(turns, args.boundaries, args.policy, args.capacity)
        elif args.cmd == "screen":
            from .risk import screen

            result = screen(turns, args.capacity, args.fraction)
        elif args.cmd == "diagnose":
            from .risk import diagnose

            result = diagnose(turns, load(args.plan), args.capacity, args.seed)
        elif args.cmd == "replay":
            if args.capacity <= 0:
                parser.error("Expected a positive capacity")
            source = args.lengths or DATA / f"{args.trace}.lengths.json"
            if not source.is_file():
                parser.error("Supply --lengths with the reference-only stop counts")
            lengths = load(source)
            response = asyncio.run(server_replay(turns, lengths, args.url))
            result = ledger(
                turns,
                [dict(policy=args.policy, capacity=args.capacity, requests=response)],
                "server",
            )
        else:
            result = doc
    write(result, args.output)


if __name__ == "__main__":
    main()
