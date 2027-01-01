"""CPU-only first checkpoint. Run from the checkout with the package installed."""

import argparse
import asyncio
import csv
import hashlib
import io
import itertools
import json
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from time import perf_counter_ns

from sglang_simulator_agentx.metrics import index, ledger, signature, verify_inputs
from sglang_simulator_agentx.replay import server_replay
from sglang_simulator_agentx.trace import block_tokens, load, read_trace, token_digest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CASES = ("weka", "recorded")
PROFILE = EXAMPLES / "5090-hybrid.json"
SOURCES = ("weka.jsonl", "recorded.json", PROFILE.name)
PUBLIC = {
    "id",
    "tree",
    "root",
    "session_id",
    "seq",
    "priority",
    "arrival_ns",
    "tool_gap_ns",
    "messages",
    "prompt_tokens",
    "parent",
    "shared_blocks",
    "edges",
}


def save(path, doc):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cli(*args):
    subprocess.run(
        [sys.executable, "-B", "-m", "sglang_simulator_agentx.cli", *args], check=True
    )


def prepare(root):
    # Only the offline converters see original intervals and recorded replies.
    root.mkdir(parents=True)
    cli("convert", EXAMPLES / "weka.jsonl", "-o", root / "weka.json")
    cli("history", EXAMPLES / "recorded.json", "-o", root / "recorded.json")
    save(root / "profile.json", load(PROFILE))
    save(
        root / "sources.json",
        {name: digest(EXAMPLES / name) for name in SOURCES},
    )


def public_trace(root, case):
    doc = load(root / f"{case}.json")
    fields = PUBLIC | {"new_blocks" if case == "weka" else "input_ids"}
    for conv in doc["conversations"]:
        for row in conv:
            if set(row) != fields:
                raise ValueError(f"Unexpected public fields in {case}")
    return read_trace(doc)


def manifest(root):
    names = ["profile.json", "sources.json"]
    for case in CASES:
        names.extend((f"{case}.json", f"{case}.pred.json"))
    return {name: digest(root / name) for name in names}


def predict(root):
    if load(root / "profile.json") != load(PROFILE):
        raise ValueError("Use the fixed public example profile")
    for case in CASES:
        public_trace(root, case)
        cli(
            "simulate",
            root / f"{case}.json",
            "--profile",
            root / "profile.json",
            "--policies",
            "lru",
            "--seeds",
            "1",
            "--slots",
            "2",
            "-o",
            root / f"{case}.pred.json",
        )
    save(root / "seal.json", manifest(root))
    print("Prediction seal", digest(root / "seal.json"), flush=True)


def source_inputs(case):
    """Independent expansion of these two small fixtures on the evaluator only."""
    expected = {}
    if case == "recorded":
        for i, conv in enumerate(load(EXAMPLES / "recorded.json")["conversations"]):
            history = []
            for j, row in enumerate(conv):
                if j:
                    history.extend(conv[j - 1]["assistant_token_ids"])
                history.extend(row["delta_token_ids"])
                expected[f"{i}/m{j}"] = token_digest(history)
    else:
        lines = (EXAMPLES / "weka.jsonl").read_text(encoding="utf8").splitlines()
        for i, tree in enumerate(map(json.loads, lines)):
            main = group = 0
            for row in tree["requests"]:
                if row["type"] == "subagent":
                    items = [
                        (f"g{group}_{j}", r) for j, r in enumerate(row["requests"])
                    ]
                    group += 1
                else:
                    items = [(f"m{main}", row)]
                    main += 1
                for suffix, r in items:
                    expected[f"{i}/{suffix}"] = token_digest(
                        v for b in r["hash_ids"] for v in block_tokens(tree["id"], b)
                    )
    return expected


class Checkpoints:
    """Small independent LRU of completed prompt checkpoints, no generated KV.

    One record per aligned prompt, charged separately even for shared paths.
    Neither example approaches pool pressure. No simulator/cache code is used.
    """

    def __init__(self, config):
        layout = config["layout"]
        self.limit = config["capacity"] - layout["sink_bytes"]
        self.state = layout["state_bytes"]
        self.kv = layout["kv_bytes"]
        self.entries = OrderedDict()
        self.used = self.evictions = 0

    def access(self, ids):
        ids = tuple(ids)
        full = hit = 0
        for prefix in self.entries:
            n = 0
            for a, b in zip(prefix, ids[:-1]):
                if a != b:
                    break
                n += 1
            full = max(full, n)
            if n == len(prefix):
                hit = max(hit, n)
        if hit:
            self.entries.move_to_end(ids[:hit])
        depth = len(ids) // 64 * 64
        cost = depth * self.kv + self.state
        if depth and cost <= self.limit:
            key = ids[:depth]
            self.used -= self.entries.pop(key, 0)
            while self.used + cost > self.limit:
                self.used -= self.entries.popitem(last=False)[1]
                self.evictions += 1
            self.entries[key] = cost
            self.used += cost
        return full, hit


async def loopback(turns, config):
    from aiohttp import web

    # Synthetic service controls are created only after both predictions are sealed.
    lengths = dict.fromkeys(turns, 4)
    cache = Checkpoints(config)
    initial_entries = len(cache.entries)
    seen = {}
    origin = []

    async def generate(request):
        body = await request.json()
        key = body["rid"].removeprefix("wk-")
        ids = body["input_ids"]
        params = body["sampling_params"]
        if (
            key in seen
            or body["rid"] != "wk-" + key
            or key not in lengths
            or not params["ignore_eos"]
            or params["max_new_tokens"] != lengths[key]
            or body["priority"] != turns[key].priority
        ):
            raise web.HTTPBadRequest()
        admit = perf_counter_ns() - origin[0]
        full, cached = cache.access(ids)
        seen[key] = {
            "admit": admit,
            "full": full,
            "wire_digest": token_digest(ids),
            "order": len(seen) + 1,
            "cached": cached,
        }
        return web.json_response(
            {
                "meta_info": {
                    "prompt_tokens": len(ids),
                    "completion_tokens": lengths[key],
                    "finish_reason": {"type": "length"},
                    "cached_tokens": cached,
                }
            }
        )

    app = web.Application()
    app.router.add_post("/generate", generate)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}"
        rows = await server_replay(turns, lengths, url, on_start=origin.append)
    finally:
        await runner.cleanup()
    for row in rows:
        event = seen[row["key"]]
        if event["cached"] != row["cached"] or event["wire_digest"] != row["digest"]:
            raise ValueError(f"HTTP mismatch for {row['key']}")
        row.update(event)
    cell = {"policy": "lru", "capacity": config["capacity"], "requests": rows}
    return dict(
        **ledger(turns, [cell], "cpu_loopback"),
        initial_entries=initial_entries,
        evictions=cache.evictions,
        forced_tokens=lengths,
    )


def gate(turns, rows, t):
    """Recompute the lower bound from this side's observed clocks, without Calendar."""
    if t.key == t.root:
        return t.floor
    due = rows[t.root]["sent"] + t.floor - turns[t.root].floor
    same = join = None
    for key, event, lag, kind in t.edges:
        at = rows[key][event] + lag
        due = max(due, at)
        if kind == "same":
            same = at
        if kind == "join":
            join = max(join or 0, at)
    if join is not None and same is not None and join > same:
        due = max(due, same + t.gap)
    return due


def checked_rows(turns, doc, capacity, source):
    key = (signature(turns), capacity, "lru")
    if doc["source"] != source or set(index([doc])) != {key}:
        raise ValueError("Wrong source, trace, capacity or policy")
    rows = {r["key"]: r for r in doc["cells"][0]["requests"]}
    if rows.keys() != turns.keys():
        raise ValueError("Incomplete request pairing")
    if source == "cpu_loopback":
        verify_inputs([turns], [doc])
        if doc["initial_entries"] or doc["evictions"]:
            raise ValueError(
                "Expected an empty start and no pressure in these examples"
            )
        ordered = sorted(rows.values(), key=lambda r: r["order"])
        if [r["order"] for r in ordered] != list(range(1, len(rows) + 1)) or any(
            x["admit"] > y["admit"] for x, y in itertools.pairwise(ordered)
        ):
            raise ValueError("Invalid loopback order")
    for k, t in turns.items():
        r = rows[k]
        if source == "cpu_loopback" and (
            r["wire_digest"] != r["digest"] or r["out"] != doc["forced_tokens"][k]
        ):
            raise ValueError(f"Wire mismatch for {k}")
        due = gate(turns, rows, t)
        sent, ready = r["sent"], r.get("ready", r["sent"])
        if (
            r["inp"] != t.size
            or not 0 <= r["cached"] <= r["full"] < t.size
            or not 0 <= due <= sent <= ready <= r["admit"] <= r["end"]
        ):
            raise ValueError(f"Invalid clock, dependency or prefix for {k}")
    if min(rows.values(), key=lambda r: r["admit"])["full"]:
        raise ValueError("First admission must be cold")
    return rows


def compare(turns, pred, ref, capacity):
    a = checked_rows(turns, pred, capacity, "cpu")
    b = checked_rows(turns, ref, capacity, "cpu_loopback")
    order = {k: i for i, k in enumerate(sorted(a, key=lambda k: a[k]["admit"]), 1)}
    table = []
    for k in sorted(b, key=lambda k: b[k]["order"]):
        t = turns[k]
        row = {
            "key": k,
            "session": t.session,
            "seq": t.seq,
            "root": t.root,
            "edges": json.dumps(t.edges, separators=(",", ":")),
            "floor_ns": t.floor,
            "gap_ns": t.gap,
            "inputs": t.size,
            "input_sha256": token_digest(t.tokens()),
            "wire_sha256": b[k]["wire_digest"],
            "pred_order": order[k],
            "ref_order": b[k]["order"],
        }
        for label, rows in (("pred", a), ("ref", b)):
            row[f"{label}_gate_ns"] = gate(turns, rows, t)
            for field in ("sent", "admit", "end"):
                row[f"{label}_{field}_ns"] = rows[k][field]
            for field in ("out", "full", "cached"):
                row[f"{label}_{field}"] = rows[k][field]
        row["delta_cached"] = a[k]["cached"] - b[k]["cached"]
        table.append(row)
    n = sum(t.size for t in turns.values())
    x, y = (sum(r["cached"] for r in rows.values()) for rows in (a, b))
    return table, {
        "requests": len(table),
        "verified_inputs": len(table),
        "inputs": n,
        "pred_cached": x,
        "ref_cached": y,
        "pred_pct": 100 * x / n,
        "ref_pct": 100 * y / n,
        "abs_pp": 100 * abs(x - y) / n,
        "request_abs_pp": 100 * sum(abs(r["delta_cached"]) for r in table) / n,
        "first_hit_difference": next(
            (r["key"] for r in table if r["delta_cached"]), None
        ),
        "first_order_difference": next(
            (r["key"] for r in table if r["pred_order"] != r["ref_order"]), None
        ),
    }


def verify(root, *, audit=False):
    if load(root / "seal.json") != manifest(root):
        raise ValueError("Sealed inputs or predictions changed")
    if load(root / "sources.json") != {
        name: digest(EXAMPLES / name) for name in SOURCES
    }:
        raise ValueError("Original example changed")
    config = load(root / "profile.json")
    out = root / "loopback"
    if not audit:
        out.mkdir()
    summary = {
        "source": "cpu_loopback",
        "seal_sha256": digest(root / "seal.json"),
        "policy": "lru",
        "capacity": config["capacity"],
        "cases": {},
    }
    for case in CASES:
        turns = public_trace(root, case)
        expanded = {k: token_digest(t.tokens()) for k, t in turns.items()}
        if expanded != source_inputs(case):
            raise ValueError(f"Original input mismatch for {case}")
        pred = load(root / f"{case}.pred.json")
        path = out / f"{case}.ref.json"
        if audit:
            ref = load(path)
        else:
            ref = asyncio.run(loopback(turns, config))
            save(path, ref)
        table, stats = compare(turns, pred, ref, config["capacity"])
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
        data = buf.getvalue().encode("utf8")
        csv_path = out / f"{case}.csv"
        if audit:
            if csv_path.read_bytes() != data:
                raise ValueError(f"Report changed for {case}")
        else:
            with csv_path.open("xb") as f:
                f.write(data)
        stats["reference_sha256"] = digest(path)
        summary["cases"][case] = stats
        print(case, stats)
    if audit:
        if load(out / "summary.json") != summary:
            raise ValueError("Summary changed")
    else:
        save(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "predict", "verify", "run", "audit")
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "audit":
        verify(args.output, audit=True)
    for stage in (prepare, predict, verify):
        if args.action in ("run", stage.__name__):
            stage(args.output)
