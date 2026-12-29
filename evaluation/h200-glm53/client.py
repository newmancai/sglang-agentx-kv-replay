"""Optional live replay on a dedicated loopback server. Each trial clears its cache."""

import argparse
import asyncio
import gzip
import hashlib
import http.client
import json
import random
import re
import sys
import time
from array import array
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]

from forecast import prepare
from review import FROZEN, STAGES, check_seals
from sglang_simulator_agentx.trace import load

CONFIG = HERE.parents[1] / "examples" / "cache" / "glm-server.json"
REPORT = (
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "e2e_latency",
    "queue_time",
    "num_retractions",
    "first_token_latency",
    "prefill_latency",
)


def request(path, data=None):
    with closing(
        http.client.HTTPConnection("127.0.0.1", args.port, timeout=300)
    ) as conn:
        conn.request(
            "GET" if data is None else "POST",
            path,
            data,
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status}")
        return response.read()


def emit(record):
    print(
        json.dumps(record, separators=(",", ":"), allow_nan=False),
        file=output,
        flush=True,
    )


def pool_sample():
    data = request("/metrics").decode()
    pattern = (
        r"^sglang:((?:kv|mamba)_(?:available|used|evictable)_tokens)(?:\{.*?\})? (\S+)"
    )
    return {k: float(v) for k, v in re.findall(pattern, data, re.MULTILINE)}


def encode(row, i, run_id):
    # Only the client knows the service limits. Native EOS is enabled.
    cap = (16, 48, 32, 96, 24, 64)[i % 6]
    if run_id.startswith("long"):
        cap = (192, 384, 256, 512, 128, 320)[i % 6]
    if run_id.startswith("boundary"):
        cap = 8
    body = json.dumps(
        {
            "input_ids": row["ids"],
            "rid": f"{run_id}-{i}",
            "stream": False,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": cap,
                "ignore_eos": False,
            },
        },
        separators=(",", ":"),
    ).encode()
    words = array("I", json.loads(body)["input_ids"])
    assert words.itemsize == 4 and sys.byteorder == "little"
    digest = hashlib.sha256(words).hexdigest()
    assert digest == row["sha256"] and len(words) == row["n"]
    return body, cap, digest


async def replay(trial, rows, seal):
    encoded = [encode(r, i, trial) for i, r in enumerate(rows)]
    gates = {r["key"]: asyncio.Event() for r in rows}
    ends = {}
    flush = request("/flush_cache?timeout=10", b"")
    assert flush.startswith(b"Cache flushed.")
    emit({"trial": trial, "seal": seal, "count": len(rows), "flushed": True})
    base = time.perf_counter_ns()

    async def issue(row, item):
        key = row["key"]
        payload, cap, digest = item
        due = row["start"]
        for prev, lag in row["wait"]:
            await gates[prev].wait()
            due = max(due, ends[prev] + lag)
        while (delay := base + due - time.perf_counter_ns()) > 0:
            await asyncio.sleep(delay / 1e9)
        sent = time.perf_counter_ns() - base
        raw = await asyncio.to_thread(request, "/generate", payload)
        end = time.perf_counter_ns() - base
        meta = json.loads(raw)["meta_info"]
        reason = meta["finish_reason"]["type"]
        assert reason in ("length", "stop"), reason
        assert meta["prompt_tokens"] == row["n"]
        assert 0 <= meta["cached_tokens"] <= row["n"]
        assert 0 < meta["completion_tokens"] <= cap
        ends[key] = end
        gates[key].set()
        stats = {k: meta[k] for k in REPORT if k in meta}
        assert all(v is None or type(v) in (int, float) for v in stats.values())
        details = meta.get("cached_tokens_details") or {}
        stats["cached_tokens_details"] = {
            k: int(details[k]) for k in ("host", "device") if k in details
        }
        emit(
            dict(
                trial=trial,
                key=key,
                sent=sent,
                end=end,
                due=due,
                sha256=digest,
                cap=cap,
                reason=reason,
                **stats,
            )
        )

    async def monitor():
        while True:
            await asyncio.sleep(1)
            gauges = await asyncio.to_thread(pool_sample)
            emit(
                {
                    "trial": trial,
                    "sampled_ns": time.perf_counter_ns() - base,
                    "pools": gauges,
                }
            )

    observer = asyncio.create_task(monitor())
    try:
        await asyncio.gather(*(issue(r, e) for r, e in zip(rows, encoded, strict=True)))
    finally:
        observer.cancel()
        await asyncio.gather(observer, return_exceptions=True)
    emit({"trial": trial, "done": len(ends), "span_ns": max(ends.values())})


def measure(i, n, count):
    rng = random.Random(1200 + i)
    ids = [rng.randrange(40000, 48000) for _ in range(n)]
    data = json.dumps(
        {
            "input_ids": ids,
            "stream": False,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": count,
                "ignore_eos": True,
            },
        }
    ).encode()
    assert request("/flush_cache?timeout=10", b"").startswith(b"Cache flushed.")
    start = time.perf_counter_ns()
    meta = json.loads(request("/generate", data))["meta_info"]
    elapsed = (time.perf_counter_ns() - start) / 1e6
    assert meta["prompt_tokens"] == n and meta["completion_tokens"] == count
    assert meta["cached_tokens"] == 0
    server = meta.get("e2e_latency")
    assert server is None or type(server) in (int, float)
    emit({"rep": i, "n": n, "out": count, "ms": elapsed, "server": server})


def run():
    expected = load(CONFIG)
    info = json.loads(request("/server_info"))
    for key, value in expected.items():
        if key not in info or info[key] != value:
            raise ValueError(f"Server config differs at {key}")
    if args.stage == "calibration":
        for n in (4096, 16384, 65536):
            measure(0, n, 8)
            for i in (1, 2, 3):
                for count in (1, 49):
                    measure(i, n, count)
        return
    check_seals()
    emit({"config": expected})
    source = next(src for stage, _, src, _ in STAGES if stage == args.stage)
    payload = gzip.decompress((FROZEN / f"{source}.json.gz").read_bytes())
    seal = hashlib.sha256(payload).hexdigest()
    cases = json.loads(payload)["cases"]
    names = list(cases)
    if args.stage == "A":
        # The first stage ran in two waves, with pressure after the initial four trials.
        names.remove("pressure-serial")
        names.insert(4, "pressure-serial")
    elif args.stage == "repeat":
        names = [
            "pressure-parallel@2",
            "branch-serial@2",
            "pressure-serial@2",
            "pressure-parallel@3",
        ]
    for name in names:
        key = name.split("@")[0]
        turns = prepare(key)
        rows = [
            dict(row, ids=list(turns[row["key"]].tokens()))
            for row in cases[key]["plan"]
        ]
        asyncio.run(replay(name, rows, seal))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["calibration", *(s[0] for s in STAGES)])
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--exclusive",
        action="store_true",
        help="allow cache flush on a dedicated instance",
    )
    args = parser.parse_args()
    if not __debug__ or not args.exclusive or not 0 < args.port < 65536:
        parser.error(
            "require --exclusive and a valid dedicated loopback port, without -O"
        )
    with args.output.open("x", encoding="utf-8") as output:
        run()
