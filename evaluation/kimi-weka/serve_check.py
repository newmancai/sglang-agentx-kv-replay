"""Opt-in reference runner. Operates only on a dedicated, idle loopback SGLang service."""
import argparse
import asyncio
import http.client
import json
import math
from pathlib import Path
import random
import re
import time
import uuid

from common import HERE, PANELS, SRC, load, read_panel, require, sha, token_digest, write_json
from sglang_simulator_agentx.replay import replay

CONFIG = {
    "tp_size": 16, "ep_size": 16, "max_total_num_tokens": 262144,
    "max_running_requests": 2, "context_length": 196608, "chunked_prefill_size": 4096,
    "mamba_track_interval": 256, "max_mamba_cache_size": 24, "mamba_ssm_dtype": "float32",
    "mamba_radix_cache_strategy": "extra_buffer", "hybrid_cache_checkpoints_level": 2,
    "page_size": 64, "kv_cache_dtype": "fp8_e4m3", "radix_eviction_policy": "lru",
    "schedule_policy": "fcfs", "disable_overlap_schedule": False,
    "enable_unified_memory": False, "disable_radix_cache": False,
    "enable_hierarchical_cache": False, "enable_hisparse": False,
    "enable_priority_scheduling": False, "enable_mixed_chunk": False,
    "speculative_algorithm": None, "disaggregation_mode": "null",
    "enable_metrics": True, "version": "1.0.1",
}
PREFILL = re.compile(
    rb"Prefill batch(?: \[\d+\])?, #new-seq: (\d+), #new-token: (\d+), "
    rb"#cached-token: (\d+), .*?#running-req: (\d+), #queue-req: (\d+)"
)


class LocalServer:
    def __init__(self, port, model):
        self.port, self.model = port, model

    def call(self, route, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=900)
        try:
            c.request("GET" if body is None else "POST", route, body, {"Content-Type": "application/json"})
            r = c.getresponse()
            require(r.status == 200, (route, r.status))
            return r.read()
        finally:
            c.close()

    def check(self):
        info = json.loads(self.call("/server_info"))
        require(info.get("served_model_name") == self.model, "Unexpected service")
        for key, value in CONFIG.items():
            require(key in info and info[key] == value, f"Server configuration mismatch: {key}")
        return {k: info[k] for k in CONFIG}

    def flush(self):
        self.check()
        require(b"Cache flushed" in self.call("/flush_cache?timeout=15", b""), "KV was not flushed")
        time.sleep(0.2)

    @staticmethod
    def payload(ids, count):
        return json.dumps({
            "rid": "fixed-" + uuid.uuid4().hex, "input_ids": ids, "stream": False,
            "sampling_params": {"temperature": 0, "max_new_tokens": count, "ignore_eos": True},
        }, separators=(",", ":")).encode()

    def generate(self, payload):
        m = json.loads(self.call("/generate", payload))["meta_info"]
        # Neither response tokens nor text, request UUIDs or absolute timestamps are exported.
        result = {k: m[k] for k in ("cached_tokens", "prompt_tokens", "completion_tokens", "num_retractions")}
        result["finish_reason"] = {"type": m["finish_reason"]["type"]}
        for key in ("request_received_ts", "first_token_latency", "before_queue", "prefill_latency",
                    "after_prefill", "other_queue", "storage_prefetch_wait", "e2e_latency"):
            if isinstance(m.get(key), (float, int)) and math.isfinite(m[key]):
                result[key] = m[key]
        return result

    def warm(self):
        for index, n in enumerate((128, 4096, 16384)):
            self.flush()
            rng = random.Random(66100 + index)
            ids = [rng.randrange(1000, 31000) for _ in range(n)]
            m = self.generate(self.payload(ids, 8))
            require((m["completion_tokens"], m["prompt_tokens"], m["cached_tokens"]) == (8, n, 0), "warmup")
            print("Warmed", n, "fields", sorted(m), flush=True)
        self.flush()


def fetch_batches(path, pos):
    if path is None:
        return []
    with path.open("rb") as f:
        f.seek(pos)
        data = f.read()
    batches = [list(map(int, m.groups())) for m in PREFILL.finditer(data)]
    require(len(batches) == data.count(b"Prefill batch"), "Unrecognized SGLang log format")
    return batches


def relative_phases(m, first):
    # Keep only differences, in ns. Some SRT paths omit a phase when timing is unavailable.
    out = {}
    if "request_received_ts" in m and first is not None:
        out["received"] = round((m["request_received_ts"] - first)*1e9)
        if all(key in m for key in ("first_token_latency", "prefill_latency", "after_prefill")):
            out["first_forward"] = out["received"] + round(
                (m["first_token_latency"] - m["prefill_latency"] - m["after_prefill"])*1e9)
    for k in ("first_token_latency", "prefill_latency", "other_queue", "before_queue", "e2e_latency"):
        if k in m:
            out[k] = round(m[k]*1e9)
    return out


async def run(server, name, args, seal):
    out = args.dest / (name + ".json")
    require(not out.exists(), f"Refusing to overwrite {out}")
    turns, counts = read_panel(args.inputs, name)
    payloads, digests, meta = {}, {}, {}
    for k,t in turns.items():
        ids = t.tokens()
        payloads[k] = server.payload(ids, counts[k])
        digests[k] = token_digest(ids)
    server.flush()
    offset = args.log.stat().st_size if args.log else 0

    async def submit(turn, count):
        k = turn.key
        require(count == counts[k], "Changed public budget")
        meta[k] = await asyncio.to_thread(server.generate, payloads[k])
        print(name, len(meta), "/", len(turns), "returned", k, flush=True)
        return meta[k]

    rows = await replay(turns, counts, submit)
    first = min((m["request_received_ts"] for m in meta.values() if "request_received_ts" in m), default=None)
    for r in rows:
        r["digest"] = digests[r["key"]]
        r["phases_ns"] = relative_phases(meta[r["key"]], first)
    time.sleep(.5)
    batches = fetch_batches(args.log, offset)
    data = dict(panel=name, prediction=seal["predictions_sha256"], cold=True, config=CONFIG,
                rows=rows, prefill=batches)
    write_json(out, data)
    print("COMPLETE", name, len(rows), "elapsed_s", round(max(r["end"] for r in rows)/1e9, 3), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True, help="Exact served model name of your isolated Kimi instance")
    ap.add_argument("--dedicated", action="store_true", help="This private loopback instance may be flushed")
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--seal", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--log", type=Path, help="Rank 0 server log for prefill accounting")
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    args = ap.parse_args()
    require(args.dedicated and 0 < args.port < 65536, "Needs a dedicated local endpoint")
    seal = load(args.seal)
    for name in ("prompts.json", "budgets.json"):
        require(sha(args.inputs/name) == seal["inputs"][name], name)
    for name in ("trace", "clock", "replay"):
        key = f"src/sglang_simulator_agentx/{name}.py"
        require(sha(SRC.parent/key) == seal["source"][key], key)
    require(sha(HERE/"common.py") == seal["source"]["evaluation/kimi-weka/common.py"], "common.py")
    server = LocalServer(args.port, args.model)
    print("Checked fixed workload and SGLang", server.check()["version"], flush=True)
    args.dest.mkdir(exist_ok=True,parents=True)
    if args.warm:
        server.warm()
    for name in args.panels:
        print("START", name, flush=True)
        asyncio.run(run(server, name, args, seal))


if __name__ == "__main__":
    main()
