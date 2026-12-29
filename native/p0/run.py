"""Isolated SGLang Simulator checks. Use a fresh process and output per cell."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from check_runner import config, inputs, pressure


def workloads(case, table, policy, source):
    if case == "pressure":
        return pressure(source, policy, table)
    if case == "bridge":
        return [(*r, 0, 5) for r in inputs()]
    if case == "clock":
        rows = [
            (str(i), [1100 + i] * 512, 10.0 * i, 0, n)
            for i, n in enumerate((1, 2, 3, 1, 1))
        ]
    elif case == "pages":
        # A partial page, an identical retry, a shared tail and decode across 512.
        a = [1100] * 384
        b = a + [1101] * 256
        ids = [a, a, b, b, a + [1102] * 127, a + [1102] * 256]
        rows = [(str(i), x, float(i), 0, 3 if i == 4 else 1) for i, x in enumerate(ids)]
    else:
        # One token past the 64-token grid makes the fork itself stateless.
        extra = int(case == "fork")
        a, b = [1201] * 512, [1202] * (128 + extra)
        c = a + b + [1203] * (384 - extra)
        probe = a + b[:128] + [1206] * 384
        ids = [c, a + b + [1204] * (384 - extra), a, c + [1205] * 512, probe]
        rows = [(str(i), x, float(i), 0, 1) for i, x in enumerate(ids)]
    # Charge every possible checkpoint cut, including intermediate chunks.
    shapes = {
        json.dumps([[end - past, past]]): 0.005
        for end in range(64, max(len(r[1]) for r in rows) + 1, 64)
        for past in range(0, end, 64)
    }
    for _, ids, _, _, stop in rows:
        for past in range(0, len(ids), 64):
            shapes[json.dumps([[len(ids) - past, past]])] = 0.005
        for n in range(len(ids), len(ids) + stop):
            shapes[json.dumps([[1, n]])] = 0.005
    table.write_text(json.dumps(shapes))
    return rows


def run(opts):
    if (
        os.getenv("CUDA_VISIBLE_DEVICES") != ""
        or os.getenv("SGLANG_USE_CPU_ENGINE") != "1"
    ):
        raise RuntimeError("Hide all GPUs and enable the CPU engine")
    os.environ.update(SGLANG_AUTO_NUMA_BIND="0", SGLANG_SET_CPU_AFFINITY="0")
    out = opts.output.resolve()
    out.mkdir()
    table = opts.source.resolve() if opts.case == "bridge" else out / "replay.json"
    rows = workloads(opts.case, table, opts.policy, opts.source)
    settings = config(table)
    args = [
        "--model-path",
        str(opts.model.resolve()),
        "--device",
        "cpu",
        "--load-format",
        "dummy",
        "--skip-tokenizer-init",
        "--host",
        "127.0.0.1",
        "--chunked-prefill-size",
        "4096",
        "--max-running-requests",
        "2",
        "--schedule-policy",
        "fcfs",
        "--radix-eviction-policy",
        opts.policy,
        "--disable-prefill-cuda-graph",
        "--disable-decode-cuda-graph",
        "--mamba-backend",
        "triton",
        "--linear-attn-backend",
        "triton",
    ]
    if opts.arch == "qwen":
        args += [
            "--page-size",
            "1",
            "--max-total-tokens",
            "262144",
            "--context-length",
            "262144",
            "--enable-unified-memory",
            "--max-mamba-cache-size",
            "41",
            "--hybrid-cache-checkpoints-level",
            "2" if opts.case in ("fork", "aligned") else "3",
            "--attention-backend",
            "triton",
            "--enable-priority-scheduling",
            "--disable-priority-preemption",
        ]
    else:
        settings["platform"].update(
            accelerator={"name": "h200", "hbm_capacity_gb": 141}, num_device_per_node=4
        )
        args += [
            "--tp-size",
            "4",
            "--page-size",
            "256",
            "--max-total-tokens",
            "163840",
            "--context-length",
            "98304",
            "--max-mamba-cache-size",
            "128",
            "--hybrid-cache-checkpoints-level",
            "2",
            "--kv-cache-dtype",
            "bfloat16",
        ]
    if opts.case in ("fork", "aligned"):
        args += ["--mamba-max-states-per-path", "1"]
    if opts.no_overlap:
        args += ["--disable-overlap-schedule"]
    if opts.keep_extra_buffer:
        args += ["--mamba-radix-cache-strategy", "extra_buffer"]
    policy = {
        "slru": {"protected_threshold": 2},
        "tlru": {"threshold": 6144, "next_prompt_estimate": 1024},
    }
    if opts.policy in policy:
        args += ["--radix-eviction-policy-config", json.dumps(policy[opts.policy])]

    cfg = out / "simulation.json"
    cfg.write_text(json.dumps(settings))
    os.environ.update(
        SGLANG_SIMULATOR_CONFIG_PATH=str(cfg),
        SGLANG_SIMULATOR_OUTPUT_MODE="OFFLINE",
        SGLANG_SIMULATOR_OUTPUT_DIR=str(out),
    )
    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils.network import get_free_port_below_ephemeral
    from sglang_simulator.dataset import GenericRequest, SimpleDataset
    from sglang_simulator.simulation.benchmark import BenchmarkConfig

    manifest = {
        "args": args,
        "config_sha256": hashlib.sha256(
            (opts.model / "config.json").read_bytes()
        ).hexdigest(),
        "table_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
        "requests": [(key, len(ids), t, pri, n) for key, ids, t, pri, n in rows],
    }
    (out / "case.json").write_text(json.dumps(manifest))
    args += ["--port", str(get_free_port_below_ephemeral())]
    ds = SimpleDataset(
        reqs=[
            GenericRequest(
                token_ids=ids,
                input_length=len(ids),
                output_length=n,
                custom_params={"created_time": t},
                extra_args={"priority": pri, "rid": key},
            )
            for key, ids, t, pri, n in rows
        ]
    )
    runner = SGLangBenchmarkRunner(
        server_args=prepare_server_args(args), output_dir=str(out)
    )
    try:
        metrics = runner.benchmark(
            BenchmarkConfig(request_rate=10, ignore_request_timestamp=False), ds
        )
        if metrics["completed"] != len(rows):
            raise RuntimeError("Incomplete execution")
        if metrics["replay_miss_steps"]:
            raise RuntimeError("Replay table incomplete")
    finally:
        runner.shutdown()


if __name__ == "__mp_main__" and os.getenv("P0_TRACE"):
    from observe import attach

    attach()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("qwen", "glm"))
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--case",
        choices=("clock", "fork", "aligned", "bridge", "pressure", "pages"),
        default="clock",
    )
    parser.add_argument("--source", type=Path)
    parser.add_argument(
        "--policy", choices=("lru", "slru", "tlru", "priority"), default="lru"
    )
    parser.add_argument("--no-overlap", action="store_true")
    parser.add_argument("--keep-extra-buffer", action="store_true")
    opts = parser.parse_args()
    if opts.case in ("bridge", "pressure") and not opts.source:
        parser.error("--source is required for bridge and pressure")
    run(opts)
