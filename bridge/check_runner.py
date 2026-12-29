"""A synthetic CPU-only integration test for a local SGLang checkout."""

import argparse
import json
import os
from itertools import combinations_with_replacement
from pathlib import Path


def inputs():
    a, b = [1024] * 512, [1025] * 1024
    c, d = a + [1026] * 256, b + [1027] * 256
    for i, ids in enumerate((a, b, c, d, a + [1028] * 512, c)):
        yield "wk-" + str(i), ids, (0, 0, 1, 1, 2, 3)[i] * 1.0


def config(table):
    return dict(
        platform=dict(
            accelerator=dict(name="rtx_5090", hbm_capacity_gb=32),
            disk_read_bandwidth_gb=8,
            disk_write_bandwidth_gb=8,
            memory_read_bandwidth_gb=64,
            memory_write_bandwidth_gb=64,
            num_device_per_node=1,
        ),
        predictor=dict(name="replay", database_path=str(table), miss_strategy="zero"),
        scheduler=dict(backend_name="sglang", ignore_cpu_overhead=True),
    )


def pressure(workload, policy, table):
    rows = json.loads(workload.read_text())[policy]
    rows = [r if len(r) == 6 else [*r, 5] for r in rows]
    # Constant per-stage times make engine differences directly observable.
    shapes = {json.dumps([[4096, past]]): 0.005 for past in range(0, 131072, 4096)}
    decode = sorted({(1, n + j) for _, n, _, _, _, out in rows for j in range(out)})
    for width in (1, 2):
        for group in combinations_with_replacement(decode, width):
            shapes[json.dumps(group)] = 0.001
    with table.open("x") as f:
        json.dump(shapes, f)
    return [
        ("wk-" + k, [token] * n, start / 1e9, priority, out)
        for k, n, start, priority, token, out in rows
    ]


def run(model, table, out, metadata, *, workload=None, policy="lru"):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Hide all GPUs for this test")
    out.mkdir()
    settings = {
        "slru": {"protected_threshold": 2},
        "tlru": {"threshold": 6144, "next_prompt_estimate": 1024},
    }
    extra = []
    if policy in settings:
        extra = ["--radix-eviction-policy-config", json.dumps(settings[policy])]
    if workload is not None:
        requests = pressure(workload, policy, table)
    else:
        requests = [(*row, 0, 5) for row in inputs()]
    cfg = out / "simulation.json"
    cfg.write_text(json.dumps(config(table)))
    os.environ.update(
        SGLANG_USE_CPU_ENGINE="1",
        SGLANG_SET_CPU_AFFINITY="0",
        SGLANG_AUTO_NUMA_BIND="0",
        SGLANG_SIMULATOR_CONFIG_PATH=str(cfg),
        SGLANG_SIMULATOR_OUTPUT_MODE="OFFLINE",
        SGLANG_SIMULATOR_OUTPUT_DIR=str(out),
        WEKA_EVENTS=str(out / "events.jsonl"),
        WEKA_BOUNDARIES=str(out / "boundaries.jsonl"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )

    if metadata:
        # In this simulator revision the unified pool validates its target
        # attention backend. Only this CPU process configures target metadata.
        import sglang_simulator.compat as compat

        for key in (
            "attention_backend",
            "prefill_attention_backend",
            "decode_attention_backend",
        ):
            assert compat.CPU_ATTENTION_OVERRIDES[key] == "torch_native"
            compat.CPU_ATTENTION_OVERRIDES[key] = "triton"

    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils.network import get_free_port_below_ephemeral
    from sglang_simulator.dataset import GenericRequest, SimpleDataset
    from sglang_simulator.simulation.benchmark import BenchmarkConfig

    args = prepare_server_args(
        [
            "--host",
            "127.0.0.1",
            "--port",
            str(get_free_port_below_ephemeral()),
            "--model-path",
            str(model),
            "--load-format",
            "dummy",
            "--device",
            "cpu",
            "--skip-tokenizer-init",
            "--max-running-requests",
            "2",
            "--chunked-prefill-size",
            "4096",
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
            "3",
            "--attention-backend",
            "triton",
            "--mamba-backend",
            "triton",
            "--linear-attn-backend",
            "triton",
            "--schedule-policy",
            "fcfs",
            "--radix-eviction-policy",
            policy,
            "--enable-priority-scheduling",
            "--disable-priority-preemption",
            "--disable-prefill-cuda-graph",
            "--disable-decode-cuda-graph",
            *extra,
        ]
    )
    ds = SimpleDataset(
        reqs=[
            GenericRequest(
                token_ids=ids,
                input_length=len(ids),
                output_length=out_len,
                custom_params={"created_time": start},
                extra_args={"rid": k, "priority": priority},
            )
            for k, ids, start, priority, out_len in requests
        ]
    )
    runner = SGLangBenchmarkRunner(server_args=args, output_dir=str(out))
    try:
        options = BenchmarkConfig(request_rate=10, ignore_request_timestamp=False)
        metrics = runner.benchmark(options, ds)
        stats, steps = runner.get_request_stats(), runner.get_iteration_stats()
        print(
            "completed", metrics["completed"], "rows", len(stats), "steps", len(steps)
        )
        if metrics["completed"] != len(ds) or len(stats) != len(ds):
            raise ValueError("Incomplete synthetic run")
    finally:
        runner.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--unified-metadata", action="store_true")
    p.add_argument("--workload", type=Path)
    p.add_argument(
        "--policy", choices=("lru", "slru", "tlru", "priority"), default="lru"
    )
    opts = p.parse_args()
    run(
        opts.model.resolve(),
        opts.table.resolve(),
        opts.out.resolve(),
        opts.unified_metadata,
        workload=opts.workload,
        policy=opts.policy,
    )
