"""Run the same serial cold-pool probe against Engine or the OFFLINE runner."""

import argparse
import json
import os
from pathlib import Path


def traffic(repeat=False):
    a = [1201] * 384
    b = a + [1202] * 256
    tail = a + [1203] * 127
    # Vary just the first token after the 511-token shared input.
    rows = [a, a, b, b, tail, tail + [1203 if repeat else 1204] + [1203] * 128]
    rows += [[1300 + i] * 256 for i in range(14)] + [b]
    rows += [[1400 + i] * 1536 for i in range(8)] + [b, b]
    return [(str(i), x, 3 if i == 4 else 1) for i, x in enumerate(rows)]


def arguments(model, page, states, *, context=4096, chunk=2048):
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    args = [
        "--model-path",
        str(model),
        "--skip-tokenizer-init",
        "--host",
        "127.0.0.1",
        "--port",
        str(get_free_port_below_ephemeral()),
        "--max-total-tokens",
        str(max(8192, context)),
        "--context-length",
        str(context),
        "--max-running-requests",
        "2",
        "--chunked-prefill-size",
        str(chunk),
        "--page-size",
        str(page),
        "--max-mamba-cache-size",
        str(states),
        "--hybrid-cache-checkpoints-level",
        "2",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--mamba-backend",
        "triton",
        "--linear-attn-backend",
        "triton",
        "--attention-backend",
        "triton",
        "--schedule-policy",
        "fcfs",
        "--radix-eviction-policy",
        "lru",
        "--disable-prefill-cuda-graph",
        "--disable-decode-cuda-graph",
        "--mem-fraction-static",
        "0.60",
    ]
    if os.environ["P04_MODE"] == "cpu":
        args += ["--device", "cpu", "--load-format", "dummy"]
    return prepare_server_args(args)


def simulate(opts, rows):
    from check_runner import config

    table = opts.out / "cost.json"
    shapes = {
        json.dumps([[len(x) - p, p]]): 0.005
        for _, x, _ in rows
        for p in range(0, len(x), opts.page)
    }
    for _, x, stop in rows:
        for end in range(64, len(x), 64):
            for past in range(0, end, opts.page):
                shapes[json.dumps([[end - past, past]])] = 0.005
        for past in range(len(x), len(x) + stop):
            shapes[json.dumps([[1, past]])] = 0.005
    table.write_text(json.dumps(shapes))
    cfg = opts.out / "simulation.json"
    cfg.write_text(json.dumps(config(table)))
    os.environ.update(
        SGLANG_SIMULATOR_CONFIG_PATH=str(cfg),
        SGLANG_SIMULATOR_OUTPUT_MODE="OFFLINE",
        SGLANG_SIMULATOR_OUTPUT_DIR=str(opts.out),
    )

    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner
    from sglang_simulator.dataset import GenericRequest, SimpleDataset
    from sglang_simulator.simulation.benchmark import BenchmarkConfig

    data = SimpleDataset(
        reqs=[
            GenericRequest(
                token_ids=x,
                input_length=len(x),
                output_length=n,
                custom_params={"created_time": float(i)},
                extra_args={"rid": key},
            )
            for i, (key, x, n) in enumerate(rows)
        ]
    )
    runner = SGLangBenchmarkRunner(
        server_args=arguments(opts.model, opts.page, opts.states),
        output_dir=str(opts.out),
    )
    try:
        metrics = runner.benchmark(
            BenchmarkConfig(request_rate=10, ignore_request_timestamp=False), data
        )
        if metrics["completed"] != len(rows) or metrics["replay_miss_steps"]:
            raise RuntimeError("Incomplete requests or time table")
    finally:
        runner.shutdown()


def generate(opts, rows):
    from sglang.srt.entrypoints.engine import Engine

    engine = Engine(server_args=arguments(opts.model, opts.page, opts.states))
    try:
        with (opts.out / "request.jsonl").open("x", buffering=1) as log:
            for key, x, n in rows:
                output = engine.generate(
                    input_ids=x,
                    rid=key,
                    sampling_params={
                        "temperature": 0,
                        "ignore_eos": True,
                        "max_new_tokens": n,
                    },
                )
                meta = output["meta_info"]
                log.write(
                    json.dumps(
                        {
                            "rid": key,
                            "input_length": meta["prompt_tokens"],
                            "final_device_hit_len": meta["cached_tokens"],
                            "output_length": meta["completion_tokens"],
                            "first_token": output["output_ids"][0],
                        }
                    )
                    + "\n"
                )
    finally:
        engine.shutdown()


if __name__ == "__mp_main__" and "P04_MODE" in os.environ:
    from witness import install

    install(os.environ["P04_MODE"] == "cpu")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("cpu", "gpu"))
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--page", type=int, default=16)
    parser.add_argument("--states", type=int, default=12)
    parser.add_argument("--repeat", action="store_true")
    opts = parser.parse_args()
    if opts.mode == "cpu":
        assert (
            os.environ["CUDA_VISIBLE_DEVICES"] == ""
            and os.getenv("SGLANG_USE_CPU_ENGINE") == "1"
        )
    elif not os.getenv("CUDA_VISIBLE_DEVICES", "").isdigit():
        parser.error("Select one idle GPU")
    opts.out = opts.out.resolve()
    opts.out.mkdir()
    os.environ.update(
        P04_MODE=opts.mode,
        P04_OUT=str(opts.out),
        SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="rust",
    )
    (simulate if opts.mode == "cpu" else generate)(opts, traffic(opts.repeat))
