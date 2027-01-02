import os, sys, json, time, hashlib, array, random, heapq
from pathlib import Path


def load(p):
    return json.loads(Path(p).read_bytes())


def rid(i, j):
    return f"s{i:02d}t{j}"


def main(tag, case):
    from blocks import block_tokens

    info = load("plan.json")
    for p, digest in info["blobs"].items():
        b = (Path("/sgl-workspace/sglang") / p).read_bytes()
        assert hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == digest, p
    ms, per = 6.0, 0.014
    mode = "prefill"
    os.environ["DCASE"] = case
    rep = case
    out = Path("results").resolve() / tag
    out.mkdir()
    (out / "prom").mkdir()
    cfg = {
        "platform": {
            "accelerator": {"name": "h200", "hbm_capacity_gb": 141},
            "disk_read_bandwidth_gb": 8,
            "disk_write_bandwidth_gb": 8,
            "memory_read_bandwidth_gb": 64,
            "memory_write_bandwidth_gb": 64,
            "num_device_per_node": 8,
        },
        "predictor": {
            "name": "linear",
            "base_ms": float(ms),
            "per_token_ms": float(per),
        },
        "scheduler": {"backend_name": "sglang", "ignore_cpu_overhead": True},
    }
    (out / "simulation.json").write_text(json.dumps(cfg))
    os.environ.update(
        WEKA_OUT=str(out),
        WEKA_MODE=mode,
        WEKA_REP=rep,
        SGLANG_SIMULATOR_CONFIG_PATH=str(out / "simulation.json"),
        SGLANG_SIMULATOR_OUTPUT_MODE="OFFLINE",
        SGLANG_SIMULATOR_OUTPUT_DIR=str(out),
        PROMETHEUS_MULTIPROC_DIR=str(out / "prom"),
    )
    import torch

    assert torch.cuda.device_count() == 0 and not torch.cuda.is_available()
    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils.network import get_free_port_below_ephemeral
    from sglang_simulator.dataset import GenericRequest, SimpleDataset
    from sglang_simulator.simulation.benchmark import BenchmarkConfig
    import sglang_simulator

    cli = (
        [
            "--model-path",
            "/work/model",
            "--host",
            "127.0.0.1",
            "--port",
            str(get_free_port_below_ephemeral()),
        ]
        + """
    --skip-tokenizer-init --disable-multimodal --language-model-only --device cpu --load-format dummy --tp-size 4 --ep-size 4
    --context-length 1048576 --max-total-tokens 4000000 --max-running-requests 64
    --chunked-prefill-size 32768 --max-prefill-tokens 65536 --page-size 256 --kv-cache-dtype fp8_e4m3
    --schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.0125
    --radix-eviction-policy lru --attention-backend dsv4 --disable-prefill-cuda-graph --disable-decode-cuda-graph
    --swa-full-tokens-ratio 0.063745 --mem-fraction-static 0.8 --enable-metrics --disaggregation-mode prefill --disaggregation-transfer-backend mooncake
    --disaggregation-bootstrap-port 18998""".split()
    )
    cli += ["--engram-config", '{"placement":"cpu"}']
    plan = info["cases"][case]
    ids = []
    for a in plan:
        x = [v for b in a["blocks"] for v in block_tokens(a["tree"], b)]
        assert (
            len(x) == a["n"]
            and hashlib.sha256(array.array("I", x)).hexdigest() == a["sha256"]
        )
        ids.append(x)
    start = time.monotonic()
    args = prepare_server_args(cli)
    runner = SGLangBenchmarkRunner(server_args=args, output_dir=str(out))
    try:
        # P only. The D side has radix caching disabled. Release successors from the native P completion callback plus an independent decode clock.
        keys = [a["key"] for a in plan]
        due = {a["key"]: a["start"] / 1e9 for a in plan}
        for step in range(1):
            runner.flush_cache()
            ordered = sorted(range(len(plan)), key=lambda i: due[keys[i]])
            reqs = [
                GenericRequest(
                    token_ids=ids[i].copy(),
                    input_length=len(ids[i]),
                    output_length=plan[i]["outputs"][0],
                    custom_params={"created_time": due[keys[i]]},
                    extra_args={
                        "rid": str(i),
                        "cache_salt": "weka-" + case,
                        "bootstrap_host": "127.0.0.1",
                        "bootstrap_port": 30500,
                        "bootstrap_room": 10000 * step + i + 1,
                    },
                )
                for i in ordered
            ]
            metrics = runner.benchmark(
                BenchmarkConfig(request_rate=10, ignore_request_timestamp=False),
                SimpleDataset(reqs=reqs),
            )
            stats = {keys[int(r["rid"])]: r for r in runner.get_request_stats()}
            assert len(stats) == metrics["completed"] == len(plan)
            ends = {
                a["key"]: float(stats[a["key"]]["last_event_time"])
                + 0.006 * (a["outputs"][0] - 1)
                for a in plan
            }
            update = {
                a["key"]: max(
                    [a["start"] / 1e9] + [ends[k] + lag / 1e9 for k, lag in a["wait"]]
                )
                for a in plan
            }
            hits = {k: stats[k]["final_device_hit_len"] for k in keys}
            due = {k: stats[k]["created_time"] for k in keys}
            diff = max(abs(update[k] - due[k]) for k in keys)
            print("ITER", step, diff, sum(hits.values()))
            if diff < 1e-6:
                break
            due = update
        else:
            raise ValueError("release clock has not converged")
        (out / "sealed.json").write_text(
            json.dumps(
                dict(
                    case=case,
                    cli=cli,
                    hits=hits,
                    due=due,
                    ends=ends,
                    step=step,
                    metrics=metrics,
                    hashes={
                        p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                        for p in [
                            "driver.py",
                            "plan.json",
                            "model/config.json",
                            "blocks.py",
                            str(out / "request.jsonl"),
                            str(out / "evictions.jsonl"),
                        ]
                    },
                ),
                default=str,
            )
        )
        print("SEALED", case)
    finally:
        runner.shutdown()


def install():
    from sglang_simulator.simulation.sglang import model_runner as mr
    from unittest.mock import patch
    import torch

    native = mr.build_meta_model

    def meta(config, device):
        from sglang.srt.layers import engram

        def host(self, num_embeddings, dim, layer_id, replication):
            assert device == "cpu" and torch.get_default_device().type == "meta"
            n = (
                num_embeddings
                if replication == engram.EngramReplication.PER_NODE
                else self.rows
            )
            raw = torch.empty(
                n * (self.row_bytes + dim // engram.FP8_BLOCK_SIZE),
                dtype=torch.uint8,
                device="meta",
            )
            weight, scale = engram._table_views(raw, n, dim, self.mxfp4)
            self.weight = torch.nn.Parameter(weight, requires_grad=False)
            self.scale = torch.nn.Parameter(scale, requires_grad=False)
            for p in (self.weight, self.scale):
                p.untyped_storage()._simulated_host_storage = True
            self._host_table_ptrs = (0, 0)
            print("ENGRAM_META_ONLY", layer_id, n, dim, flush=True)

        with patch.object(engram.EngramEmbedding, "_init_host_table", host):
            return native(config, device)

    mr.build_meta_model = meta
    from sglang_simulator.simulation.sglang import scheduler as sim

    plan = load("plan.json")["cases"][os.environ["DCASE"]]
    state = dict(pending={}, ends={}, active=False)

    def release():
        for i, row in enumerate(plan):
            if i not in state["pending"] or any(
                k not in state["ends"] for k, lag in row["wait"]
            ):
                continue
            req = state["pending"].pop(i)
            t = max(
                [row["start"] / 1e9]
                + [state["ends"][k] + lag / 1e9 for k, lag in row["wait"]]
            )
            args = req.sampling_params.custom_params["simulation"]
            args["created_time"] = t
            args.pop("created_time_ms", None)
            heapq.heappush(state["disp"].future_queue, (t, i, req))

    original = sim.ReqDispatcher.dispatch

    def dispatch(self):
        if self.offline_recv_all_requests and self.future_queue and not state["active"]:
            state.update(
                pending={int(x[2].rid): x[2] for x in self.future_queue},
                disp=self,
                active=True,
            )
            assert len(state["pending"]) == len(plan)
            self.future_queue.clear()
            release()
        return original(self)

    sim.ReqDispatcher.dispatch = dispatch
    hook = sim.C_SchedulerHook.hook

    def wrap(cls, target):
        hook(target)
        commit = target.process_batch_result
        init = target.get_new_batch_prefill

        def watch(self, *args, **kw):
            if not state.get("observed"):
                state["observed"] = True
                tr = self.tree_cache
                print(
                    "TREE", type(tr).__name__, type(tr.tree_core).__name__, flush=True
                )
                native_evict = tr._evict
                journal = open(
                    Path(os.environ["WEKA_OUT"]) / "evictions.jsonl", "x", buffering=1
                )

                def observe(*a, **k):
                    result = native_evict(*a, **k)
                    journal.write(
                        json.dumps(
                            dict(
                                t=sim.StateManager.get_global_clock(),
                                full=result.num_tokens_evicted,
                                window=result.window_num_tokens_evicted,
                                finished=len(state["ends"]),
                            )
                        )
                        + "\n"
                    )
                    return result

                tr._evict = observe
            return init(self, *args, **kw)

        target.get_new_batch_prefill = watch

        def finish(self, batch, result, *args, **kw):
            reqs = list(batch.reqs)
            rv = commit(self, batch, result, *args, **kw)
            if state["active"]:
                for r in reqs:
                    stats = sim.request_stats_manager.get_req_stats(r.rid)
                    if stats.gen_token_latencies:
                        row = plan[int(r.rid)]
                        state["ends"][row["key"]] = stats.last_event_time + 0.006 * (
                            row["outputs"][0] - 1
                        )
                release()
            return rv

        target.process_batch_result = finish

    sim.C_SchedulerHook.hook = classmethod(wrap)


if __name__ == "__mp_main__" and "WEKA_OUT" in os.environ:
    install()
if __name__ == "__main__":
    main(*sys.argv[1:])
