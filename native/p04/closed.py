"""OFFLINE AgentX replay: release on sent/end and sample private stop tokens."""

import argparse
import asyncio
import hashlib
import json
import os
import socket
import time
from array import array
from pathlib import Path
from types import SimpleNamespace

NS = 10**9


def validate(plan):
    from dag_clock import Calendar

    if plan.keys() - {"idx", "root", "trace", "rows"}:
        raise ValueError("Only public graph metadata is accepted")
    rows = plan["rows"]
    if [k for k, row in rows.items() if not row["edges"]] != [plan["root"]]:
        raise ValueError("Expected one reachable root")
    if rows[plan["root"]]["floor"] != 0:
        raise ValueError("Use times relative to the root")
    for key, row in plan["rows"].items():
        if set(row) != {"seq", "floor", "delay", "edges", "session", "inp"}:
            raise ValueError(f"Unsupported or private fields in {key}")
        if min(row["floor"], row["delay"]) < 0 or row["inp"] < 1:
            raise ValueError(key)
        for parent, event, lag, _ in row["edges"]:
            if parent not in plan["rows"] or event not in ("sent", "end") or lag < 0:
                raise ValueError((key, parent))
    return Calendar([plan])


def control():
    def turn(seq, n, session, *edges):
        return {
            "seq": seq,
            "floor": 0,
            "delay": 0,
            "session": session,
            "inp": n,
            "edges": list(edges),
        }

    rows = {
        "a": turn(0, 512, "root"),
        "b": turn(0, 3072, "worker", ["a", "sent", 0, "spawn"]),
        "c": turn(
            1, 576, "root", ["a", "end", 10000000, "same"], ["b", "end", 0, "join"]
        ),
    }
    ids = {"a": [1700] * 512, "b": [1701] * 3072, "c": [1700] * 512 + [1702] * 64}
    return {"idx": 0, "root": "a", "rows": rows}, ids.__getitem__


def load_tree(folder, index):
    plan = json.loads((folder / f"plan{index}.json").read_text())
    validate(plan)
    if plan["idx"] != index:
        raise ValueError("Wrong replay tree")
    if plan["trace"] == "explicit":
        parts = json.loads((folder / f"parts{index}.json").read_text())
        history = []

        def append(k):
            # This input delta can include the previous recorded reply.
            history.extend(parts[k])
            return history.copy()

        return plan, append

    from codec import Codec, trace_seed

    blocks = json.loads((folder / f"blocks{index}.json").read_text())
    codec = Codec()
    tree = plan["trace"]

    def expand(k):
        return codec.request_ids(tree, trace_seed(tree), blocks[k])

    return plan, expand


class Loop:
    def __init__(self, dispatcher, out):
        plan = json.loads((out / "plan.json").read_text())
        self.cal = validate(plan)
        self.disp = dispatcher
        self.root = f"{plan['idx']}/{plan['root']}"
        self.channel = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.channel.settimeout(30)
        self.channel.connect(str(out / "ready.sock"))
        # The full graph is known. Only real requests due now enter SRT.
        dispatcher.offline_recv_all_requests = True
        self.log = (out / "flow.jsonl").open("x", buffering=1)
        self.budget = int(os.environ["P04_LIMIT"])
        self.stop_id = int(os.environ["P04_EOS"])
        self.predicted = {}
        self.seeds = {}
        self.visible = {}
        self.tries = {}
        self.profile = None
        self.control = os.getenv("P04_CONTROL")
        self.ignore_eos = os.environ["P04_IGNORE"] == "1"
        self.start = None

    def write(self, kind, **data):
        self.log.write(json.dumps({"event": kind, **data}) + "\n")

    def fill(self):
        queue = self.disp.future_queue
        queue.clear()
        if self.cal.heap:
            when, rank, _ = self.cal.heap[0]
            queue.append((when / NS, rank, None))
        elif len(self.cal.sent) == len(self.cal.done) < len(self.cal.nodes):
            raise RuntimeError("Unreachable requests")

    def release(self, now, received, poll):
        due_now = {}
        while self.cal.heap and self.cal.heap[0][0] <= now:
            k = self.cal.heap[0][2]
            due_now[k] = self.cal.dispatch(k)
            if k != self.root:
                self.channel.send(k.encode())
        if not due_now:
            return received
        # Hold the virtual clock at the same boundary until every peer arrives.
        ready = {}
        other = []
        deadline = time.monotonic() + 30
        while True:
            for req in received:
                if type(req).__name__ != "TokenizedGenerateReqInput":
                    other.append(req)
                elif req.rid not in due_now or req.rid in ready:
                    raise ValueError(f"Unexpected request {req.rid}")
                else:
                    ready[req.rid] = req
            if len(ready) == len(due_now):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(due_now.keys() - ready.keys())
            time.sleep(0.001)
            received = poll()
        for k, (due, gate) in due_now.items():
            req = ready[k]
            params = req.sampling_params
            if (
                params.ignore_eos != self.ignore_eos
                or params.max_new_tokens != self.budget
            ):
                raise RuntimeError("Changed stopping contract")
            params.custom_params["simulation"]["created_time"] = due / NS
            digest = hashlib.sha256(array("I", req.input_ids)).digest()
            self.seeds[k] = int.from_bytes(digest[:4], "little")
            self.visible[k] = self.cal.nodes[k]
            self.write(
                "sent",
                key=k,
                due=due,
                entered=now,
                gate=gate,
                limit=params.max_new_tokens,
                size=len(req.input_ids),
                digest=digest.hex(),
            )
        self.fill()
        return other + [ready[k] for k in due_now]

    def choose(self, k):
        if self.control:
            return {
                "0/a": int(self.control),
                "0/b": int(os.environ["P04_PEER"]),
                "0/c": 4,
            }[k]
        from sglang_simulator_weka.history import sample

        if self.profile is None:
            self.profile = json.loads(Path(os.environ["P04_PROFILE"]).read_text())
        return sample(
            self.profile, k, self.visible, int(os.environ["P04_SEED"]), self.cal.done
        )

    def token(self, k, seq):
        pos = seq - self.cal.nodes[k]["inp"] + 1
        if pos <= 0 or k in self.cal.done:
            return 1
        if k not in self.predicted:
            self.predicted[k] = self.choose(k)
        if not self.ignore_eos and pos > self.predicted[k]:
            self.write("redundant", key=k, pos=pos)
            return 1
        stop = not self.ignore_eos and pos == self.predicted[k]
        value = self.stop_id if stop else 32000 + (self.seeds[k] + pos * 7919) % 90000
        if self.control or stop or pos == 1:
            self.write("sample", key=k, pos=pos, token=value)
        return value

    def finish(self, req, at, stats):
        k = req.rid
        if k in self.cal.done:
            # An already launched step can retire after EOS. Keep its forward
            # cost, but do not count a second response for the finished row.
            item = stats.get_req_stats(k)
            item.last_event_time = self.cal.done[k] / NS
            del item.gen_token_latencies[item.output_length :]
            return
        if not req.finished():
            return
        n = len(req.output_ids)
        if n != (
            self.budget if self.ignore_eos else min(self.budget, self.predicted[k])
        ):
            raise ValueError((k, n, self.predicted[k], req.finished_reason))
        stats.get_req_stats(k).output_length = n
        self.cal.complete(k, at)
        self.write(
            "end",
            key=k,
            at=at,
            outputs=n,
            predicted=self.predicted[k],
            reason=type(req.finished_reason).__name__,
            hit=req.cached_tokens,
        )
        self.fill()


def install(out):
    from sglang_simulator.simulation.sglang import scheduler as sim
    from sglang_simulator.simulation.sglang.model_runner import C_ModelRunnerHook

    loop = None
    receiver_hook = sim.C_SchedulerRequestReceiver.hook
    model_hook = C_ModelRunnerHook.hook
    scheduler_hook = sim.C_SchedulerHook.hook

    def now():
        return round(sim.StateManager.get_global_clock() * NS)

    def receiver(cls, target):
        recv = target.recv_requests

        def due(self, *args, **kwargs):
            nonlocal loop

            def poll():
                return recv(self, *args, **kwargs)

            items = poll()
            if loop is None:
                if not any(
                    type(r).__name__ == "TokenizedGenerateReqInput" for r in items
                ):
                    return items
                loop = Loop(cls.REQ_DISPATCHER, out)
            return loop.release(now(), items, poll)

        target.recv_requests = due
        receiver_hook(target)

    def model(cls, target):
        model_hook(target)
        original = target.sample

        def sample(self, logits, batch, *args, **kwargs):
            result = original(self, logits, batch, *args, **kwargs)
            if loop is None:
                return result
            lengths = batch.seq_lens_cpu.tolist()
            for i, (k, seq) in enumerate(zip(batch.rids, lengths, strict=True)):
                result[i] = loop.token(k, seq)
            return result

        target.sample = sample

    def scheduler(cls, target):
        scheduler_hook(target)
        run = target.run_batch
        process = target.process_batch_result

        def launch(self, batch, *args, **kwargs):
            if loop is not None:
                core = self.tree_cache.tree_core
                if type(core).__name__ != "RustUnifiedTreeCore":
                    raise RuntimeError("Expected Rust TreeCore")
                if loop.start is None:
                    loop.start = now()
                    loop.write(
                        "runtime",
                        core=type(core).__name__,
                        page=self.page_size,
                        tokens=self.max_total_num_tokens,
                    )
                for req in batch.reqs:
                    if req.sampling_params.max_new_tokens != loop.budget:
                        raise RuntimeError("Private length reached SRT")
                    if req.retraction_count > loop.tries.get(req.rid, 0):
                        loop.tries[req.rid] = req.retraction_count
                        loop.write(
                            "resume",
                            key=req.rid,
                            at=now(),
                            attempt=req.retraction_count,
                            committed=len(req.output_ids),
                        )
                if loop.control or batch.forward_mode.is_extend():
                    loop.write(
                        "launch",
                        at=now(),
                        keys=[r.rid for r in batch.reqs],
                        mode=batch.forward_mode.name,
                        budget=[r.sampling_params.max_new_tokens for r in batch.reqs],
                        inputs=batch.seq_lens_cpu.tolist(),
                        cached=[r.cached_tokens for r in batch.reqs],
                        full=[core.full_evictable_size(), core.full_protected_size()],
                        state=[
                            core.mamba_evictable_size(),
                            core.mamba_protected_size(),
                        ],
                    )
            return run(self, batch, *args, **kwargs)

        def commit(self, batch, result, *args, **kwargs):
            reqs = tuple(batch.reqs)
            ret = process(self, batch, result, *args, **kwargs)
            if loop is not None:
                for r in reqs:
                    loop.finish(r, now(), sim.request_stats_manager)
            return ret

        target.run_batch = launch
        target.process_batch_result = commit

    sim.C_SchedulerRequestReceiver.hook = classmethod(receiver)
    sim.C_SchedulerHook.hook = classmethod(scheduler)
    C_ModelRunnerHook.hook = classmethod(model)


def run(opts):
    from check_runner import config
    from pair import arguments

    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or os.getenv("SGLANG_USE_CPU_ENGINE") != "1"
    ):
        raise RuntimeError("CPU worker required")
    out = opts.out.resolve()
    out.mkdir()
    if opts.control:
        os.environ["P04_CONTROL"] = str(opts.control)
        plan, ids = control()
    else:
        os.environ.pop("P04_CONTROL", None)
        plan, ids = load_tree(opts.inputs, opts.tree)
    cal = validate(plan)
    (out / "plan.json").write_text(json.dumps(plan))
    cfg = config(out / "unused")
    cfg["predictor"] = {"name": "linear", "base_ms": 5}
    (out / "simulation.json").write_text(json.dumps(cfg))
    model = json.loads((opts.model / "config.json").read_text())
    eos = model.get("text_config", model)["eos_token_id"]
    os.environ.update(
        P04_IGNORE=str(int(opts.ignore_eos)),
        P04_PEER=str(opts.peer),
        P04_FLOW=str(out),
        P04_EOS=str(eos),
        P04_LIMIT=str(opts.limit),
        P04_SEED=str(opts.seed),
        SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="rust",
        P04_MODE="cpu",
        SGLANG_SIMULATOR_CONFIG_PATH=str(out / "simulation.json"),
        SGLANG_SIMULATOR_OUTPUT_MODE="OFFLINE",
        SGLANG_SIMULATOR_OUTPUT_DIR=str(out),
    )
    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner
    from sglang_simulator.dataset import SimpleDataset
    from sglang_simulator.simulation.benchmark import BenchmarkConfig

    data = []
    for key, node in cal.nodes.items():
        data.append(
            # A pending turn has no fabricated input. Materialize it at the
            # Engine boundary, before SRT sees or validates this request.
            SimpleNamespace(
                prompt=None,
                token_ids=None,
                input_length=node["inp"],
                output_length=opts.limit,
                custom_params={"created_time": 0.0},
                extra_args={"rid": key},
            )
        )
    context, chunk = (4096, 2048) if opts.control else (262144, 4096)
    args = arguments(opts.model, 16, 41, context=context, chunk=chunk)
    runner = SGLangBenchmarkRunner(server_args=args, output_dir=str(out))
    generate = runner.engine.async_generate
    gates = {k: asyncio.Event() for k in cal.nodes}
    gates[f"{plan['idx']}/{plan['root']}"].set()
    channel = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    path = out / "ready.sock"
    channel.bind(str(path))
    runner.engine.loop.add_reader(
        channel, lambda: gates[channel.recv(4096).decode()].set()
    )

    async def allow_stop(*a, sampling_params, **kw):
        key = kw["rid"]
        await gates[key].wait()
        x = ids(key.split("/", 1)[1])
        if len(x) != cal.nodes[key]["inp"]:
            raise ValueError(key)
        kw["input_ids"] = x
        if not opts.ignore_eos:
            sampling_params.update(ignore_eos=False, stop_token_ids=[eos])
        return await generate(*a, sampling_params=sampling_params, **kw)

    runner.engine.async_generate = allow_stop
    try:
        metrics = runner.benchmark(
            BenchmarkConfig(request_rate=10, ignore_request_timestamp=False),
            SimpleDataset(reqs=data),
        )
        if metrics["completed"] != len(data):
            raise RuntimeError("Incomplete replay")
    finally:
        runner.engine.loop.remove_reader(channel)
        channel.close()
        path.unlink(missing_ok=True)
        runner.shutdown()


if __name__ == "__mp_main__" and "P04_FLOW" in os.environ:
    install(Path(os.environ["P04_FLOW"]))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--control", type=int, choices=(1, 32, 512))
    p.add_argument("--peer", type=int, choices=(1, 16), default=1)
    mode.add_argument("--inputs", type=Path)
    p.add_argument("--tree", type=int, default=62)
    p.add_argument("--seed", type=int, choices=range(32027, 32035), default=32027)
    p.add_argument("--limit", type=int, default=512)
    p.add_argument("--ignore-eos", action="store_true")
    opts = p.parse_args()
    if opts.limit < 1:
        p.error("The public token budget must be positive")
    run(opts)
