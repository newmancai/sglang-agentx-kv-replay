"""Attach read-only probes in a private M-revision scheduler worker."""

import json
import os
from pathlib import Path


def attach(scheduler):
    select = scheduler.get_new_batch_prefill
    run = scheduler.run_batch
    process = scheduler.process_batch_result
    log = None

    def emit(event, **data):
        log.write(json.dumps(dict(event=event, **data)) + "\n")

    def prefill(self, *args, **kwargs):
        nonlocal log
        if log is None:
            tree = self.tree_cache
            core = tree.tree_core
            log = (Path(os.environ["P04_OUT"]) / "events.jsonl").open("x", buffering=1)
            emit(
                "runtime",
                core=type(core).__name__,
                page=self.page_size,
                tokens=self.max_total_num_tokens,
                pool=type(self.token_to_kv_pool_allocator).__name__,
            )
            if type(core).__name__ != "RustUnifiedTreeCore":
                raise RuntimeError("Rust TreeCore required, refusing fallback")
            watch_tree(tree, emit)
            watch_pages(self.token_to_kv_pool_allocator, emit)
        return select(self, *args, **kwargs)

    def launch(self, batch, *args, **kwargs):
        emit(
            "batch",
            keys=[r.rid for r in batch.reqs],
            mode=batch.forward_mode.name,
            hits=[r.cached_tokens for r in batch.reqs],
            slots=batch.out_cache_loc.tolist(),
            track=batch.mamba_track_seqlens_cpu,
        )
        return run(self, batch, *args, **kwargs)

    def commit(self, batch, result, *args, **kwargs):
        keys = [r.rid for r in batch.reqs]
        value = process(self, batch, result, *args, **kwargs)
        c = self.tree_cache.tree_core
        emit(
            "commit",
            keys=keys,
            full=[c.full_evictable_size(), c.full_protected_size()],
            state=[c.mamba_evictable_size(), c.mamba_protected_size()],
        )
        return value

    scheduler.get_new_batch_prefill = prefill
    scheduler.run_batch = launch
    scheduler.process_batch_result = commit


def watch_pages(allocator, emit):
    release = allocator._release_page_ids

    def record(*ids):
        groups = [x.tolist() for x in ids if x.numel()]
        release(*ids)
        if groups:
            emit("release", pages=groups)

    allocator._release_page_ids = record


def watch_tree(cache, emit):
    core = cache.tree_core
    match = cache.match_prefix

    def lookup(params):
        result = match(params)
        src = (
            params.req.kv.mamba_cow_src_index
            if params.cow_mamba and params.req is not None
            else None
        )
        emit(
            "match",
            key=getattr(params.req, "rid", None),
            length=len(params.key),
            full=result.full_kv_hit_length,
            restored=result.device_prefix_len,
            branch=result.mamba_branching_seqlen,
            cow=params.cow_mamba,
            source=None if src is None else int(src),
        )
        return result

    cache.match_prefix = lookup
    fill = core._fill_evict_result

    def drained(binding, result):
        value = fill(binding, result)
        freed = {
            component.name: [t.reshape(-1).tolist() for t in tensors]
            for component, tensors in value.device_frees.items()
            if tensors
        }
        if freed:
            emit("evict", order=list(freed), freed=freed)
        return value

    core._fill_evict_result = drained


def install(cpu):
    if not cpu:
        from sglang.srt.managers.scheduler import Scheduler

        attach(Scheduler)
        return

    from sglang_simulator.simulation.sglang.scheduler import C_SchedulerHook

    original = C_SchedulerHook.hook

    def hook(cls, target):
        original(target)
        attach(target)

    C_SchedulerHook.hook = classmethod(hook)
