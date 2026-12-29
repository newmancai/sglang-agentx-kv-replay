"""Read-only probes for small synthetic fixtures in the scheduler worker."""

import json
import os
from pathlib import Path


def attach():
    from sglang_simulator.simulation.sglang.scheduler import (
        C_SchedulerHook,
        StateManager,
        _extract_simulation_timing,
    )

    original = C_SchedulerHook.hook
    now = StateManager.get_global_clock
    output = Path(os.environ["SGLANG_SIMULATOR_OUTPUT_DIR"]) / "events.jsonl"

    def hook(cls, target):
        original(target)
        run_batch = target.run_batch
        process = target.process_batch_result
        prefill = target.get_new_batch_prefill
        log = None

        def emit(event, **data):
            log.write(json.dumps(dict(event=event, t=now(), **data)) + "\n")

        def launch(self, batch, *args, **kwargs):
            nonlocal log
            if log is None:
                from sglang.srt.runtime_context import get_schedule

                log = output.open("x", buffering=1)
                tree = self.tree_cache
                pool = self.req_to_token_pool
                emit(
                    "runtime",
                    tree=type(tree).__name__,
                    backend=type(tree.tree_core).__name__,
                    allocator=type(self.token_to_kv_pool_allocator).__name__,
                    tokens=self.max_total_num_tokens,
                    page=self.page_size,
                    state_limit=get_schedule().max_mamba_cache_size,
                    pool=type(pool).__name__,
                    overlap=get_schedule().launches_before_result,
                    cpu_count=len(os.sched_getaffinity(0)),
                    has_result_queue=hasattr(self, "result_queue"),
                )
                if os.getenv("P0_TRACE") == "fork":
                    watch_path(tree.tree_core, emit)
                elif os.getenv("P0_TRACE") == "pressure":
                    watch_evictions(tree.tree_core, emit)
            rids = [r.rid for r in batch.reqs]
            if os.getenv("P0_TRACE") == "pages":
                emit(
                    "pages",
                    keys=rids,
                    loc=batch.out_cache_loc.tolist(),
                    available=self.token_to_kv_pool_allocator.available_size(),
                )
            result = run_batch(self, batch, *args, **kwargs)
            timing = _extract_simulation_timing(result)
            emit(
                "launch",
                keys=rids,
                ready=timing.ready_at,
                pending=self._pending_results(False),
            )
            return result

        def retire(self, batch, result, *args, **kwargs):
            start = now()
            reqs = tuple(batch.reqs)
            ret = process(self, batch, result, *args, **kwargs)
            emit(
                "commit",
                start=start,
                keys=[r.rid for r in reqs],
                outputs=[len(r.output_ids) for r in reqs],
                finished=[r.finished() for r in reqs],
            )
            return ret

        def select(self, *args, **kwargs):
            start = now()
            plan = prefill(self, *args, **kwargs)
            if log is not None and (start != now() or self.inflight_steps):
                emit(
                    "select",
                    start=start,
                    pending=self._pending_results(False),
                    running=len(plan.running_batch.reqs),
                    admitted=plan.batch_to_run is not None,
                )
            return plan

        target.run_batch = launch
        target.process_batch_result = retire
        target.get_new_batch_prefill = select
        if os.getenv("P0_TRACE") == "early":
            early = target.should_process_last_batch_early

            def decide(self, batch):
                result = early(self, batch)
                if batch is not None:
                    emit("early", extend=batch.forward_mode.is_extend(), taken=result)
                return result

            target.should_process_last_batch_early = decide

    C_SchedulerHook.hook = classmethod(hook)


def watch_path(core, emit):
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    evict = core.evict_excess_path_states

    def inspect(tail_node_id, *args, **kwargs):
        path = []
        node = core.node_by_id(tail_node_id)
        while node is not core.root_node:
            path.append(node)
            node = node.parent
        path.reverse()

        def compact():
            return [
                [len(n.key), len(n.children), c.value is not None, c.lock_ref]
                for n in path
                for c in [n.component_data[ComponentType.MAMBA]]
            ]

        before = compact()
        result = evict(tail_node_id, *args, **kwargs)
        emit("trim", before=before, after=compact())
        return result

    core.evict_excess_path_states = inspect


def watch_evictions(core, emit):
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    def watch(component, name):
        evict = component.evict_component

        def record(node, *args, **kwargs):
            freed, host = evict(node, *args, **kwargs)
            if freed:
                emit("free", component=name, node=node.id, units=freed)
            return freed, host

        component.evict_component = record

    watch(core.components_by_type[ComponentType.FULL], "FULL")
    watch(core.components_by_type[ComponentType.MAMBA], "MAMBA")
