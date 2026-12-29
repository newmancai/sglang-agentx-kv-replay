"""Request-only SRT observer for a dedicated synthetic work stream."""

import json
import os
import weakref


class BoundaryRecorder:
    def __init__(self, path):
        self.path = path
        self.stream = None
        self.deferred = None

    def write(self, event, rid):
        step = self.scheduler().forward_ct - self.origin
        self.stream.write(
            json.dumps([step, event, rid[3:]], separators=(",", ":")) + "\n"
        )

    def queue(self, scheduler, req, is_retracted=False):
        if not req.rid.startswith("wk-"):
            return
        if self.stream is None:
            self.scheduler = weakref.ref(scheduler)
            self.origin = scheduler.forward_ct
            self.stream = open(self.path, "x", buffering=65536)
            phase = scheduler.schedule_planner._waiting_prefix_refresh_calls
            self.stream.write(json.dumps([0, "phase", phase]) + "\n")
        self.write("requeue" if is_retracted else "queue", req.rid)

    def admit(self, result, adder, req, *args, **kwargs):
        if req.rid.startswith("wk-"):
            if result.admitted or self.deferred != req.rid:
                self.write("admit" if result.admitted else "defer", req.rid)
            self.deferred = None if result.admitted else req.rid

    def release(self, cache, req, **kwargs):
        if req.rid.startswith("wk-"):
            scheduler = self.scheduler()
            # SRT reuses the running batch object. Its forward_iter can
            # advance after this request has already been filtered out.
            current = scheduler.cur_batch_for_debug
            batch = current if current is not None else scheduler.last_batch
            drain = (
                batch is not None
                and batch.forward_iter == scheduler.forward_ct
                and batch.forward_mode.is_decode()
                and (current is None or any(r.rid == req.rid for r in batch.reqs))
            )
            self.write("drain" if drain else "release", req.rid)
            self.stream.flush()

    def retract(self, req):
        if req.rid.startswith("wk-"):
            self.write("retract", req.rid)


def register(recorder_type=BoundaryRecorder):
    path = os.getenv("WEKA_BOUNDARIES")
    if not path:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    recorder = recorder_type(path)
    before, after = HookType.BEFORE, HookType.AFTER
    for target, fn, when in (
        ("managers.scheduler.Scheduler._add_request_to_queue", recorder.queue, before),
        (
            "managers.scheduler_components.prefill_admission.PrefillAdder.add_one_req",
            recorder.admit,
            after,
        ),
        (
            "mem_cache.unified_radix_cache.UnifiedRadixCache.on_release",
            recorder.release,
            before,
        ),
        ("managers.req.Req.reset_for_retract", recorder.retract, before),
    ):
        HookRegistry.register("sglang.srt." + target, fn, when, required=True)
