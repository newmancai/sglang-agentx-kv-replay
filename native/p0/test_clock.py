"""Exercise the Simulator idle branch with real SRT in-flight bookkeeping."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sglang_simulator.simulation.sglang import scheduler as sim
from sglang_simulator.simulation.sglang.sgl_kernel_hook import install_load_utils_stub

install_load_utils_stub()

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.inflight_steps import (
    InflightStep,
    InflightSteps,
)


@pytest.mark.parametrize(
    "pending,waiting,running,expected",
    [
        (False, False, False, 10.000001),
        (True, False, True, 0.0),
        (True, False, False, 0.0),
        (True, True, False, 0.0),
    ],
)
def test_idle_advance(pending, waiting, running, expected):
    class EmptySelection(Scheduler):
        def get_new_batch_prefill(self):
            return None

    sim.C_SchedulerHook.hook(EmptySelection)
    worker = object.__new__(EmptySelection)
    worker.inflight_steps = InflightSteps()
    if pending:
        worker.inflight_steps.push(InflightStep(batch=None, result=None))
    worker.waiting_queue = [object()] if waiting else []
    worker.running_batch = SimpleNamespace(reqs=[object()] if running else [])
    worker.disagg_decode_prealloc_queue = None
    worker.disagg_decode_transfer_queue = None
    dispatcher = sim.C_SchedulerHook.REQ_DISPATCHER
    sim.StateManager.reset()
    try:
        with (
            patch.object(sim, "is_pp_rank_zero", return_value=True),
            patch.object(dispatcher, "future_queue", [(10.0, 0, None)]),
        ):
            worker.get_new_batch_prefill()
            assert sim.StateManager.get_global_clock() == pytest.approx(
                expected, abs=1e-9
            )
    finally:
        sim.StateManager.reset()
