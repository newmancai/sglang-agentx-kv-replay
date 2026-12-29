"""Reduce a legacy detailed SRT trace to a boundary-only command stream."""

SINGLE = {"queue", "requeue", "admit", "release", "retract", "defer"}


def commands(events):
    """Strip timing, token counts, pool, checkpoint, refresh and victim events."""
    # Project archived launches to one overlap bit at release. A live observer
    # can compare last_batch.forward_iter with Scheduler.forward_ct instead.
    last = set()
    for step, _, kind, *x in events:
        if kind in ("decode", "extend"):
            last = {r[0] for r in x[0]} if kind == "decode" else set()
        if kind in SINGLE:
            if kind == "release" and x[0] in last:
                kind = "drain"
            yield step, kind, x[0]
