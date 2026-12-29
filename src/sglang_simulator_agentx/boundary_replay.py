"""Low-frequency SRT execution audit. Never used to generate blind predictions."""

from collections import Counter
from itertools import groupby

from .cache import KV_BYTES, POLICIES, POOL_BYTES, SINK_BYTES, Cache
from .cost import CHUNK
from .trace import BLOCK

ACTIONS = {"queue", "defer", "admit", "requeue", "retract", "release", "drain"}


def steps(stream, active, extending):
    """Rebuild constant-decode spans from native request boundaries only."""
    prior = ()
    last = 0
    for stop, it in groupby(stream, key=lambda e: e[0]):
        markers = list(it)
        if (
            type(stop) is not int
            or stop < last
            or any(t not in ACTIONS for _, t, _ in markers)
        ):
            raise ValueError("Invalid request boundary stream")
        if stop == 0:
            yield stop, markers
            continue
        while last < stop:
            step = last + 1
            rows = markers if step == stop else []
            if extending:
                prior = ()
                launch = [(step, "extend", tuple(extending))]
                extending.clear()
            else:
                released = {k for _, t, k in rows if t == "release"}
                released.difference_update(k for _, t, k in rows if t == "retract")
                batch = tuple(k for k in active if k not in released) or tuple(active)
                launch = [(step, "decode", batch)] if batch and batch != prior else []
                prior = batch
            if not launch and not rows:
                last = stop - 1
                continue
            yield step, launch + rows
            last = step


class Ledger(Cache):
    def __init__(self, capacity):
        super().__init__(capacity - SINK_BYTES)
        self.frees = []
        self.records = []
        self.step = 0

    def evict(self, i):
        if i is not None:
            n = self.nodes[i]
            if not n.children:
                self.frees.append((self.step, "FULL", i, n.depth, self._span(i)))
            if n.state:
                self.frees.append((self.step, "MAMBA", i, n.depth, 1))
        super().evict(i)

    def log(self, step, kind, *args):
        self.records.append((step, kind, *args))


def simulate_order(
    turns, stream, policy, *, phase=2, capacity=POOL_BYTES, decision=None
):
    """Replay measured admissions. The capture and policy must describe the same run."""
    if policy not in POLICIES or phase < 0:
        raise ValueError("Invalid policy or initial phase")
    c = Ledger(capacity)
    waiting, branch, done = {}, {}, {}
    replay, decoded = Counter(), Counter()
    decode, final = (), []
    last = 0

    def advance(start, count):
        # The allocator runs before the launch counter increments. Jump
        # to the first step that would force a free, then recompute room.
        while count > 0 and decode:
            room = (c.capacity - c.used) // (KV_BYTES * len(decode))
            n = min(count, room + 1)
            for k in decode:
                c.charge(k, n)
                decoded[k] += n
            c.step = start + n - 1
            c.reclaim(policy)
            count -= n
            start += n

    def publish(k, width):
        t = turns[k]
        while width >= BLOCK and not c.reserve_chunk(0):
            c.reclaim(policy)
        start, end = done[k], done[k] + width
        dropped = c.dropped
        c.charge(k, -width)
        c.checkpoint(t, start, end, branch[k])
        done[k] = end
        if width < BLOCK:
            return
        idx = c.active[k][0]
        c.log(step, "drop" if dropped else "state", k, c.nodes[idx].depth, idx)

    retry = None
    upcoming = []
    for step, rows in steps(stream, c.active, upcoming):
        kind, keys = rows[0][1:]
        launch = kind in ("extend", "decode")
        advance(last, step - last - launch)
        last = step
        c.step = step
        chunk = []
        if launch:
            c.log(step, "launch", kind, keys)
            decode = keys if kind == "decode" else ()
            new = []
            if decode:
                advance(step - 1, 1)
            else:
                space = CHUNK
                for k in keys:
                    past = done[k]
                    total = turns[k].size + replay[k]
                    end = c.extend_end(past, space, total, branch[k])
                    n = end - past
                    c.log(step, "width", k, past, n)
                    c.charge(k, n)
                    (new if end == total else chunk).append((k, n))
                    space -= n
                c.step = step - 1
                c.reclaim(policy)
            c.step = step
            private = sum(w for _, w in c.active.values())
            tree = c.used - private - len(c.states) * c.state_bytes
            c.log(
                step,
                "pool",
                (c.capacity - c.used) // KV_BYTES,
                tree // KV_BYTES,
                len(c.states),
            )
            returned = {key for _, t, key in rows if t == "release"}
            for k, w in final:
                if k not in returned:
                    publish(k, w)
            final = new

        retracted = {k for _, t, k in rows if t == "retract"}
        choice = False
        for _, t, k in rows:
            if t in ("queue", "requeue"):
                waiting[k] = -turns[k].priority
            elif t in ("drain", "release"):
                decode = tuple(i for i in decode if i != k)
                # A one-token reply can drain its own prefill before another
                # forward. The release below owns the last state in that case.
                if final:
                    final = [pair for pair in final if pair[0] != k]
                if k in retracted:
                    replay[k] = decoded[k]
                    c.log(step, "retract", k, replay[k])
                    c.retract(k)
                else:
                    count = decoded[k] + 1
                    idx = c.finish(turns[k], count)
                    c.log(step, "state", k, c.nodes[idx].depth, idx)
                    c.log(step, "release", k, count)
                    c.reclaim(policy)
            elif t in ("admit", "defer"):
                choice = True

        # The overlapping launch returns the previous batch before this
        # step's chunked continuation becomes visible to the next scan.
        for k, w in chunk:
            publish(k, w)
            upcoming.append(k)

        if (
            policy == "lru"
            and waiting
            and (chunk or choice or (kind == "extend" and len(c.active) < 2))
        ):
            if phase % 32 == 0:
                heads = sorted(waiting, key=waiting.get)[:128]
                c.log(step, "refresh", phase, tuple(heads))
                for k in reversed(heads):
                    c.match(turns[k], probe=True)
            phase += 1

        # Consecutive deferrals of the same head share one boundary.
        # A continued prefill can free a leaf before the next prefix match.
        if retry is not None and kind == "extend" and not choice and len(c.active) < 2:
            c.match(turns[retry], replay=replay[retry])
        retry = None
        for _, t, k in rows:
            if decision and t in ("admit", "defer"):
                decision(c, step, k, t, decoded, replay, upcoming, done)
            if t == "defer":
                retry = k
                c.match(turns[k], replay=replay[k])
            elif t == "admit":
                waiting.pop(k)
                upcoming.append(k)
                a = c.admit(turns[k], replay=replay[k])
                if a is None:
                    raise ValueError(f"Blocked at {step} {k}")
                branch[k], done[k] = a
                c.log(step, "admit", k, *a)
                c.reclaim(policy)
    completed = [r[2] for r in c.records if r[1] == "release"]
    if (
        c.active
        or waiting
        or len(completed) != len(turns)
        or set(completed) != turns.keys()
    ):
        raise ValueError("Incomplete or mismatched capture")
    return c
