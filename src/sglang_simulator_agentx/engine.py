"""Finite two-slot approximation. Native SRT remains the detailed reference."""

from collections import defaultdict
from copy import copy
from heapq import heapify, heappop, heappush

from . import cost
from .cache import HYBRID, POLICIES, POOL_BYTES, Cache, Node
from .clock import Calendar
from .cost import (
    CHUNK,
    StopSampler,
    decode_reserve,
    output_limit,
)
from .schedule_policy import rank_lpm


class Engine:
    def __init__(
        self,
        turns,
        capacity,
        slots,
        sample,
        refresh,
        layout=HYBRID,
        schedule_policy="fcfs",
        overlap=False,
        initial_phase=2,
        time_predictor=cost,
        enable_priority_scheduling=True,
    ):
        self.cache = Cache(capacity - layout.sink_bytes, layout)
        self.schedule_policy = schedule_policy
        self.priority = enable_priority_scheduling
        self.calendar = Calendar(turns)
        self.slots = slots
        self.now = self.serial = 0
        self.arrivals = []
        self.queue = []
        self.active = {}
        self.paused = {}
        self.rows = {}
        # Stop samples are immutable and identical across policy forks.
        self.sample = sample
        self.time_predictor = time_predictor
        self.refresh = refresh
        self.prefill = None
        self.chunk_costs = {}
        self.batch = []
        self.blocked = False
        self.passes = initial_phase
        self.overlap = overlap
        self.inflight = []
        self.commits = []
        self.scan = 0
        self.watched_done = 0

    def fork(self):
        # Only active rows can still change. Prefix tuples, completed records
        # and immutable dependency lists are safe to share across policies.
        other = copy(self)
        other.rows = self.rows.copy()
        other.active = self.active.copy()
        other.paused = self.paused.copy()
        for k in self.active:
            other.rows[k] = self.rows[k].copy()
        other.queue = self.queue.copy()
        other.batch = self.batch.copy()
        if self.overlap:
            other.inflight = self.inflight.copy()
            other.commits = self.commits.copy()
        other.arrivals = self.arrivals.copy()
        other.cache = copy(self.cache)
        other.cache.states = self.cache.states.copy()
        other.cache.leaves = self.cache.leaves.copy()
        other.cache.active = self.cache.active.copy()
        other.cache.deferred = self.cache.deferred.copy()
        other.cache.nodes = {
            i: Node(
                n.parent,
                n.blocks,
                n.depth,
                n.last,
                n.priority,
                n.history,
                n.hits,
                n.state,
                n.children.copy(),
            )
            for i, n in self.cache.nodes.items()
        }
        other.calendar = copy(self.calendar)
        for name, container in vars(self.calendar).items():
            setattr(other.calendar, name, container.copy())
        return other

    def receive(self, turns, ingress):
        cal = self.calendar
        # While a batch runs, the scheduler can only see arrivals up to
        # its launch time. Completion timestamps still use the forward end.
        at = self.scan if self.overlap and self.active else self.now
        while cal.ready and cal.ready[0][0] <= at:
            sent, k = cal.pop()
            cal.notify(k, "sent", sent, turns)
            start = max(sent, self.serial)
            self.serial = start + ingress["submit_ns"]
            arrival = start + turns[k].size * ingress["wire_ns_per_token"]
            heappush(self.arrivals, (arrival, k))
        while self.arrivals and self.arrivals[0][0] <= at:
            ready, k = heappop(self.arrivals)
            heappush(self.queue, (-turns[k].priority if self.priority else 0, ready, k))

    def next_event(self):
        return min(
            (q[0][0] for q in (self.calendar.ready, self.arrivals) if q), default=None
        )

    def finish(self, key, turns, at=None):
        self.blocked = False
        if self.inflight:
            self.inflight = [it for it in self.inflight if it[0] != key]
        self.cache.finish(turns[key], self.rows[key]["out"])
        end = self.now if at is None else at
        self.rows[key]["end"] = end
        if "snapshot" in self.rows[key]:
            self.watched_done += 1
        self.calendar.notify(key, "end", end, turns)
        del self.active[key]

    def retract(self, turns):
        if len(self.active) <= 1:
            raise ValueError("Capacity below one live sequence")
        # SRT length policy drops the least advanced request, longer prompt first.
        k = min(reversed(self.active), key=lambda i: (self.active[i], -turns[i].size))
        row = self.rows.pop(k)
        row["replay_tokens"] = self.active.pop(k)
        row["retractions"] = row.get("retractions", 0) + 1
        self.paused[k] = row
        if self.inflight:
            self.inflight = [it for it in self.inflight if it[0] != k]
        self.cache.retract(k)
        heappush(self.queue, (-turns[k].priority if self.priority else 0, self.now, k))
        self.blocked = False

    def schedule(self, turns, profile, counters, watch):
        admit_at = self.scan if self.overlap and self.active else self.now
        ordered = None
        if self.queue and self.schedule_policy == "lpm":
            ordered = rank_lpm(self.queue, turns, self.cache)
        elif self.queue and self.refresh:
            if self.passes % 32 == 0:
                # As in SchedulePlanner, refresh the head last.
                for _, _, key in reversed(sorted(self.queue)[:128]):
                    self.cache.match(turns[key], probe=True)
            self.passes += 1

        chunk = space = self.cache.chunk_size
        if self.prefill:
            key, past = self.prefill
            row = self.rows[key]
            total = turns[key].size + row.get("replay_tokens", 0)
            end = self.cache.extend_end(
                past, space, total, row.get("resume_full", row["full"])
            )
            self.batch.append((key, past, end))
            space = space - self.cache.round_page(end - past) if end == total else 0
            self.prefill = None
        while space and self.queue and len(self.active) < self.slots:
            head = ordered.popleft() if ordered is not None else self.queue[0]
            _, ready, k = head
            t = turns[k]
            # Clip remaining public budgets. The stop draw is private to generation.
            replay = self.paused[k]["replay_tokens"] if k in self.paused else 0
            # PrefillAdder._prefill_charge includes one extra logical page.
            committed = chunk - space + profile.get("per_req_token_overhead", 0)
            reserve = committed
            # A first intermediate checkpoint can remain pinned across the
            # next extend even when the public generation limit is tiny.
            floor = 0
            if t.size + replay > space:
                floor = -(-self.cache.state_bytes // self.cache.kv_bytes)
            reserve += max(floor, min(CHUNK, output_limit(t, profile) - replay))
            for peer, emitted in self.active.items():
                headroom = min(CHUNK, output_limit(turns[peer], profile) - emitted)
                reserve += headroom if emitted else max(floor, headroom)
            if replay:
                admission = self.cache.admit(t, reserve, replay=replay)
            else:
                admission = self.cache.admit(t, reserve)
            if admission is None and profile.get("project_decode"):
                # Only near the capacity boundary can a cheaper estimate
                # change the decision. Neither stop draw is an input.
                peer, emitted = next(iter(self.active.items()))
                state = -(-self.cache.state_bytes // self.cache.kv_bytes)
                incoming = max(state, decode_reserve(profile, turns, t, replay))
                live = decode_reserve(
                    profile, turns, turns[peer], emitted, running=True
                )
                reserve = committed + incoming + max(live, 0 if emitted else floor)
                admission = self.cache.admit(t, reserve, replay=replay)
            if admission is None:
                self.blocked = True
                break
            full, hit = admission
            if ordered is None:
                heappop(self.queue)
            else:
                self.queue.remove(head)
                heapify(self.queue)
            if not self.rows:
                self.now += profile["ingress"]["cold_ms"] * 1000000
            self.active[k] = 0
            end = self.cache.extend_end(hit, space, t.size + replay, full)
            self.batch.append((k, hit, end))
            space = (
                space - self.cache.round_page(end - hit)
                if end == t.size + replay
                else 0
            )
            counters["requests"] += 1
            if replay:
                # Attribute hits to the first admission, never to recomputation.
                self.rows[k] = dict(
                    self.paused.pop(k),
                    resume_full=full,
                    resume_cached=hit,
                    resume_at=admit_at if self.overlap else self.now,
                )
                continue
            self.rows[k] = dict(
                key=k,
                inp=t.size,
                sent=self.calendar.fired[k, "sent"],
                ready=ready,
                admit=admit_at if self.overlap else self.now,
                full=full,
                cached=hit,
                out=self.sample(t),
                policy_shared=counters["policies"],
                decode_calls=0,
            )
            if k in watch:
                c = self.cache
                self.rows[k]["snapshot"] = dict(
                    peers=[other for other in self.active if other != k],
                    queue=len(self.queue),
                    reserve_bytes=c.active[k][1],
                    pending_bytes=max(c.used - c.capacity, 0),
                    candidates=sum(1 for _ in c.candidates()),
                    full_evictions=c.full_evictions,
                    state_evictions=c.state_evictions,
                )
        if self.batch:
            self.scan = self.now
            # A chunked continuation is checkpointed before finished prompts.
            last, _, end = self.batch[-1]
            if len(self.batch) > 1 and end < turns[last].size + self.rows[last].get(
                "replay_tokens", 0
            ):
                self.batch.reverse()
            for _, a, b in self.batch:
                if b - a == CHUNK:
                    if a not in self.chunk_costs:
                        self.chunk_costs[a] = self.time_predictor.prefill_ns(
                            profile, a, CHUNK
                        )
                    self.now += self.chunk_costs[a]
                else:
                    self.now += self.time_predictor.prefill_ns(profile, a, b - a)

    def _launch_extend(self, turns):
        # The next launch consumes temporary KV before the previous result
        # publishes its final prompt. Chunked continuations are visible now.
        self.commits, self.inflight = self.inflight, []
        for item in self.batch:
            k, past, end = item
            self.cache.charge(k, end - past)
            replay = self.rows[k].get("replay_tokens", 0)
            if end < turns[k].size + replay:
                self.prefill = k, end
                self.commits.append(item)
            else:
                self.active[k] = replay + 1
                self.inflight.append(item)
        self.batch.clear()

    def advance(self, turns, profile, stepwise, counters, watch, policy=None):
        if self.overlap and self.batch:
            self._launch_extend(turns)
            return
        work = self.commits if self.overlap else self.batch
        if work:
            key, past, end = work[0]
            if past is None:
                work.pop(0)
                self.finish(key, turns, end)
                return
            # With overlap, the launch has already charged all the temporary KV.
            width = 0 if self.overlap else self.cache.round_page(end - past)
            if len(self.batch) == 2:
                _, a, b = self.batch[1]
                width += self.cache.round_page(b - a)
            t, row = turns[key], self.rows[key]
            # A single prompt can fit without a published intermediate state.
            track = past < t.size + row.get("replay_tokens", 0) and (
                end >= t.size or t.size <= self.cache.track_limit
            )
            checkpoint = track and end - past >= self.cache.checkpoint_grid
            branch = row.get("resume_full", row["full"])
            if checkpoint and self.cache.defer_chunks:
                depth = self.cache.checkpoint_depth(t, past, end, branch)
                checkpoint = not self.cache.defers_checkpoint(past, depth, branch)
            while not self.cache.reserve_chunk(width, checkpoint):
                if policy is None:
                    return
                self.cache.reclaim(policy)
            work.pop(0)
            if self.overlap:
                self.cache.charge(key, past - end)
            if past < t.size + row.get("replay_tokens", 0):
                if not track:
                    self.cache.dropped = True
                self.cache.checkpoint(t, past, end, branch)
            if self.overlap:
                return
            replay = row.get("replay_tokens", 0)
            if end < t.size + replay:
                self.prefill = key, end
            else:
                self.active[key] = replay + 1
            return

        finished = [k for k, n in self.active.items() if n and n >= self.rows[k]["out"]]
        if self.overlap and len(finished) == 1:
            if self._pipeline_result(finished[0], turns, profile, counters, watch):
                return
        for k in finished:
            self.finish(k, turns)
        if len(self.rows) == len(turns) and not self.active:
            return
        self.receive(turns, profile["ingress"])
        if self.prefill or (
            self.queue and not self.blocked and len(self.active) < self.slots
        ):
            self.schedule(turns, profile, counters, watch)
            if self.batch:
                return

        event = self.next_event()
        if not self.active:
            if event is None:
                raise RuntimeError("Blocked graph")
            self.now = event
            return
        contexts = [turns[k].size + emitted - 1 for k, emitted in self.active.items()]
        dt = self.time_predictor.decode_ns(profile, contexts)
        steps = 1
        if not stepwise and not self.inflight:
            # Only jump through a constant batch and a constant cost bucket.
            steps = min(
                min(self.rows[k]["out"] - n for k, n in self.active.items()),
                min(CHUNK - n % CHUNK for n in contexts),
            )
            if event is not None:
                until = (event - self.now + dt - 1) // dt
                steps = min(steps, max(1, until + self.overlap))
        cache = self.cache
        batch = len(contexts)
        if cache.lazy:
            steps = min(steps, *(cache.track - n % cache.track for n in contexts))
        upper = (sum(contexts) + batch * (steps + cache.page_size - 1)) * cache.kv_bytes
        upper += batch * (cache.work_bytes + cache.state_bytes)
        if upper > cache.capacity:
            steps = min(steps, cache.decode_budget(batch))
            if steps <= 0:
                self.retract(turns)
                return
        self._decode(self.active, dt, steps, counters)

    def _pipeline_result(self, key, turns, profile, counters, watch):
        # Launch one batch before processing the preceding result. A pending
        # release still holds its state and KV, even with a one-token reply.
        ended = self.now
        if len(self.active) < self.slots:
            self.receive(turns, profile["ingress"])
            if not self.blocked and self.queue:
                self.schedule(turns, profile, counters, watch)
            if not self.batch:
                return False
        elif len(self.active) == 2:
            peer = next(k for k in self.active if k != key)
            if not self.active[peer] or self.cache.decode_budget(1) < 1:
                return False
        else:
            return False
        self.inflight = [r for r in self.inflight if r[0] != key]
        self.inflight.append((key, None, ended))
        if not self.batch:
            ctx = turns[peer].size + self.active[peer] - 1
            self._decode(
                (peer,), self.time_predictor.decode_ns(profile, [ctx]), 1, counters
            )
        return True

    def _decode(self, keys, dt, steps, counters):
        counters["calls"] += 1
        counters["steps"] += steps
        self.now += steps * dt
        self.scan = self.now - dt
        if self.inflight:
            self.commits, self.inflight = self.inflight, []
        if self.cache.lazy:
            boundaries = []
            for k in keys:
                depth = self.rows[k]["inp"] + self.active[k] + steps - 1
                if depth % self.cache.track == 0:
                    boundaries.append((k, depth))
            if boundaries:
                self.cache.track_decode(boundaries)
        for k in keys:
            self.rows[k]["decode_calls"] += 1
            self.active[k] += steps
            self.cache.charge(k, steps)


def simulate(
    turns,
    profile,
    capacity=POOL_BYTES,
    policies=POLICIES,
    seed=32027,
    slots=2,
    stepwise=False,
    share=True,
    watch=frozenset(),
    stop_after_watch=False,
    layout=HYBRID,
    schedule_policy="fcfs",
    *,
    stop_sampler=StopSampler,
    time_predictor=cost,
):
    """Reuse a trajectory until a policy actually selects a different victim."""
    if schedule_policy not in ("fcfs", "lpm"):
        raise ValueError("Expected FCFS or LPM")
    phase = profile.get("initial_phase", 2)
    overlap = profile.get("overlap", False)
    if type(phase) is not int or phase < 0 or type(overlap) is not bool:
        raise ValueError("Invalid initial scan phase or overlap setting")
    if profile.get("max_new_tokens", 32768) < 1:
        raise ValueError("Invalid public generation cap")
    if "context_length" in profile and any(
        output_limit(t, profile) < 1 for t in turns.values()
    ):
        raise ValueError("Prompt exceeds context length")
    if profile.get("length_bucket", 65536) < 1:
        raise ValueError("Invalid length bucket")
    if stop_after_watch and (not watch or not watch.issubset(turns)):
        raise ValueError("Early stop requires a nonempty subset of request keys")
    if slots not in (1, 2) or seed not in range(32027, 32035):
        raise ValueError("Supported slots 1–2 and seeds 32027–32034")
    if (
        not policies
        or len(set(policies)) != len(policies)
        or not set(policies) <= set(POLICIES)
    ):
        raise ValueError("Unknown or duplicate eviction policy")
    counters = dict(requests=0, calls=0, steps=0, forks=0)
    # The LRU planner alone periodically refreshes waiting prefixes.
    groups = [(p,) for p in policies]
    if share:
        groups = [tuple(p for p in policies if p != "lru")]
        if "lru" in policies:
            groups.append(("lru",))
    sample = stop_sampler(profile, turns, seed)
    # Custom predictors need not share the built-in decode buckets.
    stepwise |= time_predictor is not cost
    pending = [
        (
            Engine(
                turns,
                capacity,
                slots,
                sample,
                group == ("lru",),
                layout,
                schedule_policy,
                overlap,
                phase,
                time_predictor,
                profile.get("enable_priority_scheduling", True),
            ),
            group,
        )
        for group in groups
        if group
    ]
    results = {}
    while pending:
        eng, group = pending.pop()
        while True:
            # Finished rows are immutable. Retain all interference up to the
            # last watched completion on this branch, including non-watched work.
            if stop_after_watch and eng.watched_done == len(watch):
                for p in group:
                    results[p] = [r for k, r in eng.rows.items() if k in watch]
                break
            cache = eng.cache
            if cache.over_capacity():
                if len(group) == 1 and not stepwise:
                    cache.reclaim(group[0])
                    continue
                victims = defaultdict(list)
                for p in group:
                    victims[cache.victim(p)].append(p)
                for index, (victim, subset) in enumerate(victims.items()):
                    if index == 0:
                        first, group = victim, subset
                    else:
                        # Completed rows are immutable. Cache nodes and in-flight
                        # requests must be private after the first disagreement.
                        other = eng.fork()
                        other.cache.evict(victim)
                        pending.append((other, subset))
                        counters["forks"] += 1
                cache.evict(first)
                continue
            if len(eng.rows) == len(turns) and not eng.active:
                for p in group:
                    results[p] = list(eng.rows.values())
                break
            counters["policies"] = len(group)
            policy = group[0] if len(group) == 1 and not stepwise else None
            eng.advance(turns, profile, stepwise, counters, watch, policy)
    counters.pop("policies")
    return results, counters
