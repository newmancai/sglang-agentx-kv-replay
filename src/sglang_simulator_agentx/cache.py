"""Sparse prompt radix with a unified pool or separate KV and state limits."""

from dataclasses import dataclass, field

from . import srt
from .cost import CHUNK
from .trace import BLOCK

POLICIES = ("lru", "slru", "tlru", "priority")
KV_BYTES = 12288
GDN_BYTES = 19537920
POOL_BYTES = 4041818112
# KVStoragePlan.sink_bytes reserves unit zero shared by all bands.
SINK_BYTES = max(KV_BYTES, GDN_BYTES)
# One live recurrent state plus the two tracking buffers of this SRT profile.
WORK_BYTES = 3 * GDN_BYTES
TRACK = 256


@dataclass(frozen=True, slots=True)
class CacheLayout:
    """Physical pool units. A zero state size selects full attention."""

    kv_bytes: int = KV_BYTES
    state_bytes: int = GDN_BYTES
    sink_bytes: int = SINK_BYTES
    track: int = TRACK
    checkpoint_grid: int = BLOCK
    hybrid_cache_checkpoints_level: int = 3
    page_size: int = 1
    chunked_prefill_size: int = CHUNK
    max_mamba_cache_size: int | None = None
    mamba_max_states_per_path: int | None = None
    protect_stateless_fork: bool = False
    tracking_slots: int = 2
    lazy_tracking: bool = False
    protected_threshold: int = 2
    threshold: int = 6144
    next_prompt_estimate: int = 1024

    def __post_init__(self):
        if self.kv_bytes <= 0 or min(self.state_bytes, self.sink_bytes) < 0:
            raise ValueError("Invalid cache sizes")
        if self.track <= 0 or self.track % BLOCK:
            raise ValueError("Tracking interval must align with cache blocks")
        grid = self.checkpoint_grid
        if grid <= 0 or grid % BLOCK or self.track % grid:
            raise ValueError("Invalid prefill checkpoint grid")
        if self.chunked_prefill_size < grid or self.chunked_prefill_size % grid:
            raise ValueError("Chunk size must align with the checkpoint grid")
        if self.hybrid_cache_checkpoints_level not in (2, 3):
            raise ValueError("Expected hybrid checkpoint level 2 or 3")
        if (
            self.page_size <= 0
            or grid % self.page_size
            or (BLOCK % self.page_size and self.page_size % BLOCK)
        ):
            raise ValueError("KV pages must align with blocks and checkpoints")
        if self.tracking_slots not in (1, 2):
            raise ValueError("Expected extra-buffer tracking")
        if self.lazy_tracking and (
            self.tracking_slots != 1 or self.max_mamba_cache_size is None
        ):
            raise ValueError(
                "Lazy tracking requires a separate state pool and one initial slot"
            )
        if self.max_mamba_cache_size is not None and (
            not self.state_bytes or self.max_mamba_cache_size <= self.tracking_slots
        ):
            raise ValueError("Insufficient separate state slots")
        if srt.mamba_path_state_cap_of(self) < -1:
            raise ValueError("Invalid path cap")


HYBRID = CacheLayout()


@dataclass(slots=True)
class Node:
    parent: int
    blocks: tuple
    depth: int
    last: int
    priority: int
    history: int
    hits: int = 0
    state: bool = True
    children: dict = field(default_factory=dict)


@dataclass(slots=True)
class _EvictionNode:
    """SRT counts edge tokens, including on partially shared Weka blocks."""

    last_access_time: int
    priority: int
    hit_count: int
    _tlru_history_len: int
    _tlru_cached_prefix_len: int
    key: range


def _strategies(layout):
    return dict(
        lru=srt.LRUStrategy(),
        priority=srt.PriorityStrategy(),
        slru=srt.SLRUStrategy(layout.protected_threshold),
        tlru=srt.TLRUStrategy(layout.threshold, layout.next_prompt_estimate),
    )


def rank(node, policy, parent_depth, strategies=_strategies(HYBRID)):
    view = _EvictionNode(
        node.last,
        node.priority,
        node.hits,
        node.history,
        node.depth,
        range(parent_depth, node.depth),
    )
    if policy not in strategies:
        raise ValueError(policy)
    value = strategies[policy].get_priority(view)
    if policy == "tlru":
        # Keep the simulator's public 0/1 tiers for SRT's -1/0 ordering.
        return value[0] + 1, value[1]
    return (0, value) if policy == "lru" else value


class Cache:
    def __init__(self, capacity, layout=HYBRID):
        self.kv_bytes = layout.kv_bytes
        self.hybrid = bool(layout.state_bytes)
        self.state_limit = layout.max_mamba_cache_size
        # A split state never consumes the KV budget.
        self.state_bytes = layout.state_bytes if self.state_limit is None else 0
        self.work_slots = 1 + layout.tracking_slots
        self.lazy = layout.lazy_tracking
        self.work_bytes = self.work_slots * self.state_bytes
        self.chunk_size = layout.chunked_prefill_size
        self.path_cap = srt.mamba_path_state_cap_of(layout)
        self.protect_fork = layout.protect_stateless_fork
        self.strategies = _strategies(layout)
        self.track = layout.track
        self.checkpoint_grid = layout.checkpoint_grid
        self.page_size = layout.page_size
        self.defer_chunks = self.hybrid and layout.hybrid_cache_checkpoints_level == 2
        self.capacity = capacity
        self.track_limit = (
            capacity - self.work_bytes - self.state_bytes
        ) // self.kv_bytes
        self.nodes = {0: Node(-1, (), 0, 0, 0, 0, state=False)}
        self.used = self.seq = self.clock = 0
        self.active = {}
        self.states = {}  # Ordered by last consumption, oldest first.
        self.leaves = set()
        self.full_evictions = self.state_evictions = 0
        self.pending = 0
        self.leased = False
        self.need_state = False
        self.dropped = False
        self.deferred = {}

    def _add(self, node):
        self.seq += 1
        self.nodes[self.seq] = node
        self.nodes[node.parent].children[node.blocks[0]] = self.seq
        self.leaves.discard(node.parent)
        if not node.children:
            self.leaves.add(self.seq)
        if not self.hybrid:
            node.state = False
        if node.state:
            self.states[self.seq] = None
        return self.seq

    def _touch(self, index):
        if not self.hybrid:
            return
        self.states.pop(index, None)
        self.states[index] = None

    def _split(self, child, depth, unit=BLOCK):
        node = self.nodes[child]
        self.clock += 1
        node.last = self.clock
        base = self.nodes[node.parent].depth // unit
        suffix = node.blocks[depth // unit - base :]
        mid = self._add(
            Node(
                node.parent,
                node.blocks[: -(-depth // unit) - base],
                depth,
                self.clock,
                node.priority,
                node.history,
                node.hits,
                False,
                {suffix[0]: child},
            )
        )
        node.parent, node.blocks = mid, suffix
        return mid

    def _unit(self, turn):
        return max(self.page_size, 1 if turn.input_ids is not None else BLOCK)

    def _blocks(self, turn, pos, limit):
        # Explicit histories have token-sized edges. Weka's compact IDs
        # describe whole blocks. Never guess a token inside an unknown block.
        explicit = turn.input_ids is not None
        data = turn.input_ids if explicit else turn.blocks
        step = self._unit(turn) // (1 if explicit else BLOCK)
        if step == 1:
            values = data[pos:limit]
        else:
            # A radix edge must distinguish pages sharing only their first block.
            values = tuple(
                data[i : i + step]
                for i in range(pos * step, min(limit * step, len(data)), step)
            )
        if not pos and values:
            values = ((turn.tree, explicit, values[0]),) + values[1:]
        # Both reference drivers use greedy decoding. A short final tuple
        # preserves the known part of a mixed page. An opaque suffix can
        # deduplicate only after the identical prompt, never with known input.
        return values + (None,) * (limit - pos - len(values))

    def _follow(self, turn, parent, end):
        # Adjacent page-1 edges may overlap one block without sharing its KV.
        unit = self._unit(turn)
        pos = parent.depth // unit
        key = self._blocks(turn, pos, pos + 1)[0]
        child = parent.children.get(key)
        if child is None:
            return None
        node = self.nodes[child]
        depth = min(node.depth, end)
        blocks = self._blocks(turn, pos, -(-depth // unit))
        if node.blocks[: len(blocks)] != blocks:
            i = next(i for i, v in enumerate(blocks) if v != node.blocks[i])
            depth = (pos + i) * unit
        return self._split(child, depth, unit) if depth < node.depth else child

    def match(self, turn, *, probe=False, replay=0):
        stop = turn.size + replay - (not probe)
        if turn.input_ids is not None:
            stop = min(stop, turn.size)
        stop -= stop % self.page_size
        cursor = joint = 0
        while self.nodes[cursor].depth < stop:
            nxt = self._follow(turn, self.nodes[cursor], stop)
            if nxt is None:
                break
            cursor = nxt
            if not self.hybrid or self.nodes[nxt].state:
                joint = nxt
        if joint:
            self._touch(joint)
            self.clock += 1
            i = joint
            while i:
                self.nodes[i].last = self.clock
                i = self.nodes[i].parent
        return self.nodes[cursor].depth, joint

    def admit(self, turn, reserve_tokens=0, *, replay=0):
        # Replaying generated tokens permits reuse of the entire prompt.
        full, joint = self.match(turn, replay=replay)
        hit = self.nodes[joint].depth
        # Admission considers the complete extend, allocation is chunked.
        # SRT leases the request buffers at admission. Checkpoints are optional.
        reserve = (
            self.round_page(turn.size + replay - hit + reserve_tokens) * self.kv_bytes
        )
        reserve += self.work_bytes
        # Counting each path in full bounds pinned KV from above. Visit the
        # union only if a shared prefix could change the admission decision.
        pinned = {i for i, _ in self.active.values()} | {joint}
        pinned.discard(0)
        reserve += (
            sum(self._allocated(size) for _, size in self.active.values())
            + len(pinned) * self.state_bytes
        )
        tokens = sum(self.nodes[i].depth for i in pinned)
        if len(pinned) > 1 and reserve + tokens * self.kv_bytes > self.capacity:
            tokens = sum(self._span(i) for i in self._locked(joint))
        slots = (len(self.active) + 1) * self.work_slots + len(pinned)
        if reserve + tokens * self.kv_bytes > self.capacity or (
            self.state_limit is not None and slots > self.state_limit
        ):
            if self.active:
                return None
            if (
                self.round_page(turn.size + replay) * self.kv_bytes + self.work_bytes
                > self.capacity
            ):
                raise ValueError(f"{turn.key}: capacity below single prompt")
            joint = hit = 0
        self.need_state = True
        i = joint
        while i:
            node = self.nodes[i]
            node.hits += 1
            node.priority = max(node.priority, turn.priority)
            i = node.parent
        self.active[turn.key] = joint, self.work_bytes
        self.used += self.work_bytes
        return full, hit

    def round_page(self, tokens):
        return -(-tokens // self.page_size) * self.page_size

    def _allocated(self, size):
        if self.page_size == 1:
            return size
        private = (size - self.work_bytes) // self.kv_bytes
        return self.work_bytes + self.round_page(private) * self.kv_bytes

    def charge(self, key, tokens):
        """Account for private KV until it is published or released."""
        i, size = self.active[key]
        delta = tokens * self.kv_bytes
        self.active[key] = i, size + delta
        self.used += self._allocated(size + delta) - self._allocated(size)
        self.need_state = False

    def extend_end(self, past, limit, total, branch):
        """Mirror PrefillPlan.preferred_cut on the last available state grid."""
        grid = self.checkpoint_grid
        branch = srt.branching_checkpoint_depth(branch, past, grid)
        if (
            self.hybrid
            and branch is not None
            and branch <= total - grid
            and total - past - limit < grid
            and (branch - past) % grid == 0
        ):
            return branch
        if total - past > limit:
            limit -= limit % self.page_size
        return min(past + limit, total)

    def checkpoint_depth(self, turn, past, end, branch):
        # The grid starts at the extend prefix, including after a retraction.
        if not self.hybrid:
            return end - end % self.page_size
        grid = self.checkpoint_grid
        if end <= turn.size - grid:
            target = srt.branching_checkpoint_depth(branch, past, grid)
            cut = srt.branch_checkpoint(past, target, end, grid)
            if cut is not None:
                return cut
        return srt.prefill_checkpoint_boundary(past, end - past, grid) or past

    def defers_checkpoint(self, past, depth, branch):
        return self.defer_chunks and depth != srt.branching_checkpoint_depth(
            branch, past, self.checkpoint_grid
        )

    def checkpoint(self, turn, past, end, branch):
        grid = self.checkpoint_grid
        depth = self.checkpoint_depth(turn, past, end, branch)
        # SRT level 2 only publishes a running checkpoint at a known branch.
        # Other chunks remain private until the final tracked state is donated.
        defer = self.defers_checkpoint(past, depth, branch)
        # With overlap the next decode can already have tracked a later boundary.
        if depth > past and self.deferred.get(turn.key, 0) <= depth:
            if self.dropped or defer or depth != end:
                self.deferred[turn.key] = depth
            else:
                self.deferred.pop(turn.key, None)
        if self.dropped or defer:
            self.dropped = False
            self.charge(turn.key, end - past)
            return
        # Before the final chunk, a branch replaces the tail checkpoint.
        # The unpublished suffix stays live across the next allocation.
        protected = self.nodes[self.active[turn.key][0]].depth
        if depth <= past:
            if self.hybrid and protected % grid:
                self.deferred.setdefault(turn.key, protected)
            self.charge(turn.key, end - past)
            return
        self.charge(turn.key, (end - depth) - (past - protected))
        self.publish(turn, depth)

    def _span(self, i):
        node = self.nodes[i]
        return node.depth - self.nodes[node.parent].depth

    def _locked(self, extra=0):
        locked = set()
        for i in [extra, *(idx for idx, _ in self.active.values())]:
            while i and i not in locked:
                locked.add(i)
                i = self.nodes[i].parent
        return locked

    def decode_budget(self, batch):
        """Steps before pinned data alone would exhaust the pool."""
        pins = {i for i, _ in self.active.values() if i}
        fixed = sum(w for _, w in self.active.values()) + len(pins) * self.state_bytes
        path = sum(self._span(i) for i in self._locked())
        free = (self.capacity - fixed) // self.kv_bytes - path
        if self.page_size == 1:
            return free // batch
        # Each tail spends its existing slack before allocating a new page.
        slack = sorted(
            (self._allocated(w) - w) // self.kv_bytes for _, w in self.active.values()
        )
        pages = (free - sum(slack)) // self.page_size
        rounds, extra = divmod(pages, batch)
        return rounds * self.page_size + slack[extra]

    def retract(self, key):
        # Keep published checkpoints and release the private decode tail.
        self.deferred.pop(key, None)
        i, size = self.active.pop(key)
        self._release_path(i, touch=False)
        self.used -= self._allocated(size)

    def reserve_chunk(self, size, checkpoint=True):
        """Acquire temporary KV, then a state, before deduplicating the KV.

        Either charge can trigger a different eviction walk. A fork must
        resume after the charge that caused it, without double accounting.
        """
        if self.dropped:
            return True
        kv = self.round_page(size) * self.kv_bytes
        if not self.pending:
            self.need_state = False
            self.used += kv
            self.pending = kv
            if self.used > self.capacity:
                return False
        if self.pending == kv and checkpoint and self.hybrid:
            self.need_state = True
            self.used += self.state_bytes
            self.pending += self.state_bytes
            self.leased = self.state_limit is not None
            if self.over_capacity():
                return False
        self.used -= self.pending
        self.pending = 0
        self.leased = False
        return True

    def publish(self, turn, end):
        """Publish a completed prefill chunk and transfer the state lock."""
        cursor, work = self.active[turn.key]
        if end <= self.nodes[cursor].depth:
            return
        self.clock += 1
        self.need_state = False
        while self.nodes[cursor].depth < end:
            parent = self.nodes[cursor]
            nxt = self._follow(turn, parent, end)
            if nxt is None:
                unit = self._unit(turn)
                blocks = self._blocks(turn, parent.depth // unit, -(-end // unit))
                nxt = self._add(
                    Node(cursor, blocks, end, self.clock, turn.priority, end, hits=1)
                )
                self.used += (end - parent.depth) * self.kv_bytes + self.state_bytes
                self.need_state = True
            else:
                node = self.nodes[nxt]
                node.hits += 1
                if self.hybrid and not node.state and node.depth == end:
                    self.need_state = True
                    node.state = True
                    self.used += self.state_bytes
                node.last = self.clock
                node.priority = max(node.priority, turn.priority)
            cursor = nxt
        self._touch(cursor)
        if self.hybrid and self.need_state and self.path_cap >= 0:
            # The request still locks the matched prefix during insertion.
            self._evict_excess_path_states(cursor)
        self.active[turn.key] = cursor, work
        self.need_state &= self.used - self.capacity <= self.state_bytes

    def _evict_excess_path_states(self, tail):
        # Soft cap, shallowest eligible state first. Retain KV on the path.
        pinned = {i for i, _ in self.active.values()}
        holders = []
        protects_fork = False
        i = tail
        while i:
            node = self.nodes[i]
            if node.state:
                holders.append((i, protects_fork))
                protects_fork = False
            elif self.protect_fork and len(node.children) > 1:
                protects_fork = True
            i = node.parent
        excess = len(holders) - self.path_cap
        for i, protects_fork in reversed(holders):
            if excess <= 0 or i == tail:
                break
            if (
                i not in pinned
                and len(self.nodes[i].children) == 1
                and not protects_fork
            ):
                self.evict(i)
                excess -= 1

    def track_decode(self, boundaries):
        """A lazy batch borrows one extra position per simultaneous write."""
        available = (
            self.state_limit - self.work_slots * len(self.active) - len(self.states)
        )
        if available < len(boundaries):
            pinned = {i for i, _ in self.active.values()}
            while available < len(boundaries):
                victim = next((i for i in self.states if i not in pinned), None)
                if victim is None:
                    break
                self.evict(victim)
                available += 1
        # Failed allocations keep the previous checkpoint. The old position
        # of a successful write becomes free on completion of this batch.
        for key, depth in boundaries[:available]:
            self.deferred[key] = depth

    def finish(self, turn, generated=0):
        node_id, work = self.active[turn.key]
        interval = self.track if self.hybrid else self.page_size
        alignment = self.checkpoint_grid if self.hybrid else self.page_size
        limit = turn.size // alignment * alignment
        depth = (turn.size + max(0, generated - 1)) // interval * interval
        if self.lazy:
            # A one-token finish donates its final prefill directly. Only a
            # successful track_decode can advance past the prompt in lazy mode.
            depth = limit
        tracked = self.deferred.pop(turn.key, None)
        if self.defer_chunks:
            tracked = max(tracked or 0, limit, depth)
        if tracked is not None:
            # No tracking slot at prefill. Donate the live state as a single
            # edge at release, without inventing an intermediate checkpoint.
            end = max(tracked, depth) if depth > turn.size else tracked
            self.publish(turn, end)
            node_id, work = self.active[turn.key]
        while tracked is None and self.nodes[node_id].depth < limit:
            self.publish(turn, min(limit, self.nodes[node_id].depth + self.chunk_size))
            node_id, work = self.active[turn.key]
        if depth > max(turn.size, self.nodes[node_id].depth):
            self.publish(turn, depth)
            node_id, work = self.active[turn.key]
        elif node_id:
            self._touch(node_id)
        self.active.pop(turn.key)
        self.used -= self._allocated(work)
        self.clock += 1
        self._release_path(node_id, touch=True)
        self.need_state = False
        return node_id

    def _release_path(self, i, *, touch):
        # TLRU can defer ancestor updates only while the path is locked.
        depth = self.nodes[i].depth
        while i:
            node = self.nodes[i]
            node.history = max(node.history, depth)
            if touch:
                node.last = self.clock
            i = node.parent

    def candidates(self):
        # Every locked ancestor has a child. An active leaf is itself pinned.
        pinned = {i for i, _ in self.active.values()}
        return (
            i
            for i, n in self.nodes.items()
            if i and i not in pinned and (n.state or not n.children)
        )

    def _priority(self, i, policy):
        node = self.nodes[i]
        return (*rank(node, policy, self.nodes[node.parent].depth, self.strategies), i)

    def state_pressure(self):
        return self.state_limit is not None and (
            len(self.states) + len(self.active) * self.work_slots + self.leased
            > self.state_limit
        )

    def over_capacity(self):
        return self.used > self.capacity or self.state_pressure()

    def victim(self, policy):
        # A Full demand walks policy-ranked leaves. A state demand walks
        # checkpoint recency, including unlocked states on internal nodes.
        pinned = {i for i, _ in self.active.values()}
        order = (
            (self.need_state, not self.need_state)
            if self.state_limit is None
            else (self.state_pressure(),)
        )
        for state in order:
            if state:
                for i in self.states:
                    if i not in pinned:
                        return i
            else:
                choices = self.leaves - pinned
                if len(choices) == 1:
                    return next(iter(choices))
                if choices:
                    return min(choices, key=lambda i: self._priority(i, policy))
        if self.leased or (self.need_state and self.pending):
            return None
        raise RuntimeError("No reclaimable KV or state")

    def reclaim(self, policy):
        while self.over_capacity():
            self.evict(self.victim(policy))

    def evict(self, i):
        if i is None:
            self.used -= self.pending
            self.pending = 0
            self.leased = False
            self.dropped = True
            return
        node = self.nodes[i]
        if node.state:
            node.state = False
            del self.states[i]
            self.used -= self.state_bytes
            self.state_evictions += 1
        if not node.children:
            self.used -= self._span(i) * self.kv_bytes
            self.leaves.remove(i)
            parent = self.nodes[node.parent]
            del parent.children[node.blocks[0]]
            if node.parent and not parent.children:
                self.leaves.add(node.parent)
            del self.nodes[i]
            self.full_evictions += 1
