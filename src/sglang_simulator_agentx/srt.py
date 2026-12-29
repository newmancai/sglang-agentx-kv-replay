"""Selected pure SGLang SRT rules for CPU use. See NOTICE for provenance."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple, Union

TreeNode = Any


def prefill_checkpoint_boundary(
    prefix_len: int, extend_len: int, checkpoint_grid: int
) -> Optional[int]:
    """Window retirement needs a full checkpoint interval past the prefix."""
    if extend_len < checkpoint_grid:
        return None
    return prefix_len + extend_len // checkpoint_grid * checkpoint_grid


def branch_checkpoint(
    prefix_len: int,
    branching_seqlen: Optional[int],
    track_seqlen: int,
    cache_chunk_size: int,
) -> Optional[int]:
    """A branch can replace the tail only on the prefix-relative state grid."""
    if branching_seqlen is None:
        return None
    if (
        prefix_len < branching_seqlen < track_seqlen
        and (branching_seqlen - prefix_len) % cache_chunk_size == 0
    ):
        return branching_seqlen
    return None


def branching_checkpoint_depth(
    full_kv_hit_length: int, mamba_boundary_len: int, checkpoint_grid: int
) -> Optional[int]:
    """The branch checkpoint depth: the last ``checkpoint_grid`` multiple
    within the full-KV hit, when past ``mamba_boundary_len``; else None."""
    aligned = full_kv_hit_length // checkpoint_grid * checkpoint_grid
    return aligned if aligned > mamba_boundary_len else None


def get_mamba_tracking_slots(
    *, extra_buffer: bool, overlap: bool, lazy: bool = False
) -> int:
    """Tracking slots allocated initially; lazy mode defers the second slot."""
    if not extra_buffer:
        return 0
    if lazy:
        # A lazy boundary needs a second logical position even though it
        # takes only one physical slot at admission. Only overlap provides it.
        if not overlap:
            raise ValueError(
                "extra_buffer_lazy requires overlap scheduling. "
                "Use extra_buffer without overlap."
            )
        return 1
    return 2 if overlap else 1


def mamba_path_state_cap_of(cfg: Any) -> int:
    """The per-path Mamba state cap the tree enforces."""
    if cfg.mamba_max_states_per_path is not None:
        return cfg.mamba_max_states_per_path
    return 1 if cfg.hybrid_cache_checkpoints_level < 3 else -1


class EvictionStrategy(ABC):
    @abstractmethod
    def get_priority(self, node: TreeNode) -> Union[float, Tuple]:
        pass


class LRUStrategy(EvictionStrategy):
    def get_priority(self, node: TreeNode) -> float:
        return node.last_access_time


class PriorityStrategy(EvictionStrategy):
    """Priority-aware eviction: lower priority values evicted first, then LRU within same priority."""

    def get_priority(self, node: TreeNode) -> Tuple[int, float]:
        # Return (priority, last_access_time) so lower priority nodes are evicted first
        return (node.priority, node.last_access_time)


class SLRUStrategy(EvictionStrategy):
    def __init__(self, protected_threshold: int = 2):
        self.protected_threshold = protected_threshold

    def get_priority(self, node: TreeNode) -> Tuple[int, float]:
        # Priority Logic:
        # Smaller value = Evicted earlier.
        #
        # Segment 0 (Probationary): hit_count < threshold
        # Segment 1 (Protected): hit_count >= threshold
        #
        # Tuple comparison: (segment, last_access_time)
        # Nodes in segment 0 will always be evicted before segment 1.
        # Inside the same segment, older nodes (smaller time) are evicted first.

        is_protected = 1 if node.hit_count >= self.protected_threshold else 0
        return (is_protected, node.last_access_time)


class TLRUStrategy(EvictionStrategy):
    """Tail-Optimized LRU (Zhang et al., arXiv:2510.15152).

    A conversation with history length L whose next prompt is expected to add
    Q_hat tokens only has to keep L + Q_hat - threshold tokens cached to hold its
    next prefill under the TTFT budget; tokens past that budget cannot improve
    tail latency and are "TEL-safe", i.e. free to evict. Such nodes are reported
    as infinitely old, which is the implementation the paper suggests: the
    existing eviction driver then drains them before anything else (the paper's
    phase 1) and continues in plain recency order once they run out (phase 2),
    so neither eviction loop needs to know about T-LRU.

    threshold and next_prompt_estimate are token counts, whereas the paper states
    both in blocks; multiply the paper's values by page_size to convert.
    """

    def __init__(self, threshold: int = 0, next_prompt_estimate: int = 0):
        self.threshold = threshold
        self.next_prompt_estimate = next_prompt_estimate

    def get_priority(self, node: TreeNode) -> Tuple[int, float]:
        # node._tlru_history_len is the branch's high-water depth, i.e. the
        # paper's L, and deliberately does not shrink when the tail is trimmed.
        # Deriving L from what is still resident instead would leave the
        # shortened conversation over budget on the next pass too, and T-LRU
        # would walk it down to nothing rather than stopping after
        # (threshold - Q_hat) tokens.
        budget = max(
            node._tlru_history_len + self.next_prompt_estimate - self.threshold, 0
        )
        cached_without_this_node = node._tlru_cached_prefix_len - len(node.key)
        tel_safe = cached_without_this_node >= budget
        return (-1 if tel_safe else 0, node.last_access_time)
