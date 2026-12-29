"""Same request-independent component probe on both pinned revisions."""

import os
from collections import defaultdict

from test_mamba_path_state_cap import (
    ComponentType,
    UnifiedTreeNode,
    _build_unified_chain,
)


def test_unaligned_fork():
    component, nodes, core, _ = _build_unified_chain(cap=1, length=5)
    state = ComponentType.MAMBA
    fork = nodes[2]
    fork.component_data[state].value = None
    core.lru_lists[state].remove_node(fork)
    core.component_evictable_size_[state] -= 1
    sibling = UnifiedTreeNode(core.tree_components)
    sibling.parent = fork
    fork.children["sibling"] = sibling
    component._evict_excess_path_states(
        nodes[-1], defaultdict(list), defaultdict(list), []
    )
    live = [
        i
        for i, node in enumerate(nodes)
        if node.component_data[state].value is not None
    ]
    print("retained states", live)
    assert live == {"g": [4], "m": [1, 4]}[os.environ["P0_REV"]]
    assert all(n.component_data[ComponentType.FULL].value is not None for n in nodes)
