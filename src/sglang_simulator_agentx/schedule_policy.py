"""Mirror SRT priority LPM for a single local waiting queue."""

from collections import deque


def rank_lpm(queue, turns, cache):
    # SchedulePlanner._sort_lpm_with_priority matches the first 128 in FCFS order.
    order = sorted(queue)
    ranked = []
    cold = set()
    for row in order[:128]:
        t = turns[row[-1]]
        _, node = cache.match(t, probe=True)
        depth = cache.nodes[node].depth
        duplicate = False
        if depth <= 32 and t.blocks:
            # The projection has identities only at the 64-token grid.
            key = t.tree, t.blocks[0]
            duplicate = key in cold
            cold.add(key)
        ranked.append((row[0], duplicate, -depth, row))
    return deque([x[-1] for x in sorted(ranked)] + order[128:])
