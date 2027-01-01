"""Conservative reconstruction of first-prefill batches, used only after replay."""

from itertools import permutations

from common import require


def assignments(rows, batches):
    """Enumerate feasible assignments for a two-slot, non-mixed, chunked run.

    A continued prefill consumes one new-seq slot again, with zero new cache
    credit. At most one unfinished prefill can leave each batch. The current
    batch must fit within the sent/end intervals of all its entrants. This
    deliberately ignores fine timing and the order inside a batch.
    """
    if not batches or any(r["retractions"] for r in rows):
        return []
    index = {r["key"]: r for r in rows}
    require(sum(r["inp"] for r in rows) == sum(n+h for _, n, h, _, _ in batches),
            "Prefill log does not account for the prompt tokens")
    require(sum(r["cached"] for r in rows) == sum(h for _, _, h, _, _ in batches),
            "Prefill log does not account for cache hits")
    # batch, unseen keys, unfinished tokens, owner, earliest time, first batches
    stack = [(0, tuple(index), 0, None, 0, {})]
    unique = {}
    nodes = 0
    while stack:
        b, unseen, carry, owner, earliest, starts = stack.pop()
        nodes += 1
        if nodes > 500000:
            return []  # No partial conclusions from truncated enumeration.
        if b == len(batches):
            if not unseen and not carry:
                unique[tuple(starts[k] for k in index)] = starts
            continue
        seq, num, hit, _, _ = batches[b]
        take = seq - int(carry > 0)
        if not 1 <= seq <= 2 or num <= 0 or take > len(unseen):
            continue
        deadline = min([index[k]["end"] for k in unseen] +
                       ([index[owner]["end"]] if carry else []))
        if earliest > deadline:
            continue
        if not take:
            if not hit and num <= carry:
                stack.append((b+1, unseen, carry-num, owner, earliest, starts))
            continue
        available = [k for k in unseen if index[k]["sent"] <= deadline]
        for picked in permutations(available, take):
            if sum(index[k]["cached"] for k in picked) != hit:
                continue
            last = picked[-1]
            final = index[last]["inp"] - index[last]["cached"]
            prior = carry + sum(index[k]["inp"] - index[k]["cached"] for k in picked[:-1])
            if not 0 < num-prior <= final:
                continue
            rest = tuple(k for k in unseen if k not in picked)
            start = max(earliest, *(index[k]["sent"] for k in picked))
            stack.append((b+1, rest, prior+final-num, last, start,
                          starts | {k: b+1 for k in picked}))
    return list(unique.values())


def ordering(rows, batches, predictions):
    choices = assignments(rows, batches)
    admissions = {k: r["admit"] for k, r in predictions.items()}
    result = {}
    for key in admissions:
        before = [k for k in admissions if choices and all(c[k] < c[key] for c in choices)]
        result[key] = dict(
            possible_first_prefill_batches=" ".join(map(str, sorted({c[key] for c in choices}))),
            first_rank_min=min((1 + sum(x < c[key] for x in c.values()) for c in choices), default=""),
            first_rank_max=max((sum(x <= c[key] for x in c.values()) for c in choices), default=""),
            strict_predecessors=len(before),
            reversed_predecessors=" ".join(sorted(k for k in before if admissions[k] > admissions[key])),
            tied_cpu_predecessors=sum(admissions[k] == admissions[key] for k in before),
        )
    return len(choices), result
