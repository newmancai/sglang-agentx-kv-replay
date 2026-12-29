"""Finite AgentX dependencies. Both paths publish their own sent/end times."""

from collections import defaultdict
from heapq import heappop, heappush


class Calendar:
    def __init__(self, turns):
        self.pending = defaultdict(list)
        self.remaining = {}
        self.fired = {}
        self.ready = []
        for k, t in turns.items():
            deps = {(p, e) for p, e, _, _ in t.edges}
            if t.root != k:
                deps.add((t.root, "sent"))
            self.remaining[k] = len(deps)
            for dep in deps:
                self.pending[dep].append(k)
            if not deps:
                heappush(self.ready, (t.floor, k))

    def notify(self, key, event, at, turns):
        dep = key, event
        if dep in self.fired:
            raise ValueError(f"Duplicate event {dep}")
        self.fired[dep] = at
        for k in self.pending.pop(dep, ()):
            self.remaining[k] -= 1
            if self.remaining[k]:
                continue
            child = turns[k]
            due = self.fired[child.root, "sent"] + child.floor - turns[child.root].floor
            same, join = None, None
            for parent, kind, lag, tag in child.edges:
                tm = self.fired[parent, kind] + lag
                due = max(due, tm)
                if tag == "same":
                    same = tm
                if tag == "join":
                    join = max(join or 0, tm)
            # Strict finite Weka: the recorded floor already includes tool time.
            if join is not None and same is not None and join > same:
                due = max(due, same + child.gap)
            heappush(self.ready, (due, k))

    def pop(self):
        return heappop(self.ready)
