from sglang_simulator_agentx.boundary_replay import Ledger, simulate_order
from sglang_simulator_agentx.trace import Turn


def test_same_waiting_head_after_chunk(monkeypatch):
    turns = {
        k: Turn(k, k, k, k, 0, 0, 0, (), 0, tuple(range(n)))
        for k, n in (("first", 66), ("waiting", 1))
    }
    stream = [
        (0, "queue", "first"),
        (0, "admit", "first"),
        (1, "queue", "waiting"),
        (1, "defer", "waiting"),
        (4, "drain", "first"),
        (4, "admit", "waiting"),
        (6, "drain", "waiting"),
    ]
    matches = []
    original = Ledger.match

    def match(self, turn, **kwargs):
        if turn.key == "waiting" and not kwargs.get("probe"):
            matches.append(self.step)
        return original(self, turn, **kwargs)

    monkeypatch.setattr(Ledger, "match", match)
    compact = simulate_order(turns, stream, "lru")
    assert matches == [1, 2, 4]
    matches.clear()
    stream.insert(4, (2, "defer", "waiting"))
    detailed = simulate_order(turns, stream, "lru")
    assert matches == [1, 2, 4]
    assert compact.records == detailed.records
    assert compact.frees == detailed.frees
