import itertools
import random

import pytest
from coupling import exposure

from sglang_simulator_agentx.risk import audit, pressure, shortlist


def row(key, start, end, n=64, h=32):
    return dict(key=key, sent=start, end=end, inp=n, cached=h)


def test_boundary_and_ties():
    items = [
        row("a", 0, 5, 100),
        row("b", 1, 5, 55),
        row("c", 2, 4, 40),
        row("d", 5, 6, 90),
        row("e", 5, 7, 120),
        row("f", 7, 9),
    ]
    result = {r["key"]: r for r in pressure(reversed(items))}
    assert result["a"]["peer"] is None
    assert result["b"]["peer"] == "a"
    assert result["d"]["peer"] == "e"
    assert result["e"]["peer"] == "d"
    assert result["f"]["score"] == 0
    assert audit(items, 0.20)["budget"] == 2


@pytest.mark.parametrize("seed", range(6))
def test_heap_matches_all_pairs(seed):
    rng = random.Random(seed)
    rows = []
    for i in range(250):
        start = rng.randrange(100)
        n = rng.randrange(1, 4000)
        rows.append(
            row(str(i), start, start + rng.randrange(1, 12), n, rng.randrange(n + 1))
        )
    actual = {r["key"]: r for r in pressure(rows)}
    for r in rows:
        peak = max(
            (
                s["inp"]
                for s in rows
                if s is not r and s["sent"] <= r["sent"] < s["end"]
            ),
            default=0,
        )
        assert actual[r["key"]]["score"] == peak * r["cached"]
    assert audit(rows) == audit(list(reversed(rows)))


@pytest.mark.parametrize(
    "invalid",
    [[row("a", 0, 0)], [row("a", 0, 2, 1, 2)], [row("x", 1, 2), row("x", 2, 3)], []],
)
def test_invalid(invalid):
    with pytest.raises(ValueError):
        audit(invalid)


def test_input_envelope():
    rows = [row("a", 0, 2), row("b", 1, 4)]
    doc = dict(source="server", cells=[dict(policy="lru", requests=rows)])
    assert audit(doc) == audit(rows)
    for p in ["tlru", "priority", "slru"]:
        doc["cells"][0]["policy"] = p
        with pytest.raises(ValueError):
            audit(doc)
    with pytest.raises(ValueError):
        shortlist(rows, 0)


def test_permutation_envelope():
    left = [1, 2, 0, 4]
    right = [0, 0, 9, 4]
    all_losses = [
        sum(x for x, y in zip(left, r, strict=True) if not y) / 4
        for r in itertools.permutations(right)
    ]
    report = exposure(left, right)
    assert (report["lower"], report["upper"]) == (min(all_losses), max(all_losses))
    assert report["independent"] == sum(all_losses) / len(all_losses)
