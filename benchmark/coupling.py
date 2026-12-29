"""Prioritize request audits. Never change simulated state or evictions."""

from statistics import mean

from sglang_simulator_agentx.cache import POLICIES

CANDIDATES = POLICIES[1:]


def exposure(lru, candidate):
    """Tight empirical bounds for E[LRU hits * 1{candidate misses}]."""
    n = len(lru)
    if not n or len(candidate) != n or min(lru) < 0 or min(candidate) < 0:
        raise ValueError("Expected non-negative hits for identical seed sets")
    m = candidate.count(0)
    ordered = sorted(lru)
    same = sum(a for a, b in zip(lru, candidate, strict=True) if b == 0)
    return dict(
        lower=sum(ordered[:m]) / n,
        paired=same / n,
        independent=mean(lru) * m / n,
        upper=sum(ordered[n - m :]) / n,
    )


def rank_requests(turns, samples):
    """samples[policy] contains one key-to-hit mapping per common seed."""
    for p in POLICIES:
        if any(r.keys() != turns.keys() for r in samples[p]):
            raise ValueError("Unpaired requests")
    for key, t in turns.items():
        values = {p: [r[key] for r in samples[p]] for p in POLICIES}
        if any(h > t.size for counts in values.values() for h in counts):
            raise ValueError("Hit exceeds input")
        lru = values["lru"]
        risks = {p: exposure(lru, values[p]) for p in CANDIDATES}
        yield dict(
            key=key,
            inp=t.size,
            lru=mean(lru),
            **{
                name: sum(r[name] for r in risks.values())
                for name in ("lower", "paired", "independent", "upper")
            },
            **{p: est["upper"] for p, est in risks.items()},
        )
