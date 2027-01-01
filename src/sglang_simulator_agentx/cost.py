"""Frozen Qwen3.5-0.8B profile. Integer nanosecond scheduling on the CPU."""

import hashlib
import random
from bisect import bisect_left, bisect_right
from functools import lru_cache
from operator import itemgetter
from statistics import median

CHUNK = 4096
LAG = (1, 3, 5, 8, 12, 18, 28, 48, 100)
GROWTH = (512, 1536, 4096, 16384)


def output_limit(t, profile):
    # A fixed-length workload can declare its per-request generation budgets
    # before replay. Never derive these from the target server's responses.
    budgets = profile.get("request_budgets")
    cap = profile.get("max_new_tokens", 32768)
    if budgets is not None:
        budget = budgets[t.key]
        if type(budget) is not int or not 1 <= budget <= cap:
            raise ValueError(f"Invalid public generation budget for {t.key}")
        cap = budget
    return min(
        cap,
        profile.get("context_length", 262144) - t.size - 2,
    )


@lru_cache(maxsize=4096)
def quantiles(key):
    rng = random.Random(
        int.from_bytes(hashlib.sha256(f"weka32:{key}".encode()).digest()[:8], "big")
    )
    strata = list(range(8))
    rng.shuffle(strata)
    jitter = rng.random()
    return tuple((q + jitter) / 8 for q in strata)


def _lengths(profile, t, turns):
    # Public features only. Use the same strata and common random numbers as W2.
    root = int(t.key.split("/")[0] + "/root" == t.session)
    first = int(t.seq == 0)
    size = min(3, t.size // profile.get("length_bucket", 65536))
    buckets = [f"{root}.{first}.{size}", f"{root}.{first}", str(root), "all"]
    if not first:
        prev, growth = t, []
        while prev.seq and len(growth) < 4:
            parent = next(turns[p] for p, _, _, kind in prev.edges if kind == "same")
            growth.append(prev.size - parent.size)
            prev = parent
        name = f"growth({bisect_right((384, 1024, 3072), median(growth))},)"
        buckets = [f"{name}.{root}.{size}", f"{name}.{root}", name] + buckets
    bank = profile["lengths"]
    lengths = next(bank[b] for b in buckets if len(bank.get(b, ())) >= 12)
    if root and first and t.size <= 1024:
        lengths = profile["short_roots"]
    return lengths


def cadence_bucket(prev, turn):
    """The current request gives a noisy observation of the previous interval."""
    return (
        int(prev.size > 65536),
        bisect_right(LAG, (turn.floor - prev.floor) / 1e9),
        bisect_right(GROWTH, turn.size - prev.size),
    )


def decode_reserve(profile, turns, t, emitted, *, running=False):
    """Estimate the remaining public charge without sampling the current stop."""
    bank = _lengths(profile, t, turns)
    i = bisect_right(bank, emitted)
    limit = min(CHUNK, output_limit(t, profile) - emitted)
    if i == len(bank):
        return limit
    # The running peer has survived the tokens already emitted.
    q = 0.75 if running else 0.5
    return min(limit, bank[i + int(q * (len(bank) - i))] - emitted)


class StopSampler:
    """One causal, policy-independent draw per turn, shared across forks."""

    def __init__(self, profile, turns, seed):
        self.profile = profile
        # A later explicit prompt may contain this turn's recorded reply.
        # Retain only prompts actually admitted, never the entire trace.
        self.turns = {}
        self.index = seed - 32027
        self.history = {}

    def __call__(self, t):
        if t.key in self.history:
            return self.history[t.key][0]
        bank = _lengths(self.profile, t, self.turns)
        qs = quantiles(t.key)
        limit = output_limit(t, self.profile)
        out = min(limit, max(1, bank[int(qs[self.index] * len(bank))]))
        residual = 0.0
        table = self.profile.get("cadence")
        if table and t.seq:
            prev = next(self.turns[k] for k, _, _, kind in t.edges if kind == "same")
            if t.floor > prev.floor:
                count, residual = self.history[prev.key]
                ctx, lag, growth = cadence_bucket(prev, t)
                residual = residual + table[ctx][lag][growth] - count
        if table:
            center = median(min(limit, max(1, bank[int(q * len(bank))])) for q in qs)
            base = 0.65 * out + 0.35 * center
            out = min(limit, max(1, round(max(0.15 * base, base + residual / 2))))
        self.turns[t.key] = t
        self.history[t.key] = out, residual
        return out


def interpolate(points, x):
    if len(points) == 1 or x <= points[0][0]:
        return points[0][1]
    i = bisect_left(points, x, key=itemgetter(0))
    if i < len(points):
        a, y = points[i - 1]
        b, z = points[i]
        return y + (z - y) * (x - a) / (b - a)
    a, y = points[max(0, len(points) - 9)]
    b, z = points[-1]
    return z + (x - b) * max(0, z - y) / (b - a)


def prefill_ns(profile, past, extra):
    cost = interpolate(profile["chunk"], past)
    ms = 5 + max(cost - 5, 0) * extra / CHUNK
    if not past and extra <= 1024:
        ms = max(ms, profile["ingress"]["short_prefill_ms"])
    return round(ms * profile["extend_scale"] * 1e6)


def decode_ns(profile, contexts):
    # A stable bucket is a sufficient condition for a constant step cost.
    batch = len(contexts)
    points = profile["decode"][str(batch)]
    bucket = [n // CHUNK * CHUNK for n in contexts]
    base = interpolate(points, sum(bucket))
    skew = interpolate(points, batch * max(bucket)) - base
    return round((base + profile["alpha"] * skew) * profile["decode_scale"] * 1e6)
