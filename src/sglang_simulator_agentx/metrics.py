"""Token-weighted hit rates within cells, unweighted absolute errors over cells."""

import hashlib
import json
import math
from collections import defaultdict
from itertools import combinations
from statistics import mean

from .cache import POLICIES
from .trace import token_digest


def signature(turns):
    h = hashlib.sha256()
    for k, t in sorted(turns.items()):
        h.update(
            json.dumps(
                [
                    k,
                    t.fingerprint,
                    t.session,
                    t.seq,
                    t.root,
                    t.floor,
                    t.gap,
                    t.edges,
                    t.priority,
                ],
                separators=(",", ":"),
            ).encode()
        )
    return h.hexdigest()


def ledger(turns, cells, kind):
    return dict(source=kind, trace=signature(turns), cells=cells)


def index(docs):
    rows = {}
    for doc in docs:
        for cell in doc["cells"]:
            key = doc["trace"], cell["capacity"], cell["policy"]
            if key in rows or not cell["requests"]:
                raise ValueError(f"Duplicate or empty cell {key}")
            items = {}
            for r in cell["requests"]:
                if (
                    r["key"] in items
                    or type(r["inp"]) is not int
                    or type(r["cached"]) not in (int, float)
                    or not 0 <= r["cached"] <= r["inp"]
                    or r["inp"] <= 0
                ):
                    raise ValueError(f"Bad row {key}")
                items[r["key"]] = (r["inp"], r["cached"])
            rows[key] = items
    return rows


def verify_inputs(traces, references):
    """Recompute input IDs once per trace, outside the simulated clock."""
    digests = {}
    for turns in traces:
        sig = signature(turns)
        if sig in digests:
            raise ValueError("Duplicate verification trace")
        digests[sig] = {k: (t.size, token_digest(t.tokens())) for k, t in turns.items()}
    if digests.keys() != {r["trace"] for r in references}:
        raise ValueError("Verification trace mismatch")
    total = 0
    for doc in references:
        expected = digests[doc["trace"]]
        for cell in doc["cells"]:
            for row in cell["requests"]:
                key = row["key"]
                if (
                    key not in expected
                    or (row["inp"], row.get("digest")) != expected[key]
                ):
                    raise ValueError(f"Input token mismatch for {key}")
                total += 1
            if {r["key"] for r in cell["requests"]} != expected.keys():
                raise ValueError("Incomplete input verification")
    return total


def score(predictions, references, capacities, *, traces=None):
    if any(d.get("source") not in ("server", "archived_5090") for d in references):
        raise ValueError("Expected a server result for each reference")
    if any(d.get("source") not in ("cpu", "archived_srt") for d in predictions):
        raise ValueError("Expected CPU forecasts")
    if len(set(capacities)) != len(capacities) or any(
        type(c) is not int or c <= 0 for c in capacities
    ):
        raise ValueError("Capacities must be distinct and positive")
    pred, real = index(predictions), index(references)
    signatures = {k[0] for k in pred}
    expected = {(t, c, p) for t in signatures for c in capacities for p in POLICIES}
    if (
        not signatures
        or not expected
        or expected != pred.keys()
        or expected != real.keys()
    ):
        raise ValueError(
            "Need a complete, paired trace × capacity × four-policy matrix"
        )
    totals = defaultdict(lambda: [0, 0, 0, 0])
    controls = {}
    for key in sorted(expected):
        trace, c, p = key
        a, b = pred[key], real[key]
        sizes = {k: v[0] for k, v in a.items()}
        if sizes != controls.setdefault(trace, sizes) or sizes != {
            k: v[0] for k, v in b.items()
        }:
            raise ValueError(f"Key or length mismatch {key}")
        counts = totals[c, p]
        for k, (n, y) in a.items():
            x = b[k][1]
            counts[0] += n
            counts[1] += y
            counts[2] += x
            counts[3] += abs(y - x)
    table = []
    directions = []
    for c in sorted(set(capacities)):
        for p in POLICIES:
            n, y, x, loss = totals[c, p]
            table.append(
                dict(
                    capacity=c,
                    policy=p,
                    tokens=n,
                    sim_pct=100 * y / n,
                    native_pct=100 * x / n,
                    bias_pp=100 * (y - x) / n,
                    abs_pp=100 * abs(y - x) / n,
                    request_abs_pp=100 * loss / n,
                )
            )
        for p, q in combinations(POLICIES, 2):
            a, b = totals[c, p], totals[c, q]
            left, right = a[1] - b[1], a[2] - b[2]
            directions.append(
                dict(
                    capacity=c,
                    p=p,
                    q=q,
                    sim_delta=left,
                    native_delta=right,
                    correct=left * right > 0,
                    tied=left == 0 or right == 0,
                )
            )
    errors = [r["abs_pp"] for r in table]
    if not all(map(math.isfinite, errors)):
        raise ValueError("Non-finite metric")
    mae, worst = mean(errors), max(errors)
    passed = mae <= 2 and worst <= 5
    return dict(
        mae_pp=mae,
        worst_pp=worst,
        inputs_verified=verify_inputs(traces, references) if traces is not None else 0,
        local_check=dict(
            capacities=len(capacities),
            passed=passed,
            excellent=passed and mae <= 1,
        ),
        pairs_correct=sum(d["correct"] for d in directions),
        pairs=len(directions),
        cells=table,
        directions=directions,
    )
