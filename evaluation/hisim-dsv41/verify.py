"""Recalculate cache metrics and check public Weka lengths. --source also expands tokens."""

import csv
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "src"))
from sglang_simulator_agentx.trace import load, read_trace, token_digest

if not __debug__:
    raise RuntimeError("Run without -O")
inputs = here.parent / "kimi-weka/inputs"
lengths = load(inputs / "recorded.lengths.json.gz")
turns = read_trace(load(inputs / "agentx-weka-v7.json.gz"))
with (here / "requests.csv").open(encoding="utf8", newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 664
for r in rows:
    for col in ("input", "out", "server", "hisim"):
        r[col] = int(r[col])
    key = r["key"]
    assert r["input"] == turns[key].size and r["out"] == lengths[key]
    assert (
        0 <= min(r["server"], r["hisim"]) <= max(r["server"], r["hisim"]) <= r["input"]
    )
    assert float(r["sent"]) < float(r["end"])
    if "--source" in sys.argv:
        assert token_digest(turns[key].tokens()) == r["sha256"]


def report(label, group):
    n = sum(r["input"] for r in group)
    hits = sum(r["server"] for r in group)
    sim = sum(r["hisim"] for r in group)
    delta = [r["hisim"] - r["server"] for r in group]
    print(
        label,
        len(group),
        n,
        hits,
        sim,
        *(f"{100 * v / n:.6f}" for v in (hits, sim, sim - hits, sum(map(abs, delta)))),
        delta.count(0),
        max(map(abs, delta)),
    )


print("group count input server sim server% sim% signed_pp L1_pp exact max_abs_tokens")
for run, count in (("small", 120), ("pressure", 288), ("edge", 256)):
    group = [r for r in rows if r["run"] == run]
    assert len(group) == count
    report(run, group)
    for phase in dict.fromkeys(r["phase"] for r in group):
        report(phase, [r for r in group if r["phase"] == phase])

report("revisits", group[64:])
for i, r in enumerate(group):
    assert int(r["wave"]) == i // 8 and int(r["slot"]) == i % 64
    assert (r["input"] > 60000) == (i % 2 == 0)
    if i >= 64:
        a, b = (turns[t["key"]] for t in (group[i - 64], r))
        assert a.tree == b.tree and a.session == b.session and b.seq == a.seq + 1

events = sorted(
    (float(r[k]), change) for r in group for k, change in (("sent", 1), ("end", -1))
)
active = peak = 0
for _, change in events:
    active += change
    peak = max(peak, active)
print("peak client requests", peak)
for order in ("plan", "sent", "sim_sent"):
    ordered = group if order == "plan" else sorted(group, key=lambda r: float(r[order]))
    prev = {}
    distances = []
    for i, r in enumerate(ordered):
        tree = turns[r["key"]].tree
        if tree in prev:
            gap = ordered[prev[tree] + 1 : i]
            distances.append(sum(t["input"] // 256 * 256 for t in gap))
        prev[tree] = i
    assert len(prev) == 64 and len(distances) == 192
    print(
        order,
        min(distances),
        max(distances),
        sum(3800000 <= v <= 4200000 for v in distances),
    )
