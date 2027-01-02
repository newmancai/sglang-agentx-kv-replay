"""Rebuild nine CPU plans and check the paired observations using stdlib."""

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
evaluation = here.parents[1]
sys.path.insert(0, str(evaluation.parent / "src"))
from sglang_simulator_agentx.trace import load, read_trace, token_digest

if not __debug__:
    raise RuntimeError("Run without -O")


def read(path):
    with (here / path).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


runs = read("runs.csv")
parser = argparse.ArgumentParser()
parser.add_argument(
    "--plan",
    choices=[r["run"] for r in runs],
    help="write plan.json in current directory",
)
args = parser.parse_args()
inputs = evaluation / "kimi-weka/inputs"
turns = read_trace(load(inputs / "agentx-weka-v7.json.gz"))
lengths = load(inputs / "recorded.lengths.json.gz")
blobs = load(evaluation / "hisim-glm53/upstream.json")
edge = [r["key"] for r in read("../requests.csv") if r["run"] == "edge"]
assert len(edge) == 256
waves_base = []
for i, key in enumerate(["19/g1_19", "32/g0_14", "78/m48", None]):
    waves_base.append(
        [
            (k, j, ("load", "second", "third", "fourth")[i])
            for j, k in enumerate(edge[64 * i : 64 * i + 64])
        ]
    )
    if key:
        waves_base.append([(key, 64 + i, "insert")])
digests = {
    k: token_digest(turns[k].tokens()) for group in waves_base for k, _, _ in group
}
assert len(digests) == 259 and len({turns[k].tree for k in digests}) == 67


def plan(c, gap):
    waves = [group[j : j + c] for group in waves_base for j in range(0, len(group), c)]
    result = []
    for w, group in enumerate(waves):
        for pos, (k, slot, phase) in enumerate(group):
            t = turns[k]
            start = pos * gap * 1000000
            result.append(
                dict(
                    key=k,
                    tree=t.tree,
                    session=t.session,
                    slot=slot,
                    phase=phase,
                    # Preserve the original field order for byte-level checks.
                    **({} if phase == "insert" else {"wave": w}),
                    n=t.size,
                    blocks=t.blocks,
                    outputs=[lengths[k]],
                    sha256=digests[k],
                    **({"wave": w} if phase == "insert" else {}),
                    start=start,
                    wait=[
                        [dep, 10000000 + start]
                        for dep, _, _ in (waves[w - 1] if w else [])
                    ],
                )
            )
    return result


data = read("requests.csv")
assert len(data) == 259 * len(runs) and len({r["run"] for r in runs}) == 9
buf = io.StringIO()
writer = csv.writer(buf, lineterminator="\n")
writer.writerow(
    "run group count input server_hits hisim_hits server_pct hisim_pct signed_pp l1_pp mismatches".split()
)


def report(run, label, rows):
    n = sum(r["n"] for r in rows)
    a, b = [sum(r[k] for r in rows) for k in ["server", "sim4"]]
    delta = [r["sim4"] - r["server"] for r in rows]
    writer.writerow(
        [
            run,
            label,
            len(rows),
            n,
            a,
            b,
            *[f"{100 * v / n:.6f}" for v in [a, b, b - a, sum(map(abs, delta))]],
            sum(d != 0 for d in delta),
        ]
    )


for meta in runs:
    run = meta["run"]
    c = int(meta["concurrency"])
    planned = plan(c, int(meta["gap_ms"]))
    payload = json.dumps(
        dict(blobs=blobs, cases={"pressure": planned}), separators=(",", ":")
    ).encode()
    assert hashlib.sha256(payload).hexdigest() == meta["plan_sha256"], run
    if args.plan == run:
        with Path("plan.json").open("xb") as f:
            f.write(payload)
    rows = [r for r in data if r["run"] == run]
    assert len(rows) == 259
    ends = {}
    live_ends = {}
    for i, (r, t) in enumerate(zip(rows, planned, strict=True), 1):
        for k in "n server sim4 wave slot index out".split():
            r[k] = int(r[k])
        for k in "sent end sim_sent sim_end".split():
            r[k] = float(r[k])
        assert all(r[k] == t[k] for k in ["key", "wave", "slot", "phase", "n"])
        assert (
            r["index"] == i and r["out"] == t["outputs"][0] and r["sha"] == t["sha256"]
        )
        assert all(0 <= r[k] <= r["n"] for k in ("server", "sim4"))
        for clock, prefix in [(ends, "sim_"), (live_ends, "")]:
            due = max(
                [t["start"] / 1e9] + [clock[dep] + lag / 1e9 for dep, lag in t["wait"]]
            )
            sent = r[prefix + "sent"]
            assert due - 1e-7 <= sent < r[prefix + "end"]
            if prefix:
                assert abs(due - sent) < 1e-7
            clock[r["key"]] = r[prefix + "end"]
    peak = active = 0
    for _, step in sorted(
        (r[k], d) for r in rows for k, d in [("sent", 1), ("end", -1)]
    ):
        active += step
        peak = max(peak, active)
    assert peak == c
    actual = sorted(rows, key=lambda r: r["sent"])
    prev = {}
    gaps = []
    for i, r in enumerate(actual):
        tree = turns[r["key"]].tree
        if tree in prev:
            gaps.append(sum(a["n"] // 256 * 256 for a in actual[prev[tree] + 1 : i]))
        prev[tree] = i
    assert len(gaps) == 192
    print(
        run,
        "peak",
        peak,
        "within 3.8M-4.2M",
        sum(3800000 <= g <= 4200000 for g in gaps),
    )
    report(run, "all", rows)
    report(
        run, "revisits", [r for r in rows if r["slot"] < 64 and r["phase"] != "load"]
    )
    for phase in ("load", "insert", "second", "third", "fourth"):
        report(run, phase, [r for r in rows if r["phase"] == phase])
print(buf.getvalue(), end="")
assert buf.getvalue() == (here / "summary.csv").read_text(encoding="utf8")
