"""Verify the archived native CPU events, public input digests and paired scores."""

import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from plans import H200 as g
from plans import ROOT as root
from plans import build, encode

from forecast import hardware_cost, prepare
from sglang_simulator_agentx.cache import CacheLayout
from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.server_config import resolve
from sglang_simulator_agentx.trace import DATA, load


def lines(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare(name, rows):
    with (here / name).open(encoding="utf-8-sig", newline="") as f:
        expected = list(csv.DictReader(f))
    for a, b in zip(expected, rows, strict=True):
        assert a.keys() == b.keys()
        for k, x in b.items():
            if isinstance(x, float):
                assert math.isclose(float(a[k]), x, rel_tol=0, abs_tol=1e-10), (
                    name,
                    k,
                    x,
                )
            else:
                assert str(x) == a[k], (name, k, x)


def baseline(info):
    """Rerun the independent engine for the declared client caps."""
    config = root / "examples/cache"
    own = {}
    for case, plan in info["cases"].items():
        caps = (
            (192, 384, 256, 512, 128, 320)
            if case.startswith("long")
            else (16, 48, 32, 96, 24, 64)
        )
        bykey = {}
        for i, row in enumerate(plan):
            cap = caps[i % 6]
            assert row["outputs"] == [cap]
            bykey[row["key"]] = cap
        profile = dict(
            load(DATA / "profile.json"),
            **hardware_cost(g / "calibration.jsonl"),
            max_new_tokens=max(caps),
        )
        cfg = resolve(
            load(config / "glm.json"), load(config / "glm-server.json"), profile
        )
        rows, _ = simulate(
            prepare(case),
            cfg["profile"],
            cfg["capacity"],
            cfg["policies"],
            32027,
            cfg["slots"],
            layout=CacheLayout(**cfg["layout"]),
            schedule_policy=cfg["schedule_policy"],
            stop_sampler=lambda *_: lambda t: bykey[t.key],
        )
        own[case] = {r["key"]: r["cached"] for r in rows["lru"]}
        assert all(bykey[r["key"]] == r["out"] for r in rows["lru"])
    return own


def read_run(prefix, case, plan):
    s = runs[f"{prefix}-{case}"]
    assert s["case"] == case and s["mode"] == ("debug" if prefix == "debug" else "cal")
    assert s["draws"] == ("0" if prefix == "cap" else "012345678")
    assert s["flushes"] == len(s["draws"])
    h = s["hashes"]
    for n in ("driver.py", "blocks.py"):
        assert digest(here / n) == h[n]
    assert (
        h["plan.json"]
        == hashlib.sha256(encode(fixed if prefix == "cap" else info)).hexdigest()
    )
    assert h["events.jsonl"] == hashlib.sha256(s["events"].encode()).hexdigest()
    ms, per = (10.0, 0.0) if prefix == "debug" else info["linear"]
    assert s["predictor"] == dict(name="linear", base_ms=ms, per_token_ms=per)
    ev = [json.loads(line) for line in s["events"].splitlines()]
    (rt,) = [e for e in ev if e["event"] == "runtime"]
    assert (
        rt["device"] == "cpu"
        and rt["gpus"] == 0
        and rt["core"] == "RustUnifiedTreeCore"
    )
    assert (rt["tokens"], rt["page"], rt["running"]) == (163840, 256, 2)
    for k, v in rt["args"].items():
        if k in config:
            assert v == config[k], (k, v)
    assert not rt["args"]["enable_hierarchical_cache"]
    assert len([e for e in ev if e["event"] == "begin" and e["t"] == 0]) == len(
        s["draws"]
    )
    assert len(ev) == 1 + len(s["draws"]) * (1 + len(plan) * 2)
    ends = {e["key"]: e for e in ev if e["event"] == "end"}
    releases = {e["key"]: e for e in ev if e["event"] == "release"}
    allhits = []
    for j in map(int, s["draws"]):
        keyed = {a["key"]: f"{case}_{j}:{i}" for i, a in enumerate(plan)}
        hits = []
        for a in plan:
            k = keyed[a["key"]]
            e = ends[k]
            want = max(
                [a["start"] * 1e-9]
                + [ends[keyed[p]]["t"] + lag * 1e-9 for p, lag in a["wait"]]
            )
            assert abs(releases[k]["due"] - want) < 1e-8 and e["t"] >= want
            assert (e["n"], e["out"]) == (a["n"], a["outputs"][j])
            assert (
                0 <= e["hits"] <= a["n"] and e["host"] == 0 and e["device"] == e["hits"]
            )
            hits.append(e["hits"])
        assert hits[0] == 0
        allhits.append(hits)
    assert math.isclose(
        sum(allhits[-1]) / sum(t["n"] for t in plan), s["last_ratio"], abs_tol=1e-10
    )
    return allhits


def r160():
    with (here / "r160-aggregate.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 and len({r["timestamp_pd_hits"] for r in rows}) == 1
    for k, expected in (("timestamp_pd_hits", 1.6834), ("closed_loop_hits", 1.3417)):
        mae = mean(
            100 * abs(int(r[k]) - int(r["server_hits"])) / int(r["input_tokens"])
            for r in rows
        )
        assert round(mae, 4) == expected
        print(f"R160 {k}: {mae:.4f} pp")


if not __debug__:
    raise RuntimeError("Run without -O to enable validation")
runs = load(here / "runs.json.gz")
assert len(runs) == 27 and sum(v["flushes"] for v in runs.values()) == 171
info = json.loads(encode(build("sampled")))
fixed = build("fixed")
weka = build("weka")
fixed_own = baseline(fixed)
print("case gpu his own debug his_mid own_mid his_fixed own_fixed")
config = load(g.parents[1] / "examples/cache/glm-server.json")
for line in (g / "SHA256SUMS").read_text().splitlines():
    h, p = line.split("  ")
    assert digest(g / p) == h
details = []
draws = []
summary = []
methods = ["his", "own", "debug", "his_mid", "own_mid", "his_fixed", "own_fixed"]
for case, plan in info["cases"].items():
    budget = fixed["cases"][case]
    panel = case.split("-")[0]
    if panel not in ("short", "long"):
        panel = "final"

    def frozen(prior):
        return json.load(gzip.open(g / "frozen" / f"{panel}-{prior}.json.gz"))["cases"][
            case
        ]

    uni = frozen("uniform")
    mid = frozen("midpoint")
    assert (
        uni["plan"]
        == mid["plan"]
        == [
            {k: v for k, v in r.items() if k not in ("tree", "blocks", "outputs")}
            for r in plan
        ]
    )
    h = read_run("cal", case, plan)
    d = read_run("debug", case, plan)
    b = read_run("cap", case, budget)[0]
    refs = lines(g / "reference" / f"{panel}.jsonl")
    assert refs[0]["config"] == config
    ref = {e["key"]: e for e in refs if e.get("trial") == case and "key" in e}
    assert len(ref) == len(plan)
    rows = []
    for i, a in enumerate(plan):
        k = a["key"]
        t = ref[k]
        assert (a["n"], a["sha256"]) == (t["prompt_tokens"], t["sha256"])
        assert budget[i]["sha256"] == a["sha256"] and budget[i]["outputs"] == [t["cap"]]
        assert t["reason"] == "length" and t["cap"] == t["completion_tokens"]
        old = [r[k] for r in uni["draws"] + mid["draws"]]
        assert [r["out"] for r in old] == a["outputs"]
        for j in range(8):
            draws.append(
                dict(
                    case=case,
                    key=k,
                    seed=32027 + j,
                    length=a["outputs"][j],
                    his=h[j][i],
                    own=old[j]["cached"],
                    debug=d[j][i],
                )
            )
        rows.append(
            dict(
                case=case,
                key=k,
                n=a["n"],
                gpu=t["cached_tokens"],
                his=mean(v[i] for v in h[:8]),
                own=mean(r["cached"] for r in old[:8]),
                debug=mean(v[i] for v in d[:8]),
                his_mid=h[8][i],
                own_mid=old[8]["cached"],
                his_fixed=b[i],
                own_fixed=fixed_own[case][k],
                sha256=a["sha256"],
            )
        )
    details.extend(rows)
    n = sum(r["n"] for r in rows)
    rate = lambda m: 100 * sum(r[m] for r in rows) / n
    out = dict(case=case, count=len(rows), tokens=n, gpu=rate("gpu"))
    for m in methods:
        out[m] = rate(m)
        out[m + "_abs"] = abs(rate(m) - out["gpu"])
        out[m + "_l1"] = 100 * sum(abs(r[m] - r["gpu"]) for r in rows) / n
        out[m + "_exact"] = sum(r[m] == r["gpu"] for r in rows)
    summary.append(out)
    print(case, *[round(out[m], 4) for m in ["gpu"] + methods])
assert (
    len(details) == 156
    and len(draws) == 1248
    and sum(r["n"] for r in details) == 8264768
)
for m in methods:
    print(
        m,
        "MAE/max/L1/exact/bias",
        *[
            round(x, 5)
            for x in [
                mean(r[m + "_abs"] for r in summary),
                max(r[m + "_abs"] for r in summary),
                mean(r[m + "_l1"] for r in summary),
                sum(r[m + "_exact"] for r in summary),
                mean(r[m] - r["gpu"] for r in summary),
            ]
        ],
    )
assert round(mean(r["own_abs"] for r in summary), 3) == 3.821
compare("summary.csv", summary)
compare("requests.csv", details)
compare("draws.csv", draws)
assert sum(r["his"] == r["own"] for r in draws) == 1241
assert [(r["case"], r["key"]) for r in details if r["own_fixed"] != r["gpu"]] == [
    ("long-parallel", "156/m5")
]
assert all(r["his_fixed"] == r["gpu"] for r in details)
assert all(
    a["outputs"] != b["outputs"]
    for c in info["cases"]
    for a, b in zip(weka["cases"][c], fixed["cases"][c], strict=True)
)
r160()
print("Verified 171 native trials, 156 paired requests and 1248 shared draws.")
