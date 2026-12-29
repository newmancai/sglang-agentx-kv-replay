"""Audit the original release, the locked variants and the separate oracle."""

import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

from compare import read_trials, validate
from forecast import forecast, prepare, request_plan
from postmortem import metrics, replay
from sglang_simulator_agentx.cache import CacheLayout
from sglang_simulator_agentx.trace import load

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen"
REFERENCE = HERE / "reference"
STAGES = [
    (
        "A",
        ["base", "stress"],
        "sealed",
        ["sealed", "grid", "budget", "calibrated", "candidate"],
    ),
    ("B", ["independent"], "new-level2", ["new-stock", "new-grid", "new-level2"]),
    ("repeat", ["repeat"], "sealed", ["sealed", "candidate"]),
    (
        "C",
        ["final"],
        "final-midpoint",
        ["final-stock", "final-legacy", "final-uniform", "final-midpoint"],
    ),
    (
        "D-short",
        ["short"],
        "short-midpoint",
        ["short-stock", "short-uniform", "short-midpoint"],
    ),
    (
        "D-long",
        ["long"],
        "long-midpoint",
        ["long-stock", "long-uniform", "long-midpoint"],
    ),
]


def frozen(name):
    return load(FROZEN / f"{name}.json.gz")


def trials_for(source, files, folder=REFERENCE):
    data = gzip.decompress((FROZEN / f"{source}.json.gz").read_bytes())
    seal = hashlib.sha256(data).hexdigest()
    return read_trials([folder / f"{name}.jsonl" for name in files], seal)


def check_seals():
    # The original hash lists also identify private orchestration scripts.
    # Check the data and patches here. Distribution code has its own manifest.
    forecasts = set()
    for stage in ("PRETEST", "STAGE2", "STAGE3", "STAGE4"):
        manifest = FROZEN / f"{stage}.sha256"
        for line in manifest.read_text(encoding="utf-8-sig").splitlines():
            digest, name = line.split()
            if name.endswith(".py"):
                continue
            if name.endswith(".json"):
                data = gzip.decompress((FROZEN / (name + ".gz")).read_bytes())
                forecasts.add(Path(name).stem)
            elif name.endswith(".patch"):
                data = (FROZEN / name).read_bytes()
            else:
                assert name == "calibration.jsonl"
                data = (HERE / name).read_bytes()
            assert hashlib.sha256(data).hexdigest() == digest, name
    assert forecasts == {k for *_, methods in STAGES for k in methods}


def results(stage, files, source, variants, *, diagnostics, fresh=None):
    if fresh is None:
        trials = trials_for(source, files)
    else:
        trials = trials_for(source, [stage], fresh)
        assert set(trials) == set(trials_for(source, files))
        expected = load(HERE.parents[1] / "examples" / "cache" / "glm-server.json")
        assert all(config == expected for _, _, config in trials.values())
    models = {k: frozen(k) for k in variants}
    assert stage == "repeat" or set(trials) == set(models[source]["cases"])
    for name, (data, gauges, cfg) in trials.items():
        case = name.split("@")[0]
        assert cfg["max_total_num_tokens"] == 163840 and cfg["page_size"] == 256
        assert cfg["version"] == "1.0.1" and cfg["radix_eviction_policy"] == "lru"
        plan = models[source]["cases"][case]["plan"]
        validate(data, plan)
        turns = prepare(case)
        assert json.loads(json.dumps(request_plan(turns))) == plan
        draws = {}
        for key, doc in models.items():
            assert doc["cases"][case]["plan"] == plan
            draws[key] = doc["cases"][case]["draws"]
        if diagnostics:
            layout = CacheLayout(1024, 1, 0, 256, 256, 2, 256)
            # These columns are counterfactuals with observed stops. Only the
            # columns loaded from the sealed files above are prospective.
            calibrated = (
                models[source] if stage.startswith("D-") else frozen("final-midpoint")
            )
            # Hold the assumed lengths and timing model constant in these
            # retrospective ablations. Only cache semantics vary.
            for method, grid, level, page in [
                ("retro_original", None, None, None),
                ("retro_grid", 256, None, None),
                ("retro_final", 256, 2, 256),
            ]:
                run = forecast(
                    case,
                    163840,
                    calibrated["budget"],
                    calibrated["costs"],
                    grid,
                    level,
                    page,
                    "midpoint",
                )
                assert json.loads(json.dumps(run["plan"])) == plan
                draws[method] = run["draws"]
            if stage in ("C", "D-short", "D-long"):
                assert draws["retro_final"] == draws[source]
            for fixed, label in ((False, "oracle_out"), (True, "oracle_out_sent")):
                draws[label] = [replay(turns, data, calibrated, fixed, layout=layout)]
        n = sum(v["prompt_tokens"] for v in data.values())
        count = sum(v["cached_tokens"] for v in data.values())
        span = max(v["end"] for v in data.values()) / 1e9
        gauges = [g for g in gauges if g]
        assert all(r["cached_tokens"] % 256 == 0 for r in data.values())
        assert all(
            (r["cached_tokens_details"] or {}).get("device", 0) == r["cached_tokens"]
            for r in data.values()
        )
        summary = {
            "stage": stage,
            "trial": name,
            "group": "synthetic"
            if case.split("-")[0] in ("boundary", "fork", "tail")
            else "weka",
            "prompts": len(data),
            "inputs": n,
            "served": count,
            "native_pct": count / n * 100,
            "output": sum(v["completion_tokens"] for v in data.values()),
            "stops": sum(v["reason"] == "stop" for v in data.values()),
            "retracts": sum(v["num_retractions"] for v in data.values()),
            "seconds": span,
            "probes": len(gauges),
            "min_free_state": min(
                (g["mamba_available_tokens"] for g in gauges), default=None
            ),
            "min_free_kv": min(
                (g["kv_available_tokens"] for g in gauges), default=None
            ),
        }
        rows = []
        for t in plan:
            k = t["key"]
            ref = data[k]
            rows.append(
                dict(
                    stage=stage,
                    trial=name,
                    key=k,
                    sha256=t["sha256"],
                    prompt=t["n"],
                    actual=ref["cached_tokens"],
                    output=ref["completion_tokens"],
                    sent_ms=ref["sent"] / 1e6,
                    end_ms=ref["end"] / 1e6,
                    queue_ms=ref["queue_time"] * 1e3,
                    retractions=ref["num_retractions"],
                    **{
                        key: mean(d[k]["cached"] for d in runs)
                        for key, runs in draws.items()
                    },
                )
            )
        stats = []
        for key, runs in draws.items():
            bias, mismatch, seconds = metrics(runs, data)
            errors = [r for r in rows if r[key] != r["actual"]]
            stats.append(
                dict(
                    **summary,
                    method=key,
                    evidence="presealed" if key in models else "diagnostic",
                    predicted_pct=summary["native_pct"] + bias,
                    error_pp=abs(bias),
                    bias_pp=bias,
                    mismatch_pp=mismatch,
                    exact=len(data) - len(errors),
                    first=errors[0]["key"] if errors else "",
                    projected_seconds=seconds,
                    time_ape_pct=100 * abs(seconds / span - 1),
                    output_est=mean(
                        sum(r["out"] for r in draw.values()) for draw in runs
                    ),
                )
            )
        yield stats, rows
