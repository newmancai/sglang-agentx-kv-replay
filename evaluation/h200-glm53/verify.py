"""Reproduce the H200 LRU comparison with the in-tree CPU simulator."""

import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = ROOT / "examples" / "cache"
sys.path[:0] = [str(HERE), str(ROOT / "src")]

from sglang_simulator_agentx.trace import load

PANELS = {
    "final": (
        "forks-serial",
        "mixed-serial",
        "mixed-parallel",
        "churn-serial",
        "churn-parallel",
    ),
    "short": ("short-serial", "short-parallel"),
    "long": ("long-serial", "long-parallel"),
}


def predict(path):
    """Read only anonymous inputs, published ceilings and independent timings."""
    from forecast import SEEDS, hardware_cost, prepare, request_plan
    from sglang_simulator_agentx.cache import CacheLayout
    from sglang_simulator_agentx.engine import simulate
    from sglang_simulator_agentx.server_config import resolve
    from sglang_simulator_agentx.trace import DATA

    if path.exists():
        raise FileExistsError(path)
    model = load(CONFIG / "glm.json")
    server = load(CONFIG / "glm-server.json")
    costs = hardware_cost(HERE / "calibration.jsonl")
    cases = {}
    for panel, names in PANELS.items():
        cap = 512 if panel == "long" else 96
        bank = list(range(1, cap + 1))
        profile = dict(load(DATA / "profile.json"), **costs, max_new_tokens=cap)
        profile.update(lengths={"all": bank}, short_roots=bank, cadence=None)
        config = resolve(model, server, profile)
        layout = CacheLayout(**config["layout"])
        for name in names:
            turns = prepare(name)
            draws = []
            for seed in SEEDS:
                rows, _ = simulate(
                    turns,
                    config["profile"],
                    config["capacity"],
                    config["policies"],
                    seed,
                    config["slots"],
                    layout=layout,
                    schedule_policy=config["schedule_policy"],
                )
                draws.append({r["key"]: r for r in rows["lru"]})
            cases[name] = {"plan": request_plan(turns), "draws": draws}
    with path.open("x", encoding="utf-8") as stream:
        json.dump(cases, stream, separators=(",", ":"))


def check_files():
    for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name


def close(actual, expected):
    return math.isclose(float(actual), float(expected), abs_tol=1e-8, rel_tol=1e-12)


def check_table(name, rows, *, diagnostics):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        saved = list(csv.DictReader(stream))
    if name == "scores.csv" and not diagnostics:
        saved = [r for r in saved if r["evidence"] == "presealed"]
    for row, expected in zip(rows, saved, strict=True):
        for key, value in row.items():
            if isinstance(value, float):
                assert close(value, expected[key]), (row["trial"], key)
            else:
                assert str(value if value is not None else "") == expected[key], key


def check_stages(*, diagnostics=False, fresh=None):
    from compare import write_csv
    from review import STAGES, check_seals, results

    check_seals()
    scores, paired = [], []
    for stage in STAGES:
        for stats, rows in results(*stage, diagnostics=diagnostics, fresh=fresh):
            scores.extend(stats)
            paired.extend(rows)
    assert len(paired) == 460
    assert len({(r["stage"], r["trial"], r["key"]) for r in paired}) == 460
    if fresh is not None:
        dest = fresh / "rescored"
        dest.mkdir()
        fields = dict.fromkeys(k for row in paired for k in row)
        write_csv(dest / "paired.csv", [fields | row for row in paired])
        write_csv(dest / "scores.csv", scores)
        print(
            f"{len(paired)} fresh requests, {len(scores)} frozen-method scores in {dest}"
        )
        return
    check_table("paired.csv", paired, diagnostics=diagnostics)
    check_table("scores.csv", scores, diagnostics=diagnostics)
    print(f"{len(paired)} paired requests, {len(scores)} score rows verified")


def request_rows(name, case, data):
    for item in case["plan"]:
        key = item["key"]
        ref = data[key]
        draws = [draw[key] for draw in case["draws"]]
        hits = [r["cached"] for r in draws]
        yield {
            "trial": name,
            "key": key,
            "input_tokens": ref["prompt_tokens"],
            "server_hit": ref["cached_tokens"],
            "predicted_hit": mean(hits),
            "delta": mean(hits) - ref["cached_tokens"],
            "min_hit": min(hits),
            "max_hit": max(hits),
            "server_output": ref["completion_tokens"],
            "predicted_output": mean(r["out"] for r in draws),
            "client_sent_ms": ref["sent"] / 1e6,
            "client_end_ms": ref["end"] / 1e6,
            "server_queue_ms": ref["queue_time"] * 1e3,
            "predicted_sent_ms": mean(r["sent"] for r in draws) / 1e6,
            "predicted_end_ms": mean(r["end"] for r in draws) / 1e6,
            "input_sha256": item["sha256"],
        }


def score(path):
    from compare import validate
    from forecast import SEEDS
    from postmortem import metrics
    from review import frozen, trials_for

    cases = load(path)
    archived = load(HERE / "archive" / "resolved.json.gz")
    assert (
        set(cases) == set(archived) == {n for names in PANELS.values() for n in names}
    )
    with (ROOT / "docs" / "cache-regression.csv").open(encoding="utf-8-sig") as stream:
        table = {r["panel"]: r for r in csv.DictReader(stream) if r["model"] == "glm"}
    errors, mismatches, times, rows = [], [], [], []
    requests = tokens = 0
    for panel, names in PANELS.items():
        trials = trials_for(panel + "-midpoint", [panel])
        original = frozen(panel + "-uniform")["cases"]
        assert set(names) == set(trials) == set(original)
        for name, (data, _, config) in trials.items():
            assert config == load(CONFIG / "glm-server.json")
            case = cases[name]
            assert case["plan"] == original[name]["plan"] == archived[name]["plan"]
            validate(data, case["plan"])
            draws = case["draws"]
            assert len(draws) == len(SEEDS) == 8
            assert draws == archived[name]["draws"], name
            for new, old in zip(draws, original[name]["draws"], strict=True):
                assert set(new) == set(old) == set(data)
                for key in data:
                    assert new[key]["cached"] == old[key]["cached"], (name, key)
                    assert new[key]["out"] == old[key]["out"], (name, key)
            delta, mismatch, span = metrics(draws, data)
            rows.extend(request_rows(name, case, data))
            inputs = sum(r["prompt_tokens"] for r in data.values())
            native = 100 * sum(r["cached_tokens"] for r in data.values()) / inputs
            measured = max(r["end"] for r in data.values()) / 1e9
            r = table[name]
            assert inputs == int(r["input_tokens"])
            assert close(native, r["native_pct"]) and close(
                native + delta, r["resolved_pct"]
            )
            assert close(abs(delta), r["resolved_abs_pp"])
            assert close(mismatch, r["resolved_request_abs_pp"])
            requests += len(data)
            tokens += inputs
            errors.append(abs(delta))
            mismatches.append(mismatch)
            times.append(100 * abs(span / measured - 1))
            print(
                f"{name:16s} server {native:7.3f}%  CPU {native + delta:7.3f}%  |e| {abs(delta):7.3f} pp"
            )
    assert (requests, tokens) == (156, 8264768)
    check_table("final.csv", rows, diagnostics=False)
    print(
        f"{requests} requests, {tokens} inputs, {requests * len(SEEDS)} paired samples"
    )
    print(
        f"MAE {mean(errors):.3f} pp, max {max(errors):.3f} pp, "
        f"request mismatch {mean(mismatches):.3f} pp, time MAPE {mean(times):.3f}%"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--predict", type=Path, help="write CPU predictions to a new file"
    )
    group.add_argument("--score", type=Path, help="check an existing prediction file")
    group.add_argument(
        "--rescore", type=Path, help="score a separate directory of fresh client trials"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O")
    if args.predict:
        predict(args.predict)
        return
    if args.rescore:
        check_files()
        check_stages(fresh=args.rescore)
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = args.score or Path(tmp) / "predictions.json"
        if not args.score:
            predict(path)
        check_files()
        check_stages()
        score(path)


if __name__ == "__main__":
    main()
