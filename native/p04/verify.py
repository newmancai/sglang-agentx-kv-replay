"""Recheck a CPU/GPU pair and the causal fixtures without importing SGLang."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
NS = 10**9


def read(directory, name):
    return list(map(json.loads, (directory / f"{name}.jsonl").read_text().splitlines()))


def pack(path):
    metrics = path / "metrics.json"
    row = {"request": read(path, "request")}
    if (path / "events.jsonl").exists():
        row["events"] = read(path, "events")
    if metrics.exists():
        m = json.loads(metrics.read_text())
        assert len(row["request"]) == m["completed"]
        row["steps"] = [
            [s["requests"], s["forward_latency"]] for s in read(path, "iteration")
        ]
        if "events" in row:
            assert m["replay_miss_steps"] == 0
            assert m["replay_exact_match_steps"] == len(row["steps"])
        else:
            row["flow"] = read(path, "flow")
            row["outputs"] = m["total_output"]
    return row


def compare(cpu, gpu):
    def fields(row):
        return [
            (r["rid"], r["input_length"], r["output_length"], r["final_device_hit_len"])
            for r in row["request"]
        ]

    assert fields(cpu) == fields(gpu)
    a, b = cpu["events"], gpu["events"]
    assert a[0]["core"] == "RustUnifiedTreeCore"
    assert a[0]["page"] == 16 and a[0]["tokens"] == 8192
    assert a[0]["pool"] == "PagedTokenToKVPoolAllocator"
    reordered = 0
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        if left == right:
            continue
        # One upstream DeviceFrees is a map. Keep vector, step and page order.
        if (
            left["event"] == right["event"] == "evict"
            and {k: v for k, v in left.items() if k != "order"}
            == {k: v for k, v in right.items() if k != "order"}
            and Counter(left["order"])
            == Counter(right["order"])
            == Counter(left["freed"].keys())
        ):
            reordered += 1
            continue
        raise AssertionError((i, left["event"], right["event"]))
    counts = Counter(x["event"] for x in a)
    assert counts["batch"] == counts["commit"] == len(cpu["steps"]) == 37
    assert counts["match"] == 31 and counts["evict"] == 32 and counts["release"] == 42
    assert sum(len(e.get("slots", [])) for e in a) == 19393
    assert sum(len(g) for e in a for g in e.get("pages", [])) == 789
    freed = Counter()
    for e in a:
        for key, groups in e.get("freed", {}).items():
            freed[key] += sum(map(len, groups))
    assert freed == {"FULL": 10656, "MAMBA": 26}
    assert all(dt == 0.005 for _, dt in cpu["steps"])
    matches = {e["key"]: e for e in a if e["event"] == "match"}
    assert (matches["5"]["full"], matches["5"]["restored"]) == (496, 448)
    assert matches["20"]["full"] == 624 and matches["20"]["restored"] == 0
    assert all(
        bool(v["restored"]) == (v["source"] is not None) for v in matches.values()
    )
    p, q = [
        e["slots"][0] for e in a if e.get("keys") == ["4"] and e.get("mode") == "DECODE"
    ]
    assert p % 16 == 15 and q % 16 == 0 and p // 16 != q // 16
    print("paired", len(a), "events,", reordered, "component order differences")


def check_flow(row):
    sent, done = {}, {}
    reqs = {r["rid"]: r for r in row["request"]}
    assert len(reqs) == len(row["request"])
    assert sum(e["event"] == "runtime" for e in row["flow"]) == 1
    for e in row["flow"]:
        kind = e["event"]
        if kind == "runtime":
            assert e["core"] == "RustUnifiedTreeCore"
        if kind == "sent":
            k = e["key"]
            assert k not in sent and e["due"] <= e["entered"]
            assert reqs[k]["input_length"] == e["size"]
            assert round(reqs[k]["created_time"] * NS) == e["due"]
            sent[k] = e
        if kind == "launch":
            for k, b in zip(e["keys"], e["budget"], strict=True):
                assert (
                    k in sent
                    and b == sent[k]["limit"]
                    and e["at"] >= sent[k]["entered"]
                )
        if kind == "sample":
            assert e["key"] in sent and e["key"] not in done
        if kind == "end":
            k = e["key"]
            assert k in sent and k not in done and e["at"] >= sent[k]["entered"]
            req = reqs[k]
            assert (
                req["output_length"] == len(req["gen_token_latencies"]) == e["outputs"]
            )
            assert round(req["last_event_time"] * NS) == e["at"]
            assert req["final_device_hit_len"] == e["hit"]
            done[k] = e
    assert sent.keys() == done.keys() == reqs.keys()
    assert sum(e["outputs"] for e in done.values()) == row["outputs"]
    assert all(dt == 0.005 for _, dt in row["steps"])
    return sent, done


def divergence(a, b, *, legacy=False):
    assert b["request"][4]["first_token"] == 1203
    left, right = next((x, y) for x, y in zip(a["events"], b["events"]) if x != y)
    assert (
        left["key"] == right["key"] == "5"
        and left["event"] == right["event"] == "match"
    )
    assert [(e["full"], e["restored"]) for e in (left, right)] == [
        (496, 448),
        (512, 512),
    ]
    if not legacy:
        assert left["source"] == 9 and right["source"] == 8
        assert [
            len(
                next(
                    e["slots"]
                    for e in row["events"]
                    if e["event"] == "batch" and e["keys"] == ["5"]
                )
            )
            for row in (a, b)
        ] == [192, 128]
    assert [
        sum(r["final_device_hit_len"] for r in row["request"]) for row in (a, b)
    ] == [1600, 1664]
    print("expected divergence reproduced at request 5")


def verify(data):
    compare(data["cpu"], data["gpu"])
    compare(data["first-cpu"], data["first-gpu"])
    assert data["gpu"]["request"][4]["first_token"] == 1203
    for name in ("first-cpu", "first-gpu", "repeat-cpu"):
        for a, b in zip(data["cpu"]["events"], data[name]["events"], strict=True):
            assert {k: v for k, v in a.items() if k != "order"} == {
                k: v for k, v in b.items() if k != "order"
            }
    divergence(data["repeat-cpu"], data["repeat-gpu"])
    divergence(data["early-repeat-cpu"], data["early-repeat-gpu"], legacy=True)
    row = data["retract"]
    _, done = check_flow(row)
    resumed = [
        (e["key"], e["committed"]) for e in row["flow"] if e["event"] == "resume"
    ]
    assert resumed == [("0/b", 8)] and done["0/b"]["outputs"] == 16
    samples = [
        e["token"]
        for e in row["flow"]
        if e["event"] == "sample" and e["key"] == "0/b" and e["pos"] == 9
    ]
    assert len(samples) == 2 and samples[0] == samples[1]
    print("retraction after 8, same sample at 9, one finish at 16")
    for before, after in zip(
        data["old-clock"]["request"][:2], data["32"]["request"][:2], strict=True
    ):
        assert len(before["gen_token_latencies"]) == after["output_length"] + 1
        assert (
            round((before["last_event_time"] - after["last_event_time"]) * NS)
            == 5000000
        )
    for i in ("0", "1"):
        assert data["seed" + i] == data["live" + i] == data["private" + i]
    for key in ("32", "512"):
        assert data[key] == data["live" + key]
    for key in ("32", "512", "ignore", "seed0", "seed1"):
        assert data[key] == data["staged-" + key], key
    for key in ("seed0", "seed1", "cap512", "32", "512", "ignore"):
        row = data[key]
        sent, done = check_flow(row)
        if key in ("32", "512", "ignore"):
            assert sent["0/b"]["due"] == sent["0/a"]["due"] == 0
            assert sent["0/c"]["due"] == max(
                done["0/a"]["at"] + 10000000, done["0/b"]["at"]
            )
            if key == "ignore":
                assert all(
                    e["outputs"] == 8 and e["reason"] == "FINISH_LENGTH"
                    for e in done.values()
                )
            else:
                assert done["0/a"]["outputs"] == int(key)
        else:
            assert len(done) == 22 and sum(e["size"] for e in sent.values()) == 1433856
            for k, e in sent.items():
                assert [e["digest"], e["due"]] == data["calendar"][key][k]
        print(key, len(sent), "requests,", row["outputs"], "committed tokens")
    short, long = data["32"]["flow"], data["512"]["flow"]
    x, y = next((x, y) for x, y in zip(short, long) if x != y)
    assert x["event"] == y["event"] == "sample" and x["key"] == y["key"] == "0/a"
    assert x["pos"] == y["pos"] == 32 and x["token"] == 248044 != y["token"]
    print("first control difference at sample 32")
    diffs = [
        abs(v[1] - data["calendar"]["seed1"][k][1])
        for k, v in data["calendar"]["seed0"].items()
    ]
    assert sum(bool(v) for v in diffs) == 14 and max(diffs) == 18352001000
    print("14 changed deadlines, largest delta", max(diffs) / NS, "seconds")
    sent, done = check_flow(data["history"])
    for i, lag in [(1, 7000000), (2, 13000000)]:
        assert sent[f"0/m{i}"]["due"] == done[f"0/m{i - 1}"]["at"] + lag
    assert [v["size"] for v in sent.values()] == [512, 576, 640]
    print("recorded conversation, two tool gaps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pair", type=Path, nargs=2, metavar=("CPU", "GPU"))
    modes.add_argument("--repeat", type=Path, nargs=2, metavar=("CPU", "GPU"))
    modes.add_argument("--flow", nargs=2, metavar=("CASE", "DIRECTORY"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    if args.pair:
        compare(*(pack(path) for path in args.pair))
    elif args.repeat:
        divergence(*(pack(path) for path in args.repeat))
    else:
        evidence = json.loads(gzip.decompress((HERE / "evidence.json.gz").read_bytes()))
        if args.flow:
            name, path = args.flow
            row = pack(Path(path))
            check_flow(row)
            assert row == evidence[name], name
            print(name, "matches offline evidence")
        else:
            verify(evidence)
