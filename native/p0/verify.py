"""Verify the CPU fixtures from an evidence archive or fresh runner directories."""

import argparse
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parents[1] / "bridge"
POLICIES = ("lru", "slru", "tlru", "priority")


def pack(path):
    def read(name):
        return list(map(json.loads, (path / f"{name}.jsonl").read_text().splitlines()))

    metrics = json.loads((path / "metrics.json").read_text())
    fields = (
        "rid",
        "input_length",
        "output_length",
        "final_device_hit_len",
        "created_time",
        "queue_start",
        "last_event_time",
    )
    return {
        "completed": metrics["completed"],
        "exact": metrics["replay_exact_match_steps"],
        "miss": metrics["replay_miss_steps"],
        "request": [{k: r[k] for k in fields} for r in read("request")],
        "steps": [[r["requests"], r["forward_latency"]] for r in read("iteration")],
        "events": read("events") if (path / "events.jsonl").exists() else [],
    }


def check_common(row):
    reqs = row["request"]
    assert len({r["rid"] for r in reqs}) == len(reqs) == row["completed"]
    assert row["miss"] == 0 and row["exact"] == len(row["steps"])
    assert all(dt > 0 for _, dt in row["steps"])
    if not row["events"]:
        return
    events = row["events"]
    runtime = events[0]
    assert runtime["tree"] == "UnifiedRadixCache"
    assert runtime["backend"] == "UnifiedTreeCore"
    assert not runtime["has_result_queue"]
    launches = [e for e in events if e["event"] == "launch"]
    commits = [e for e in events if e["event"] == "commit"]
    assert len(launches) == len(row["steps"])
    for a, b in zip(launches, commits, strict=True):
        assert a["keys"] == b["keys"] and abs(a["ready"] - b["t"]) < 1e-9
        assert a["t"] <= a["ready"] and b["start"] <= b["t"]
    for e in events:
        if e["event"] == "select" and e["pending"]:
            assert e["start"] == e["t"]


def check_fork(row, hit):
    [(before, after)] = [
        (e["before"], e["after"])
        for e in row["events"]
        if e["event"] == "trim" and 3 < e["t"] < 4
    ]

    def nodes(path):
        depth, out = 0, {}
        for length, children, state, locks in path:
            depth += length
            out[depth] = (children, state, locks)
        return out

    old, new = nodes(before), nodes(after)
    assert old.keys() == new.keys()
    assert old[1024] == new[1024] == (1, True, 1)
    assert old[1536] == new[1536] == (0, True, 0)
    assert old[640][1] and new[640][1] == bool(hit)
    assert len(row["steps"]) == (7 if hit else 8)
    assert [r["final_device_hit_len"] for r in row["request"]] == [0, 0, 0, 1024, hit]
    return old


def check_clock(row, overlap, *, early=False):
    assert row["events"][0]["overlap"] == overlap
    assert len(row["steps"]) == 8 and all(dt == 0.005 for _, dt in row["steps"])
    for i, (r, n) in enumerate(zip(row["request"], (1, 2, 3, 1, 1), strict=True)):
        assert r["rid"] == str(i) and r["output_length"] == n
        assert r["created_time"] == 10 * i
        assert abs(r["queue_start"] - 10 * i - (1e-6 if i else 0)) < 1e-9
        assert abs(r["last_event_time"] - r["queue_start"] - 0.005 * n) < 1e-9
    concurrent = sum(e["pending"] > 0 for e in row["events"] if e["event"] == "launch")
    if early:
        decisions = [e for e in row["events"] if e["event"] == "early"]
        assert sum(e["taken"] and e["extend"] for e in decisions) == 5
        assert concurrent == 1
    else:
        assert concurrent == (3 if overlap else 0)


def check_pages(row):
    pages = [e for e in row["events"] if e["event"] == "pages"]
    assert [r["final_device_hit_len"] for r in row["request"]] == [
        0,
        256,
        256,
        512,
        256,
        256,
    ]
    assert [s for s, _ in row["steps"]] == [
        [[384, 0]],
        [[128, 256]],
        [[384, 256]],
        [[128, 512]],
        [[255, 256]],
        [[1, 511]],
        [[1, 512]],
        [[384, 256]],
    ]
    assert [(163840 - e["available"]) // 256 for e in pages] == [2, 2, 3, 3, 3, 3, 4, 5]
    for e, (shape, _) in zip(pages, row["steps"], strict=True):
        [(n, past)] = shape
        assert len(set(e["loc"])) == n == len(e["loc"])
        assert all(loc % 256 == (past + i) % 256 for i, loc in enumerate(e["loc"]))
    assert pages[4]["loc"][-1] + 1 == pages[5]["loc"][0]
    assert pages[5]["loc"][0] // 256 != pages[6]["loc"][0] // 256


def check_pressure(row, ref):
    reqs = {
        r["rid"].removeprefix("wk-"): [
            r["input_length"],
            r["output_length"],
            r["final_device_hit_len"],
            round(r["created_time"] * 1e9),
            round(r["last_event_time"] * 1e9),
        ]
        for r in row["request"]
    }
    assert reqs == ref["rows"]
    assert [s for s, _ in row["steps"]] == ref["shapes"]
    for shape, dt in row["steps"]:
        assert dt == (0.001 if shape[0][0] == 1 else 0.005)
    frees = [e for e in row["events"] if e["event"] == "free"]
    shift = frees[0]["node"] - ref["frees"][0][2]
    assert [[e["component"], e["units"], e["node"] - shift] for e in frees] == ref[
        "frees"
    ]
    return len(reqs), len(row["steps"]), len(frees)


def verify(rows):
    reference = json.loads((REF / "native.json").read_text())
    pressure = json.loads(gzip.decompress((REF / "pressure.json.gz").read_bytes()))
    for name, row in rows.items():
        try:
            check_common(row)
        except AssertionError as err:
            raise AssertionError(name) from err
    for v in ("g", "m"):
        q = rows[f"{v}-q-bridge"]
        glm = rows[f"{v}-glm-bridge"]
        assert q["request"] == reference["request"]
        assert q["steps"][-6][0] == [[192, 512]] and q["steps"][-5][0] == [[64, 704]]
        assert q["steps"] == [
            [r["requests"], r["forward_latency"]] for r in reference["iteration"]
        ]
        assert [r["final_device_hit_len"] for r in glm["request"]] == [
            0,
            0,
            512,
            1024,
            512,
            512,
        ]
        assert len(glm["steps"]) == 20 and glm["steps"][-5][0] == [[256, 512]]
        assert check_fork(rows[f"{v}-q-aligned"], 640)[640][0] == 2
        old = check_fork(rows[f"{v}-q-fork"], 0 if v == "g" else 640)
        assert old[640] == (1, True, 0) and old[641][:2] == (2, False)
        for mode in ("clock", "off", "off-buffer", "clockfix"):
            check_clock(rows[f"{v}-q-{mode}"], not mode.startswith("off"))
        check_clock(rows[f"{v}-glm-clock"], True)
        check_clock(rows[f"{v}-q-early"], True, early=True)
        check_pages(rows[f"{v}-glm-pages"])
        assert rows[f"{v}-q-clock"] == rows[f"{v}-q-clockfix"]
        for mode in ("q-off", "q-off-buffer", "q-early", "glm-clock"):
            assert rows[f"{v}-{mode}"]["request"] == rows[f"{v}-q-clock"]["request"]
            assert rows[f"{v}-{mode}"]["steps"] == rows[f"{v}-q-clock"]["steps"]
        for model, expected in (
            ("q", (1, 262144, 41, "ChainAllocator")),
            ("glm", (256, 163840, 128, "PagedTokenToKVPoolAllocator")),
        ):
            rt = rows[f"{v}-{model}-clock"]["events"][0]
            assert (
                rt["page"],
                rt["tokens"],
                rt["state_limit"],
                rt["allocator"],
            ) == expected
        counts = []
        for kind in ("equal", "mixed"):
            for policy in POLICIES:
                name = f"{v}-q-{kind}-{policy}"
                counts.append(check_pressure(rows[name], pressure[kind][policy]))
        print(v, "requests, steps, component frees", *map(sum, zip(*counts)))
    for key, row in rows.items():
        if key.startswith("g-") and key != "g-q-fork":
            other = rows["m-" + key[2:]]
            assert (
                row["request"] == other["request"] and row["steps"] == other["steps"]
            ), key
    g, m = (rows[f"{v}-q-fork"]["events"] for v in ("g", "m"))
    a, b = next((a, b) for a, b in zip(g[1:], m[1:]) if a != b)
    assert a["event"] == b["event"] == "trim" and a["before"] == b["before"]
    assert a["t"] == b["t"] == 3.005001
    for model, baseline in (("q", "q-mixed-lru"), ("glm", "glm-clock")):
        key = f"m-{model}-isolated"
        if key in rows:
            probe, base = rows[key], rows["m-" + baseline]
            assert (
                probe["request"] == base["request"] and probe["steps"] == base["steps"]
            )
            assert probe["events"][1:] == base["events"][1:]
    print("Native CPU checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    if args.runs:
        verify({p.name: pack(p) for p in args.runs.iterdir() if p.is_dir()})
    else:
        verify(json.loads(gzip.decompress((HERE / "cases.json.gz").read_bytes())))
