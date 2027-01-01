import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

from sglang_simulator_agentx.cli import main
from sglang_simulator_agentx.clock import Calendar
from sglang_simulator_agentx.trace import load, read_trace
from sglang_simulator_agentx.weka import convert_file

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "weka.jsonl"


def request(t, blocks, api=0.1, model="a"):
    return {
        "t": t,
        "type": "s",
        "model": model,
        "in": len(blocks) * 64,
        "hash_ids": blocks,
        "api_time": api,
    }


def project(tmp_path, rows):
    tree = {"id": "test", "block_size": 64, "hash_id_scope": "local", "requests": rows}
    src = tmp_path / "raw.jsonl"
    src.write_text(json.dumps(tree), encoding="utf-8")
    dst = tmp_path / "panel.json"
    convert_file(src, dst)
    return read_trace(load(dst))


def test_overlap_and_tool_timer(tmp_path):
    dst = tmp_path / "all.json"
    assert convert_file(EXAMPLE, dst) == (2, 3, 5)
    doc = load(dst)
    assert (
        doc["metadata"]["source_sha256"]
        == hashlib.sha256(EXAMPLE.read_bytes()).hexdigest()
    )
    turns = read_trace(doc)
    a, child, b = (turns[k] for k in ("0/m0", "0/g0_0", "0/m1"))
    assert child.edges == ((a.key, "sent", 100_000_000, "spawn"),)
    assert b.gap == 450_000_000 and b.floor == 650_000_000
    assert (child.key, "end", 0, "join") in b.edges
    assert a.tokens() == b.tokens()[:128]
    assert a.tokens()[:64] != turns["1/m0"].tokens()
    # The recorded floor includes tool time. Fast completions do not add it twice.
    one = {r.key: r for r in (a, child, b)}
    cal = Calendar(one)
    assert cal.pop() == (0, a.key)
    cal.notify(a.key, "sent", 0, one)
    assert cal.pop() == (100_000_000, child.key)
    cal.notify(a.key, "end", 200_000_000, one)
    assert not cal.ready
    cal.notify(child.key, "end", 500_000_000, one)
    assert cal.pop() == (650_000_000, b.key)


def test_flat_fork_and_compaction(tmp_path):
    turns = project(
        tmp_path,
        [
            request(0, [1, 2]),
            request(1, [1, 3]),
            request(2, [1, 2, 4]),
            request(3, [1, 2, 5]),
        ],
    )
    root, fork, resume, compact = (turns[f"0/m{i}"] for i in range(4))
    assert root.session == resume.session == compact.session != fork.session
    assert compact.gap == 900_000_000
    assert (root.key, "end", 0, "parent_eof") in fork.edges
    assert (fork.key, "end", 0, "frontier") in resume.edges
    assert (fork.key, "end", 0, "join") in resume.edges


def test_concurrent_extensions_and_background(tmp_path):
    turns = project(
        tmp_path,
        [
            request(0, [1], 2),
            request(1, [1, 2], 4),
            request(2, [1, 3]),
            request(3, [1, 3, 4], model="worker"),
        ],
    )
    assert len({t.session for t in turns.values()}) == 3
    assert turns["0/m1"].edges == (("0/m0", "sent", 1_000_000_000, "spawn"),)
    assert turns["0/m2"].edges == (("0/m0", "end", 0, "same"),)


def test_nested_scope_and_delayed_join(tmp_path):
    sub = {
        "type": "subagent",
        "t": 1,
        "duration_ms": 2000,
        "requests": [request(1, [7]), request(1.5, [7, 2], model="b")],
    }
    turns = project(
        tmp_path, [request(0, [0]), sub, request(2, [0, 1]), request(3, [0, 1, 2])]
    )
    assert ("0/g0_0", "end", 0, "frontier") in turns["0/g0_1"].edges
    assert not any(x[-1] == "join" for x in turns["0/m1"].edges)
    assert {p for p, _, _, kind in turns["0/m2"].edges if kind == "join"} == {
        "0/g0_0",
        "0/g0_1",
    }


def test_outputs_are_private(tmp_path):
    rows = [request(0, [0]), request(1, [0, 1])]
    original = project(tmp_path, rows)
    (tmp_path / "panel.json").unlink()
    for r in rows:
        r.update(out=8192, ttft=0.5, cached_tokens=64, text="secret", output_ids=[5])
    assert project(tmp_path, rows) == original
    text = (tmp_path / "panel.json").read_text()
    assert not any(
        s in text
        for s in ('"out"', "secret", "ttft", "api_time", "cached_tokens", "output_ids")
    )


def test_cli_selected_gzip(tmp_path, monkeypatch):
    src = tmp_path / "traces.jsonl.gz"
    src.write_bytes(gzip.compress(EXAMPLE.read_bytes()))
    dst = tmp_path / "panel.json.gz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agentx-sim",
            "convert",
            str(src),
            "--trees",
            "1",
            "0",
            "--priorities",
            "3",
            "7",
            "--panel",
            "demo",
            "-o",
            str(dst),
        ],
    )
    main()
    doc = load(dst)
    assert doc["metadata"]["panel"] == "demo"
    assert (
        doc["metadata"]["source_sha256"]
        == hashlib.sha256(EXAMPLE.read_bytes()).hexdigest()
    )
    assert [c[0]["priority"] for c in doc["conversations"]] == [3, 7, 7]
    assert next(iter(read_trace(doc))) == "1/m0"
    saved = dst.read_bytes()
    with pytest.raises(FileExistsError):
        convert_file(src, dst)
    assert dst.read_bytes() == saved


@pytest.mark.parametrize(
    "trees,priorities",
    [([1, 1], None), ([-1], None), ([1, 2], None), ([1], [0, 1]), (None, [1])],
)
def test_invalid_selection_is_atomic(tmp_path, trees, priorities):
    dst = tmp_path / "invalid.json"
    with pytest.raises(ValueError):
        convert_file(EXAMPLE, dst, trees=trees, priorities=priorities)
    assert not dst.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"in": 1},
        {"hash_ids": []},
        {"t": -1},
        {"api_time": float("nan")},
        {"type": "unknown"},
    ],
)
def test_bad_request_rejects_the_whole_file(tmp_path, change):
    tree = json.loads(EXAMPLE.read_bytes().splitlines()[0])
    tree["id"] = "bad"
    tree["requests"][0].update(change)
    src = tmp_path / "raw.jsonl"
    src.write_bytes(EXAMPLE.read_bytes().rstrip() + b"\n" + json.dumps(tree).encode())
    with pytest.raises(ValueError, match="Weka tree 2"):
        convert_file(src, tmp_path / "invalid.json.gz")
    assert not (tmp_path / "invalid.json.gz").exists()
