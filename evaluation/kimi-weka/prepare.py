"""Construct the frozen public workloads. No access to target server records."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from common import HERE, PANELS, RAW_HASH, SOURCES, load, require, sha, write_json
from sglang_simulator_agentx.trace import read_trace
from sglang_simulator_agentx.weka import convert_file


def from_raw(source, dest):
    """Optional rebuild from the pinned, uncompressed JSONL, including nested agents."""
    require(sha(source) == RAW_HASH, "Unexpected upstream Weka revision")
    dest.mkdir(parents=True, exist_ok=False)
    clean = dest / "agentx-weka-v7.json"
    convert_file(source, clean, panel="weka-062126-256k")
    _, grouped = corpus(clean)
    outputs = {}
    with source.open("rb") as stream:
        for i, line in enumerate(stream):
            raw = json.loads(line)
            turns = read_trace({"conversations": grouped[i]})
            records = {}
            m = g = 0
            for req in raw["requests"]:
                if req["type"] == "subagent":
                    for j, sub in enumerate(req["requests"]):
                        records[f"{i}/g{g}_{j}"] = sub
                    g += 1
                else:
                    records[f"{i}/m{m}"] = req
                    m += 1
            require(records.keys() == turns.keys(), f"Mismatch in tree {i}")
            for k, t in turns.items():
                r = records[k]
                require(t.tree == raw["id"] and t.blocks == tuple(r["hash_ids"])
                        and t.size == r["in"], f"Wrong prompt {k}")
                require(type(r["out"]) is int and r["out"] >= 0, f"Invalid count {k}")
                outputs[k] = r["out"]
    write_json(dest / "recorded.lengths.json", outputs)
    for name, expected in SOURCES.items():
        require(sha(dest / name) == expected, f"Rebuild mismatch in {name}")


def corpus(path):
    doc = load(path)
    require(doc["metadata"]["source_sha256"] == RAW_HASH, "Wrong source")
    grouped = defaultdict(list)
    for chain in doc["conversations"]:
        grouped[int(chain[0]["id"].split("/")[0])].append(chain)
    require(len(grouped) == 393 and len(doc["conversations"]) == 9602, "Incomplete corpus")
    return doc, grouped


def window(full, starts, serial=False):
    """Keep the original prompts. Reset the clocks for a controlled three-tree run."""
    result = []
    for j, (idx, offset) in enumerate(starts):
        root = f"{idx}/m{offset}"
        for i in range(4):
            t = full[f"{idx}/m{offset+i}"]
            require(t.session == full[root].session, t.key)
            edges = ()
            if i or (serial and j):
                edges = ((result[-1].key, "end", 10_000_000, "same" if i else "join"),)
            result.append(replace(
                t, root=result[0].key if serial and result else root,
                seq=i, floor=0 if serial else j*30_000_000, gap=0, edges=edges,
            ))
    return result


def build(dest):
    dest.mkdir(exist_ok=False, parents=True)
    for name, expected in SOURCES.items():
        with gzip.open(HERE / "inputs" / (name + ".gz"), "rb") as f:
            data = f.read()
        require(hashlib.sha256(data).hexdigest() == expected, f"Changed source {name}")
        (dest / name).write_bytes(data)
        del data
    doc, groups = corpus(dest / "agentx-weka-v7.json")
    lengths = load(dest / "recorded.lengths.json")
    require(len(lengths) == 68266, "Missing lengths")
    flat = {}
    for i in (38, 306, 142, 198, 156, 352, 117, 341, 364, 237, 74, 194):
        flat.update(read_trace({"conversations": groups[i]}))
    complete = [t for k, t in flat.items() if int(k.split("/")[0]) in (38, 306, 142)]
    selected = {"complete": complete}
    for name, n, roots in (("W3MP", 16, (198,156,352)), ("W4MP", 17, (117,341,364))):
        available = [t for k, t in flat.items() if int(k.split("/")[0]) in roots]
        selected[name] = sorted(available, key=lambda t: (t.floor, t.key))[:n]
    near = ((237, 7), (74, 8), (194, 9))
    selected["serial"] = window(flat, near, serial=True)
    selected["near"] = window(flat, near)
    selected["over"] = window(flat, ((198, 9), (156, 37), (352, 16)))
    require(tuple(selected) == PANELS, "Changed plan")
    prompts, budgets = {}, {}
    for name, ts in selected.items():
        prompts[name] = []
        budgets[name] = {}
        for t in ts:
            require(t.blocks == flat[t.key].blocks and t.size == flat[t.key].size, t.key)
            prompts[name].append({k: getattr(t, k) for k in (
                "key", "tree", "root", "session", "seq", "floor", "gap", "edges",
                "priority", "blocks",
            )})
            budgets[name][t.key] = lengths[t.key]
    write_json(dest / "prompts.json", prompts)
    write_json(dest / "budgets.json", budgets)
    print("Prepared", {k: len(v) for k, v in selected.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path, help="Fresh output directory")
    p.add_argument("--raw", type=Path, help="Optional: rebuild the two full files from traces.jsonl")
    args = p.parse_args()
    if args.raw:
        from_raw(args.raw, args.dest)
    else:
        build(args.dest)
