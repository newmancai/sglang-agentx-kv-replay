"""Stable, shared request representation for two independent replay processes."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
sys.path.insert(0, str(SRC))

from sglang_simulator_agentx.trace import Turn, load, token_digest  # noqa: E402

PANELS = ("complete", "W3MP", "W4MP", "serial", "near", "over")
SOURCES = {
    "agentx-weka-v7.json": "8bb5145a142f059b7866f0bd8d534aa1f53e472e562c0037aeb559cc3914e21d",
    "recorded.lengths.json": "6506363aba48bb22840243a5f3d88e0126fa4176a95bdabe179efa26e6e9828f",
}
RAW_HASH = "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    data = json.dumps(obj, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    with Path(path).open("xb") as f:
        f.write((data + "\n").encode())


def read_panel(inputs, name):
    """No target observations. The counts were recorded in the public source."""
    require(name in PANELS, "Unknown case")
    rows = load(inputs / "prompts.json")[name]
    lengths = load(inputs / "budgets.json")[name]
    ts = {}
    for r in rows:
        key = r["key"]
        require(key not in ts and set(r) == {
            "key", "tree", "root", "session", "seq", "floor", "gap", "edges",
            "priority", "blocks",
        }, f"Invalid record {key}")
        t = Turn(**{**r, "edges": tuple(map(tuple, r["edges"])), "blocks": tuple(r["blocks"])})
        n = lengths[key]
        require(type(n) is int and 0 < n and t.size + n <= 196606 and t.size <= 196602, key)
        ts[key] = t
    require(ts.keys() == lengths.keys(), "Unpaired stop counts")
    for t in ts.values():
        require(t.root in ts and all(e[0] in ts for e in t.edges), f"Orphan {t.key}")
    return ts, lengths
