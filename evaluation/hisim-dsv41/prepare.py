"""Select four linked Weka turns per tree, with distinct trees and positive archived out."""

from pathlib import Path
import json, sys, random, hashlib
from itertools import takewhile

root = Path(__file__).resolve().parent
pub = root.parents[1]
sys.path.insert(0, str(pub / "src"))
from sglang_simulator_agentx.trace import load, read_trace, token_digest

inputs = pub / "evaluation/kimi-weka/inputs"
lens = load(inputs / "recorded.lengths.json.gz")
doc = load(inputs / "agentx-weka-v7.json.gz")
turns = read_trace(doc)


def lcp(a, b):
    return (
        sum(1 for _ in takewhile(lambda p: p[0] == p[1], zip(a.blocks, b.blocks))) * 64
    )


groups_by_type = []
used = set()
for target in (94000, 30500):
    choices = {}
    for c in doc["conversations"]:
        if c[0]["tree"] in used:
            continue
        for i in range(len(c) - 3):
            w = c[i : i + 4]
            if abs(w[0]["prompt_tokens"] - target) > 20000 or not all(
                0 < lens[a["id"]] <= 384 for a in w
            ):
                continue
            ts = [turns[a["id"]] for a in w]
            t = ts[0]
            if not all(
                a.size >= b.size
                and lcp(b, a) >= b.size - 256
                and lcp(t, a) >= t.size - 256
                for a, b in zip(ts[1:], ts)
            ):
                continue
            score = (abs(t.size - target) + max(0, ts[-1].size - t.size - 3000), t.key)
            if t.tree not in choices or score < choices[t.tree][0]:
                choices[t.tree] = score, ts
    group = [g for _, g in sorted(choices.values())[:32]]
    print(
        target,
        len(choices),
        len(group),
        min(t[0].size for t in group),
        max(t[0].size for t in group),
        flush=True,
    )
    assert len(group) == 32
    used.update(g[0].tree for g in group)
    random.Random(320270102 + target).shuffle(group)
    groups_by_type.append(group)
groups = [g for pair in zip(*groups_by_type) for g in pair]
schedule = []
for step in range(4):
    for i in range(0, 64, 8):
        schedule.append(
            [
                (j, step, ("load", "second", "third", "fourth")[step])
                for j in range(i, i + 8)
            ]
        )
plan = []
prev = []
for wave, trio in enumerate(schedule):
    rows = []
    for pos, (gi, step, phase) in enumerate(trio):
        a = groups[gi][step]
        rows.append(
            dict(
                key=a.key,
                tree=a.tree,
                session=a.session,
                slot=gi,
                phase=phase,
                wave=wave,
                n=a.size,
                blocks=a.blocks,
                outputs=[lens[a.key]],
                sha256=token_digest(a.tokens()),
                start=pos * 8000000,
                wait=[[k, 10000000 + pos * 8000000] for k in prev],
            )
        )
    plan.extend(rows)
    prev = [a["key"] for a in rows]
assert len(set(a["key"] for a in plan)) == len(plan)
dist = [
    sum(a["n"] // 256 * 256 for a in plan[i - 63 : i]) for i in range(64, len(plan))
]
print(
    "dist",
    min(dist),
    max(dist),
    sum(3800000 <= n <= 4200000 for n in dist),
    [sum(r["n"] // 256 * 256 for r in plan[i : i + 64]) for i in range(0, 256, 64)],
)
data = dict(
    blobs=load(pub / "evaluation/hisim-glm53/upstream.json"), cases={"pressure": plan}
)
b = json.dumps(data, separators=(",", ":")).encode()
with (Path.cwd() / "plan.json").open("xb") as f:
    f.write(b)
print(
    "requests,input,output,plan hash",
    len(plan),
    sum(r["n"] for r in plan),
    sum(r["outputs"][0] for r in plan),
    hashlib.sha256(b).hexdigest(),
)
