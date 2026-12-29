"""Export CPU shape estimates for SGLang Simulator's replay predictor.

One [phase, [[extend_length, past_kv_length], ...]] per line. Each native
key omits phase, so single-token-only prefills must not enter this table.
"""

import argparse
import json
from pathlib import Path

from sglang_simulator_agentx.cost import CHUNK, decode_ns, prefill_ns
from sglang_simulator_agentx.trace import DATA, load


def batch_ns(profile, phase, requests):
    if not 1 <= len(requests) <= 2:
        raise ValueError("Expected a nonempty single-worker batch of up to two")
    for extra, past in requests:
        if type(extra) is not int or type(past) is not int or extra < 1 or past < 0:
            raise ValueError("Invalid batch shape")
    length = sum(q for q, _ in requests)
    if phase == "decode" and length == len(requests):
        return decode_ns(profile, [past for _, past in requests])
    if phase == "extend" and len(requests) < length <= CHUNK:
        return sum(prefill_ns(profile, p, q) for q, p in requests)
    raise ValueError("Ambiguous or unsupported shape for replay")


def replay_table(profile, batches):
    table = {}
    for phase, requests in batches:
        seconds = batch_ns(profile, phase, requests) / 1e9
        table[json.dumps(sorted(requests))] = seconds
    if not table:
        raise ValueError("Expected at least one batch")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("shapes", type=Path)
    parser.add_argument("--profile", type=Path, default=DATA / "profile.json")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    doc = load(args.profile)
    with args.shapes.open(encoding="utf-8") as rows:
        table = replay_table(doc.get("profile", doc), map(json.loads, rows))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(table, out, indent=2)
