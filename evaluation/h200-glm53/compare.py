"""Blind pairing first. True stop counts may only be used in postmortem.py."""

import csv
import json


def read_trials(files, seal):
    by_trial = {}
    for src in files:
        config = None
        current = None
        for line in src.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "config" in r:
                assert config is None
                config = r["config"]
                continue
            name = r["trial"]
            if "seal" in r:
                assert config and current is None and r["seal"] == seal
                assert name not in by_trial and r["flushed"]
                current = name
                count = r["count"]
                data, gauges = {}, []
            elif "done" in r:
                assert name == current and r["done"] == len(data) == count
                assert r["span_ns"] == max(t["end"] for t in data.values())
                by_trial[name] = data, gauges, config
                current = None
            elif "pools" in r:
                assert name == current
                gauges.append(r["pools"])
            else:
                assert current is not None and name == current and r["key"] not in data
                data[r["key"]] = r
        assert config is not None
        assert current is None, f"Incomplete trial in {src}"
    return by_trial


def validate(data, plan):
    assert len(data) == len(plan) and set(data) == {t["key"] for t in plan}
    for t in plan:
        r = data[t["key"]]
        assert r["prompt_tokens"] == t["n"] and r["sha256"] == t["sha256"]
        due = max([t["start"]] + [data[p]["end"] + lag for p, lag in t["wait"]])
        assert r["end"] > r["sent"] >= r["due"] == due
        assert 0 <= r["cached_tokens"] < r["prompt_tokens"]
        assert 0 < r["completion_tokens"] <= r["cap"]
        assert r["reason"] in ("length", "stop")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
