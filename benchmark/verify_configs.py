"""Replay the public Qwen panels from resolved SRT settings, then pair."""

import argparse
import hashlib
from pathlib import Path

from evaluate import ROOT, save

from sglang_simulator_agentx.cache import POLICIES, CacheLayout
from sglang_simulator_agentx.cli import forecast
from sglang_simulator_agentx.metrics import score
from sglang_simulator_agentx.server_config import resolve
from sglang_simulator_agentx.trace import DATA, load, read_trace

CONFIG = ROOT.parent / "examples" / "cache"


def verify(out, disable_overlap=False):
    server = load(CONFIG / "qwen-server.json")
    model = load(CONFIG / "qwen.json")
    config = resolve(model, server, load(DATA / "profile.json"))
    if disable_overlap:
        # Isolate scan timing, leaving tracking buffers and pool units fixed.
        config["profile"]["overlap"] = False
        frozen = load(ROOT / "predictions.json")
    sizes = [
        resolve(model, dict(server, max_mamba_cache_size=n))["capacity"]
        for n in (41, 70, 149)
    ]
    out.mkdir(parents=True)
    save(out / "resolved.json", config)
    for wave in ("W3", "W4", "W5"):
        pools = sizes if wave == "W5" else sizes[:1]
        inputs = sorted((ROOT / "inputs").glob(wave + "*.json.gz"))
        assert len(inputs) == 4
        predictions = []
        for path in inputs:
            pred = forecast(
                read_trace(load(path)),
                pools,
                POLICIES,
                seeds=8,
                slots=config["slots"],
                schedule_policy=config["schedule_policy"],
                profile=config["profile"],
                layout=CacheLayout(**config["layout"]),
            )
            save(out / path.stem, pred)
            if disable_overlap:
                digest = hashlib.sha256((out / path.stem).read_bytes()).hexdigest()
                if digest != frozen[path.stem]:
                    raise ValueError(f"Changed prediction {path.stem}")
            predictions.append(pred)
        result = score(
            predictions,
            [load(ROOT / "references" / p.name) for p in inputs],
            pools,
            traces=(read_trace(load(p)) for p in inputs),
        )
        save(out / f"{wave}-score.json", result)
        print(wave, result["inputs_verified"], result["mae_pp"], result["worst_pp"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--disable-overlap", action="store_true")
    args = parser.parse_args()
    verify(args.out, args.disable_overlap)
