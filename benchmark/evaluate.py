"""Keep CPU predictions and evaluation-only measurements in separate steps."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from sglang_simulator_agentx.cli import forecast
from sglang_simulator_agentx.metrics import score
from sglang_simulator_agentx.trace import load, read_trace

ROOT = Path(__file__).resolve().parents[1] / "evaluation"
POOLS = [4041818112, 4608417792, 6151913472]


def save(path, doc):
    with path.open("x", encoding="utf8", newline="\n") as out:
        json.dump(doc, out, allow_nan=False, separators=(",", ":"))


def evaluate(wave, output, verify):
    files = sorted((ROOT / "inputs").glob(wave + "*.json.gz"))
    if len(files) != 4:
        raise ValueError(f"Expected four public panels for {wave}")
    pools = POOLS if wave == "W5" else POOLS[:1]
    paths = [output / f.name.removesuffix(".gz") for f in files]
    if not verify:
        output.mkdir(parents=True, exist_ok=True)
        seconds = 0
        for f, path in zip(files, paths):
            turns = read_trace(load(f))
            start = perf_counter()
            doc = forecast(turns, pools, seeds=8)
            seconds += perf_counter() - start
            save(path, doc)
        print(wave, f"{seconds:.3f}s CPU simulation wall time")
        return

    hashes = load(ROOT / "predictions.json")
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError(f"Changed prediction {path.name}")
    result = score(
        [load(p) for p in paths],
        [load(ROOT / "references" / f.name) for f in files],
        pools,
        traces=(read_trace(load(f)) for f in files),
    )
    save(output / f"{wave}-score.json", result)
    print(wave, result["inputs_verified"], "verified token sequences")
    for cell in result["cells"]:
        print(cell["capacity"], cell["policy"], f"{cell['abs_pp']:.6f} pp")
    print(wave, result["mae_pp"], result["worst_pp"], result["local_check"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "verify"))
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--wave", nargs="+", choices=("W3", "W4", "W5"), default=("W3", "W4", "W5")
    )
    args = parser.parse_args()
    for wave in args.wave:
        evaluate(wave, args.output, args.action == "verify")
