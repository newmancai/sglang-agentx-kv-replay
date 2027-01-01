"""Rebuild in a clean input-only directory, check the forecast, then open measurements."""

import argparse
import csv
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = ("predictions.json", "seal.json")
PINNED = "e9b195822835615f57a34644d18bcddbc8353b31a0d264e821b150b5d46cb760"


def rebuild(root):
    work = root / "evaluation" / "kimi-weka"
    src = root / "src" / "sglang_simulator_agentx"
    src.mkdir(parents=True)
    (work / "inputs").mkdir(parents=True)
    for module in ("__init__", "trace", "clock", "cost", "cache", "engine", "srt",
                   "schedule_policy", "replay", "weka", "weka_chains"):
        shutil.copyfile(HERE.parents[1] / "src" / src.name / f"{module}.py", src / f"{module}.py")
    for f in ("common.py", "prepare.py", "predict.py", "profile.json",
              "inputs/agentx-weka-v7.json.gz", "inputs/recorded.lengths.json.gz"):
        shutil.copyfile(HERE / f, work / f)
    # No reference directory, old predictions, installed packages or PYTHONPATH.
    for command in (["prepare.py", "plan"], ["predict.py", "plan", "forecast"]):
        subprocess.run([sys.executable, "-E", "-s", "-S", "-B", *command], cwd=work, check=True)
    for name in ARTIFACTS:
        if (work / "forecast" / name).read_bytes() != (HERE / "expected" / name).read_bytes():
            raise ValueError(f"{name} differs from the pre-run commitment")
    seal = json.loads((work / "forecast" / "seal.json").read_bytes())
    if seal["predictions_sha256"] != PINNED:
        raise ValueError("Unexpected prediction digest")
    return work


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.9f}" if isinstance(v, float) else v for k, v in row.items()})
    return buf.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict-only", action="store_true", help="Stop before loading observations")
    parser.add_argument("--measurements", type=Path, help="Alternative directory of six replay receipts")
    parser.add_argument("--out", type=Path, help="Write tables to a fresh directory instead of comparing")
    args = parser.parse_args()
    if args.measurements and not args.out:
        parser.error("Use --out with new measurements")
    with tempfile.TemporaryDirectory(prefix="weka-") as tmp:
        work = rebuild(Path(tmp))
        if args.predict_only:
            return
        # Everything below is post-hoc. No scheduler calls during scoring.
        sys.path.insert(0, str(HERE))
        from audit import score
        from common import load

        forecast = load(work / "forecast" / "predictions.json")
        tables = score(work / "plan", forecast, PINNED, args.measurements or HERE / "measurements")
        if args.out:
            args.out.mkdir(exist_ok=False, parents=True)
        for name, data in tables.items():
            encoded = csv_bytes(data)
            if args.out:
                (args.out / f"{name}.csv").write_bytes(encoded)
            elif encoded != (HERE / "results" / f"{name}.csv").read_bytes():
                raise ValueError(f"Changed score table {name}")
    print("Verified", len(tables["turns"]), "turns")


if __name__ == "__main__":
    main()
