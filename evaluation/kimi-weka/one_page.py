"""Post-hoc CPU sensitivity of the near workload to a single KV page. No GPU labels."""

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import predict  # noqa: E402
from common import load, read_panel, require  # noqa: E402
from verify import rebuild  # noqa: E402


def compare(plan, baseline):
    turns, budgets = read_panel(plan, "near")
    key = "194/m12"
    cap = predict.CAPACITY
    page = predict.LAYOUT.page_size

    def order(rows, phase):
        return [r["key"] for r in sorted(rows, key=lambda r: r[phase])]

    by_key = {r["key"]: r for r in baseline}
    total = sum(r["inp"] for r in baseline)
    hits = sum(r["cached"] for r in baseline)
    print("Post-hoc CPU sensitivity only. No SGLang measurements loaded.")
    print("capacity   admit_ns     KV_depth  reusable  KV_evictions  state_evictions  panel_change_pp")
    try:
        for delta in (-page, 0, page):
            # The standalone experiment keeps the frozen predictor unchanged on disk.
            predict.CAPACITY = cap + delta
            rows = predict.estimate(turns, budgets)
            if not delta:
                require(rows == baseline, "Central run changed")
            for phase in ("admit", "end"):
                require(order(rows, phase) == order(baseline, phase), f"Different {phase} order")
            changed = [r["key"] for r in rows if r["cached"] != by_key[r["key"]]["cached"]]
            require(changed == ([key] if delta < 0 else []), "Changed sensitivity")
            row = next(r for r in rows if r["key"] == key)
            require(row["admit"] == by_key[key]["admit"], "Different admission time")
            snap = row["snapshot"]
            diff = 100 * (sum(r["cached"] for r in rows) - hits) / total
            print(f"{cap+delta:8} {row['admit']:12} {row['full']:9} {row['cached']:9}"
                  f" {snap['full_evictions']:13} {snap['state_evictions']:16} {diff:+16.6f}")
    finally:
        predict.CAPACITY = cap


def main():
    with tempfile.TemporaryDirectory(prefix="weka-page-") as tmp:
        work = rebuild(Path(tmp))
        compare(work / "plan", load(work / "forecast" / "predictions.json")["near"])


if __name__ == "__main__":
    main()
