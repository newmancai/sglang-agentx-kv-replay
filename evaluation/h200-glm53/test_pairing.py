"""Reject inconsistent inputs or incomplete runs before scoring."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]

from compare import read_trials, validate
from forecast import prepare, request_plan
from review import STAGES, frozen, trials_for


class TestPairing(unittest.TestCase):
    def test_client_payloads(self):
        from client import encode

        count = 0
        for _, files, source, _ in STAGES:
            for trial, (data, _, _) in trials_for(source, files).items():
                case = trial.split("@")[0]
                turns = prepare(case)
                for i, row in enumerate(frozen(source)["cases"][case]["plan"]):
                    key = row["key"]
                    entry = dict(row, ids=list(turns[key].tokens()))
                    _, cap, digest = encode(entry, i, trial)
                    self.assertEqual(
                        (cap, digest), (data[key]["cap"], data[key]["sha256"])
                    )
                    count += 1
        self.assertEqual(count, 460)

    def test_same_input_without_future_replies(self):
        for name in {source for _, _, source, _ in STAGES}:
            for trial, case in frozen(name)["cases"].items():
                plan = request_plan(prepare(trial))
                self.assertEqual(json.loads(json.dumps(plan)), case["plan"])

    def test_predict_without_reference(self):
        import verify

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "calibration.jsonl").write_bytes(
                (HERE / "calibration.jsonl").read_bytes()
            )
            target = work / "cpu.json"
            with patch.object(verify, "HERE", work):
                verify.predict(target)
                with self.assertRaises(FileExistsError):
                    verify.predict(target)
            self.assertEqual(len(json.loads(target.read_bytes())), 9)

    def test_clock_dependency(self):
        data = {
            k: {
                "prompt_tokens": 256,
                "sha256": k,
                "due": t,
                "sent": t,
                "end": t + 9,
                "cached_tokens": 0,
                "completion_tokens": 1,
                "cap": 1,
                "reason": "length",
            }
            for k, t in (("a", 0), ("b", 12))
        }
        plan = [
            {"key": "a", "n": 256, "sha256": "a", "start": 0, "wait": []},
            {"key": "b", "n": 256, "sha256": "b", "start": 0, "wait": [("a", 3)]},
        ]
        validate(data, plan)
        with patch.dict(data["a"], end=10), self.assertRaises(AssertionError):
            validate(data, plan)

    def test_reject_mismatched_record(self):
        data = {
            "a": {
                "prompt_tokens": 256,
                "sha256": "same",
                "end": 2,
                "sent": 1,
                "due": 0,
                "cached_tokens": 0,
                "completion_tokens": 1,
                "cap": 4,
                "reason": "stop",
            }
        }
        plan = [{"key": "a", "n": 256, "sha256": "same", "start": 0, "wait": []}]
        validate(data, plan)
        for k, v in (
            ("sha256", "other"),
            ("due", 2),
            ("prompt_tokens", 12),
            ("end", 0),
        ):
            with patch.dict(data["a"], {k: v}), self.assertRaises(AssertionError):
                validate(data, plan)

    def test_reject_partial_duplicate_or_wrong_seal(self):
        lines = [
            {"config": {"page_size": 256}},
            {"trial": "A", "seal": "frozen", "flushed": True, "count": 1},
            {"trial": "A", "key": "q", "end": 4},
            {"trial": "A", "done": 1, "span_ns": 4},
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.jsonl"
            path.write_text("".join(json.dumps(t) + "\n" for t in lines))
            self.assertIn("A", read_trials([path], "frozen"))
            with self.assertRaises(AssertionError):
                read_trials([path], "other")
            with self.assertRaises(AssertionError):
                read_trials([path, path], "frozen")
            duplicate = lines[:3] + lines[2:]
            path.write_text("".join(json.dumps(t) + "\n" for t in duplicate))
            with self.assertRaises(AssertionError):
                read_trials([path], "frozen")
            path.write_text("".join(json.dumps(t) + "\n" for t in lines[:-1]))
            with self.assertRaises(AssertionError):
                read_trials([path], "frozen")


if __name__ == "__main__":
    unittest.main()
