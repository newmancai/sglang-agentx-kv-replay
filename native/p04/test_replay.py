"""Verify the public inputs, clocks and sampling independently of SRT."""

import copy
import gzip
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "fixtures.zip")]

from closed import load_tree, validate
from prepare import project
from sglang_simulator_agentx.clock import Calendar
from sglang_simulator_agentx.trace import read_trace, recorded_history, token_digest
from sglang_simulator_weka.history import sample
from verify import check_flow, compare


class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(gzip.decompress((HERE / "evidence.json.gz").read_bytes()))
        with zipfile.ZipFile(HERE / "fixtures.zip") as z:
            cls.weka = json.loads(gzip.decompress(z.read("W5S1.json.gz")))
            cls.history = json.loads(z.read("history-test.json"))
            cls.prior = json.loads(z.read("profile.json"))

    def check_inputs(self, doc, index, cases, recorded=False):
        turns = {
            k: t
            for k, t in read_trace(recorded_history(doc) if recorded else doc).items()
            if k.startswith(f"{index}/")
        }
        public = project(doc, index, recorded)
        with tempfile.TemporaryDirectory() as temp:
            for name, value in public.items():
                (Path(temp) / f"{name}{index}.json").write_text(json.dumps(value))
            for name, seed in cases.items():
                cal = Calendar(turns)
                plan, ids = load_tree(Path(temp), index)
                native = validate(plan)
                visible = {}
                for e in self.data[name]["flow"]:
                    if e["event"] == "sent":
                        k = e["key"]
                        self.assertEqual(cal.pop(), (e["due"], k))
                        self.assertEqual(native.dispatch(k), (e["due"], e["gate"]))
                        cal.notify(k, "sent", e["due"], turns)
                        visible[k] = native.nodes[k]
                        x = ids(k.split("/")[1])
                        self.assertEqual(x, turns[k].tokens())
                        self.assertEqual(token_digest(x), e["digest"])
                        prediction = sample(self.prior, k, visible, seed, native.done)
                        visible[k] = {**visible[k], "prediction": prediction}
                    if e["event"] == "end":
                        k = e["key"]
                        self.assertEqual(e["predicted"], visible[k]["prediction"])
                        cal.notify(k, "end", e["at"], turns)
                        native.complete(k, e["at"])
                self.assertEqual(len(cal.fired), 2 * len(turns))

    def test_weka(self):
        self.assertNotIn(62, self.prior["development"])
        self.check_inputs(
            self.weka, 62, {"seed0": 32027, "seed1": 32028, "cap512": 32027}
        )

    def test_recorded(self):
        self.check_inputs(self.history, 0, {"history": 32027}, recorded=True)

    def test_future_reply(self):
        changed = copy.deepcopy(self.history)
        expected = project(self.history, 0, recorded=True)
        for length in (1, 512):
            changed["conversations"][0][-1]["assistant_token_ids"] = [1802] * length
            self.assertEqual(project(changed, 0, recorded=True), expected)

    def test_reject_private_fields(self):
        plan = project(self.weka, 62)["plan"]
        for location in (plan, plan["rows"]["m0"]):
            location["output_tokens"] = 45
            with self.assertRaises(ValueError):
                validate(plan)
            del location["output_tokens"]
        plan["rows"]["m1"]["edges"][0][0] = "absent"
        with self.assertRaises(ValueError):
            validate(plan)

    def test_duplicate(self):
        row = copy.deepcopy(self.data["32"])
        row["flow"].append(next(x for x in row["flow"] if x["event"] == "end"))
        with self.assertRaises(AssertionError):
            check_flow(row)

    def test_step_order(self):
        gpu = copy.deepcopy(self.data["gpu"])
        events = gpu["events"]
        events[1], events[2] = events[2], events[1]
        with self.assertRaises(AssertionError):
            compare(self.data["cpu"], gpu)

    def test_bad_page_or_order(self):
        for kind in ("batch", "release", "evict", "commit"):
            gpu = copy.deepcopy(self.data["gpu"])
            event = next(x for x in gpu["events"] if x["event"] == kind)
            if kind == "batch":
                event["slots"][0] += 1
            elif kind == "release":
                event["pages"][0][0] += 1
            elif kind == "evict":
                next(iter(event["freed"].values()))[0][0] += 1
            else:
                event["state"].reverse()
                event["full"][0] += 1
            with self.assertRaises(AssertionError):
                compare(self.data["cpu"], gpu)


if __name__ == "__main__":
    unittest.main()
