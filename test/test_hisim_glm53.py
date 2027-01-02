"""Offline coverage for the public GLM HiSim artifact."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "evaluation/hisim-glm53"


def execute(script, *args):
    return subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", HERE / script, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_paired_hisim_events():
    result = execute("verify.py")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "171 native trials, 156 paired requests and 1248 shared draws" in result.stdout


def test_recorded_lengths_and_no_overwrite(tmp_path):
    dest = tmp_path / "weka.json"
    result = execute("plans.py", "weka", dest)
    assert result.returncode == 0, result.stderr
    raw = dest.read_bytes()
    cases = json.loads(raw)["cases"]
    first = cases["forks-serial"][0]
    assert (first["key"], first["outputs"]) == ("172/g1_0", [174])
    assert cases["short-parallel"] == cases["long-parallel"]
    assert execute("plans.py", "fixed", dest).returncode != 0
    assert raw == dest.read_bytes()
