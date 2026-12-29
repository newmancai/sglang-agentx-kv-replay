"""Check the archived SRT experiments without loading SGLang or a GPU."""

import subprocess
import sys
from pathlib import Path

import pytest

NATIVE = Path(__file__).resolve().parents[1] / "native"


@pytest.mark.parametrize(
    "script", ["p0/verify.py", "p04/verify.py", "p04/test_replay.py"]
)
def test_native_replay(script, tmp_path):
    subprocess.run(
        [sys.executable, "-I", "-B", str(NATIVE / script)],
        cwd=tmp_path,
        check=True,
    )
