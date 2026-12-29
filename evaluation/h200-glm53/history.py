"""Rebuild sealed predictions from the bundled 0.8.1 source snapshot."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "frozen" / "base-0.8.1.zip"
BUILDS = ("stock", "checkpoint-grid", "hybrid-level2", "hybrid-pages")


def reproduce(build):
    # Import the isolated historical tree before importing current review tools.
    sys.path[:0] = [str(HERE), str(Path.cwd() / "src")]
    from forecast import forecast
    from review import STAGES, check_seals, frozen
    from sglang_simulator_agentx.trace import DATA

    assert DATA.resolve().is_relative_to(Path.cwd() / "src")
    check_seals()
    count = 0
    for key in sorted({k for *_, methods in STAGES for k in methods}):
        doc = frozen(key)
        variant = "stock"
        for field, patch in zip(
            ("checkpoint_grid", "level", "kv_page"), BUILDS[1:], strict=True
        ):
            if doc.get(field):
                variant = patch
        if variant != build:
            continue
        assert (
            hashlib.sha256((DATA / "profile.json").read_bytes()).hexdigest()
            == doc["profile"]
        )
        for name, case in doc["cases"].items():
            result = forecast(
                name,
                doc["tokens"],
                doc["budget"],
                doc.get("costs"),
                doc.get("checkpoint_grid"),
                doc.get("level"),
                doc.get("kv_page"),
                doc.get("prior"),
            )
            assert json.loads(json.dumps(result["plan"])) == case["plan"], (key, name)
            assert result["draws"] == case["draws"], (key, name)
            count += len(result["draws"])
    print(f"{build}: {count} sealed runs reproduced", flush=True)
    if build == "hybrid-pages":
        from verify import check_stages

        check_stages(diagnostics=True)


def main():
    sys.path.insert(0, str(HERE))
    from verify import check_files

    check_files()
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", CUDA_VISIBLE_DEVICES="")
    for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(var, None)
    for build in BUILDS:
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(BASE) as sources:
                sources.extractall(tmp)
            if build != "stock":
                patch = HERE / "frozen" / f"{build}.patch"
                subprocess.run(["git", "init", "-q"], cwd=tmp, check=True, env=env)
                subprocess.run(
                    ["git", "apply", "--whitespace=nowarn", str(patch)],
                    cwd=tmp,
                    check=True,
                    env=env,
                )
            subprocess.run(
                [sys.executable, "-I", "-B", str(HERE / "history.py"), build],
                cwd=tmp,
                env=env,
                check=True,
            )


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O")
    if len(sys.argv) == 1:
        main()
    elif len(sys.argv) == 2 and sys.argv[1] in BUILDS:
        reproduce(sys.argv[1])
    else:
        sys.exit("Usage: python -I -B history.py")
