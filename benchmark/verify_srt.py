"""Check the pure SRT subset without importing or executing a server checkout."""

import argparse
import ast
from pathlib import Path

from sglang_simulator_agentx import srt

SOURCES = {
    "mem_cache/evict_policy.py": (
        "EvictionStrategy",
        "LRUStrategy",
        "PriorityStrategy",
        "SLRUStrategy",
        "TLRUStrategy",
    ),
    "mem_cache/prefill_checkpoint.py": (
        "prefill_checkpoint_boundary",
        "branch_checkpoint",
    ),
    "mem_cache/unified_cache/components/mamba.py": ("branching_checkpoint_depth",),
    "mem_cache/allocation_sizing.py": ("get_mamba_tracking_slots",),
    "arg_groups/overrides.py": ("mamba_path_state_cap_of",),
}


def definitions(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(
            node
        ):
            node.body.pop(0)
    return {
        n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
    }


def verify(root):
    local = definitions(Path(srt.__file__))
    for filename, names in SOURCES.items():
        path = root / filename
        if filename.endswith("prefill_checkpoint.py") and not path.is_file():
            path = root / "managers/schedule_batch.py"
        upstream = definitions(path)
        for name in names:
            a, b = local[name], upstream[name]
            if name == "get_mamba_tracking_slots" and ast.dump(a) != ast.dump(b):
                # SRT 1.0.1 lacks the newer guard. We always require overlap for lazy.
                guard = a.body[1].body[0]
                if (
                    not isinstance(guard, ast.If)
                    or ast.unparse(guard.test) != "not overlap"
                ):
                    raise ValueError("Unexpected lazy guard")
                a.body[1].body.pop(0)
                print("Additional local guard for lazy without overlap")
            if ast.dump(a) != ast.dump(b):
                raise ValueError(f"{path.name} changed {name}")
    print(root.name, "matched", sum(map(len, SOURCES.values())), "definitions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("srt", type=Path, nargs="+")
    for root in parser.parse_args().srt:
        verify(root)
