"""Check an exported trace with SGLang's optional, unmodified dataset loader."""

import argparse
import gzip
import hashlib
import json
import tempfile
from pathlib import Path


def check(document):
    from sglang.benchmark.datasets.agentic_trace import AgenticTraceDataset

    chains = document["conversations"]
    data = json.dumps(document, separators=(",", ":")).encode()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "agentic.json"
        path.write_bytes(data)
        loader = AgenticTraceDataset(
            dataset_path=str(path),
            num_requests=len(chains),
            fixed_output_len=32,
            offset=0,
            max_turns=None,
        )
        rows = loader.load(tokenizer=None)
    for chain, row in zip(chains, rows, strict=True):
        if (
            row.prompt != [turn["messages"] for turn in chain]
            or row.prompt_len != chain[0]["prompt_tokens"]
            or row.output_len != 32
        ):
            raise ValueError(f"Agentic loader mismatch in {chain[0]['session_id']}")
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "chains": len(rows),
        "turns": sum(len(row.prompt) for row in rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", nargs="+", type=Path)
    for path in parser.parse_args().trace:
        reader = gzip.open if path.suffix == ".gz" else open
        with reader(path, "rt", encoding="utf-8") as stream:
            print(path.name, check(json.load(stream)))
