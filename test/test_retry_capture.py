"""A separate diagnostic recording, excluded from W5 scoring."""

from verify_boundaries import EVIDENCE, reconstruct

from sglang_simulator_agentx.trace import load, read_trace


def test_s3_detailed_replay():
    root = EVIDENCE / "retry"
    turns = read_trace(load(EVIDENCE / "inputs" / "W5S3.json.gz"))
    output = reconstruct(turns, load(root / "actions.json.gz"))
    targets = load(root / "targets.json.gz")
    assert len(targets["admit"]) == len(turns)
    for event, rows in targets.items():
        assert output.get(event, []) == rows
