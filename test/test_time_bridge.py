import json

import pytest
from hisim import batch_ns, replay_table

from sglang_simulator_agentx.cost import decode_ns, prefill_ns
from sglang_simulator_agentx.trace import DATA, load


def test_replay_shape_key_and_seconds():
    profile = load(DATA / "profile.json")
    rows = [[1, 122880], [1, 8192]]
    table = replay_table(profile, [("decode", rows), ("decode", rows[::-1])])
    assert table == {json.dumps(sorted(rows)): decode_ns(profile, [122880, 8192]) / 1e9}
    reqs = [[1024, 0], [3072, 49152]]
    assert batch_ns(profile, "extend", reqs) == sum(
        prefill_ns(profile, p, n) for n, p in reqs
    )


@pytest.mark.parametrize(
    "kind, shape",
    [
        ("extend", [[1, 4096]]),
        ("extend", [[4096, 0], [1, 0]]),
        ("mixed", [[2, 0], [1, 512]]),
        ("decode", [[2, 0]]),
        ("decode", [[1, -1]]),
        ("decode", [[1, 1]] * 3),
        ("decode", []),
    ],
)
def test_reject_ambiguous_or_unmeasured(kind, shape):
    with pytest.raises(ValueError):
        batch_ns({}, kind, shape)
