"""Generate a closed set of shape predictions for the six synthetic requests."""

import json
from itertools import combinations_with_replacement
from pathlib import Path

from hisim import replay_table

from sglang_simulator_agentx.trace import DATA, load


def layouts():
    for phase, sizes in (
        (
            "extend",
            [
                (512, 0),
                (1024, 0),
                (256, 512),
                (256, 1024),
                (768, 0),
                (1280, 0),
                (512, 512),
                (192, 512),
                (64, 704),
            ],
        ),
        ("decode", [(1, n + j) for n in (512, 768, 1024, 1280) for j in range(5)]),
    ):
        for width in (1, 2):
            for group in combinations_with_replacement(sizes, width):
                yield phase, group


if __name__ == "__main__":
    table = replay_table(load(DATA / "profile.json"), layouts())
    out = Path(__file__).parent / "synthetic.json"
    with out.open("x") as f:
        json.dump(table, f)
    print(len(table), out.stat().st_size)
