"""Check decode jumps and shared policy branches against independent CPU steps."""

import argparse
from time import perf_counter

from compare_cost import decisions
from evaluate import POOLS, ROOT

from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.trace import DATA, load, read_trace


def verify(wave):
    profile = load(DATA / "profile.json")
    pools = POOLS if wave == "W5" else POOLS[:1]
    panels = sorted((ROOT / "inputs").glob(wave + "*.json.gz"))
    if len(panels) != 4:
        raise ValueError(f"Expected four public panels for {wave}")
    for path in panels:
        turns = read_trace(load(path))
        n = calls = steps = 0
        start = perf_counter()
        for cap in pools:
            for seed in range(32027, 32035):
                args = turns, profile, cap
                fast, stats = simulate(*args, seed=seed)
                plain, ref = simulate(*args, seed=seed, stepwise=True, share=False)
                expected = decisions(plain)
                if decisions(fast) != expected or len(expected) != 4 * len(turns):
                    raise AssertionError((path.name, cap, seed))
                n += len(expected)
                calls += stats["calls"]
                steps += ref["calls"]
        print(path.name, n, calls, steps, round(perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wave", nargs="+", choices=("W3", "W4", "W5"), default=("W3", "W4", "W5")
    )
    print("panel decisions fast_calls reference_calls check_seconds")
    for wave in parser.parse_args().wave:
        verify(wave)
