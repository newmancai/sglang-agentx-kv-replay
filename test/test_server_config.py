import json
import sys
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

from sglang_simulator_agentx.cache import HYBRID, Cache, CacheLayout, Node, rank
from sglang_simulator_agentx.cli import main
from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.server_config import resolve
from sglang_simulator_agentx.trace import DATA, Turn, load

CONFIG = Path(__file__).resolve().parents[1] / "examples" / "cache"


def config(name, **updates):
    server = dict(load(CONFIG / f"{name}-server.json"), **updates)
    return resolve(load(CONFIG / f"{name}.json"), server)


def turn(key, blocks, priority=0):
    return Turn(key, "tree", key, key, 0, 0, 0, (), priority, tuple(blocks))


@pytest.mark.parametrize(
    "states,size", [(41, 4041818112), (70, 4608417792), (149, 6151913472)]
)
def test_qwen_unified(states, size):
    c = config("qwen", max_mamba_cache_size=states, max_total_num_tokens=999999)
    assert (c["attention"], c["full_layers"], c["linear_layers"]) == ("gdn", 6, 18)
    assert c["capacity"] == size
    assert CacheLayout(**c["layout"]) == replace(HYBRID, protect_stateless_fork=True)
    assert c["profile"]["overlap"] and c["policies"] == ["tlru"]
    assert config("qwen", unified_memory_pool_bytes=7 << 30)["capacity"] == 7 << 30


def test_glm_split():
    c = config("glm")
    assert (c["attention"], c["full_layers"], c["linear_layers"]) == ("kda", 11, 34)
    layout = CacheLayout(**c["layout"])
    assert c["capacity"] == 163840 * layout.kv_bytes
    assert layout.state_bytes == 36904960
    assert layout.max_mamba_cache_size == 128 and layout.tracking_slots == 1
    assert (
        layout.lazy_tracking
        and layout.page_size == layout.track == layout.checkpoint_grid == 256
    )
    assert config("glm", mamba_radix_cache_strategy="auto") == c
    assert config("glm", tp_size=2)["layout"]["state_bytes"] == 2 * layout.state_bytes
    assert config("glm", max_total_tokens=32768) == c


def test_snapshot_never_copies_request_or_server_fields():
    model = load(CONFIG / "glm.json")
    cfg = dict(load(CONFIG / "glm-server.json"), api_key="not-for-export")
    doc = resolve(model, {"config": cfg}, {"cases": ["private"], "overlap": False})
    assert doc == config("glm")
    assert "lengths" not in doc["profile"]


@pytest.mark.parametrize(
    "changes",
    [
        dict(disable_overlap_schedule=True),
        dict(page_size=192),
        dict(tp_size=3),
        dict(max_running_requests=3),
        dict(disable_radix_cache=True),
        dict(enable_hierarchical_cache=True),
        dict(enable_unified_memory=True),
        dict(mamba_radix_cache_strategy="no_buffer"),
        dict(speculative_algorithm="EAGLE"),
        dict(kv_cache_dtype="fp8_e4m3"),
        dict(version="unknown"),
        dict(
            radix_eviction_policy="tlru", radix_eviction_policy_config={"threshold": 0}
        ),
    ],
)
def test_unsupported(changes):
    with pytest.raises(ValueError):
        config("glm", **changes)


def test_eviction_parameters():
    cold = Node(0, (1,), 6400, 1, 0, 6400, hits=3)
    c = config(
        "qwen",
        radix_eviction_policy="slru",
        radix_eviction_policy_config={"protected_threshold": 4},
    )
    cache = Cache(c["capacity"], CacheLayout(**c["layout"]))
    assert rank(cold, "slru", 6336, cache.strategies) == (0, 1)
    assert rank(cold, "slru", 6336) == (1, 1)
    assert (
        config("qwen", radix_eviction_policy_config={"threshold": 512})["layout"][
            "next_prompt_estimate"
        ]
        == 0
    )


def split(slots):
    return Cache(
        8192,
        CacheLayout(
            kv_bytes=1,
            state_bytes=100000,
            sink_bytes=0,
            page_size=256,
            checkpoint_grid=256,
            hybrid_cache_checkpoints_level=2,
            tracking_slots=1,
            lazy_tracking=True,
            max_mamba_cache_size=slots,
        ),
    )


def test_split_pinned_state_and_page_slack():
    cache = split(4)
    first = turn("a", range(12))
    cache.admit(first)
    cache.finish(first, 1)
    b = turn("b", range(16))
    assert cache.admit(b) == (768, 768)
    assert cache.admit(turn("c", range(20))) is None
    cache.charge("b", 1)
    assert cache.used == 1024 and cache.decode_budget(1) == 8192 - 769
    cache.charge("b", 255)
    assert cache.used == 1024
    cache.retract("b")
    assert cache.used == 768 and not cache.over_capacity()


def test_split_state_reclaim_keeps_internal_kv():
    c = split(3)
    t = turn("a", range(12))
    c.admit(t)
    c.publish(t, 256)
    c.publish(t, 512)
    assert c.state_pressure() and c.used == 512
    c.reclaim("lru")
    assert c.state_evictions == 1 and c.full_evictions == 0
    assert c.used == 512 and c.match(turn("b", [0, 1, 2, 3, 77])) == (256, 0)
    assert not c.over_capacity()


@pytest.mark.parametrize("slots,expected", [(2, 256), (3, 512)])
def test_lazy_boundary_keeps_last_valid_state(slots, expected):
    c = split(slots)
    t = turn("a", range(5))
    c.admit(t)
    c.checkpoint(t, 0, 320, 0)
    c.track_decode([("a", 512)])
    idx = c.finish(t, 193)
    assert c.nodes[idx].depth == expected
    assert c.used == expected


def test_lazy_boundary_no_double_lease():
    c = split(5)
    for key in ("a", "b"):
        c.admit(turn(key, range(5)))
    c.track_decode([("a", 512), ("b", 512)])
    assert c.deferred == {"a": 512}


def test_one_token_donates_final_prefill():
    c = CacheLayout(**config("glm")["layout"])
    a = turn("a", range(70))
    b = replace(turn("b", range(75)), root="a", edges=(("a", "end", 1, "join"),))
    profile = dict(load(DATA / "profile.json"), overlap=True, max_new_tokens=1)
    rows, _ = simulate(
        {"a": a, "b": b}, profile, 163840 * c.kv_bytes, ("lru",), layout=c
    )
    assert rows["lru"][1]["cached"] == 4352


@pytest.mark.parametrize("protect,keep", [(False, False), (True, True)])
def test_stateless_fork_revision(protect, keep):
    c = Cache(
        1 << 30,
        CacheLayout(mamba_max_states_per_path=-1, protect_stateless_fork=protect),
    )
    a = turn("a", range(12))
    c.admit(a)
    c.publish(a, 256)
    ancestor = c.active["a"][0]
    c.publish(a, 768)
    c.finish(a)
    b = turn("b", [*range(8), 20, 21, 22, 23])
    # No active match lock on the state above this fork during the trim.
    c.admit(b)
    c.finish(b)
    c.path_cap = 1
    c._evict_excess_path_states(min(c.leaves))
    assert c.nodes[ancestor].state is keep


@pytest.mark.parametrize("same", [True, False])
def test_greedy_output_page_preserves_known_prefix(same):
    c = split(8)
    for key in ("a", "b"):
        tail = 4 if same or key == "a" else 9
        t = turn(key, [0, 1, 2, 3, tail])
        c.admit(t)
        c.track_decode([(key, 512)])
        c.finish(t, 513 - t.size)
    assert len(c.leaves) == (1 if same else 2)
    assert c.used == (512 if same else 768)


@pytest.mark.parametrize("name", ["qwen", "glm"])
@pytest.mark.parametrize("seed", range(4))
def test_cross_config_paths(name, seed):
    rng = Random(seed)
    c = config(
        name,
        max_total_num_tokens=4096,
        max_mamba_cache_size=rng.choice([5, 6, 9]),
        chunked_prefill_size=rng.choice([512, 1024, 2048]),
        hybrid_cache_checkpoints_level=rng.choice([2, 3]),
        schedule_policy=rng.choice(["fcfs", "lpm"]),
    )
    profile = dict(load(DATA / "profile.json"), **c["profile"], max_new_tokens=329)
    turns = {}
    for i in range(12):
        start = 100 + 80 * i
        blocks = [
            *range(rng.randrange(19)),
            *range(start, start + rng.randrange(3, 28)),
        ]
        key = f"{i}/m0"
        turns[key] = Turn(
            key,
            "tree",
            key,
            f"{i}/root",
            0,
            rng.randrange(20000000),
            0,
            (),
            rng.randrange(3),
            tuple(blocks),
        )

    def run(**options):
        rows, _ = simulate(
            turns,
            profile,
            c["capacity"],
            layout=CacheLayout(**c["layout"]),
            schedule_policy=c["schedule_policy"],
            **options,
        )
        return {
            p: [
                (r["key"], r["cached"], r["full"], r["admit"], r["end"], r["out"])
                for r in results
            ]
            for p, results in rows.items()
        }

    assert run() == run(share=False, stepwise=True)


def test_cli_snapshot(tmp_path, monkeypatch):
    target = tmp_path / "profile.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agentx-sim",
            "resolve",
            str(CONFIG / "qwen-server.json"),
            "--model-config",
            str(CONFIG / "qwen.json"),
            "--profile",
            str(DATA / "profile.json"),
            "-o",
            str(target),
        ],
    )
    main()
    assert load(target)["capacity"] == 4041818112
    out = tmp_path / "runs.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["agentx-sim", "simulate", "W2MP", "--profile", str(target), "-o", str(out)],
    )
    main()
    doc = json.loads(out.read_text())
    assert [(c["capacity"], c["policy"]) for c in doc["cells"]] == [
        (4041818112, "tlru")
    ]
