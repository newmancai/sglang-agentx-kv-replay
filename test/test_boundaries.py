import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from boundary import BoundaryRecorder
from projection import commands

from sglang_simulator_agentx.boundary_replay import simulate_order
from sglang_simulator_agentx.cache import (
    GDN_BYTES,
    KV_BYTES,
    SINK_BYTES,
    WORK_BYTES,
    Cache,
)
from sglang_simulator_agentx.cli import reconstruct
from sglang_simulator_agentx.cost import StopSampler, decode_reserve
from sglang_simulator_agentx.engine import simulate
from sglang_simulator_agentx.replay import server_replay
from sglang_simulator_agentx.trace import DATA, Turn, load


def prompt(key, n, tree="t"):
    return Turn(key, tree, key, key, 0, 0, 0, (), 0, tuple(range(n)))


def test_optional_state_survives_checkpoint_pressure():
    # One active request leaves space for the prompt and 300 decode tokens.
    t = prompt("a", 65)
    c = Cache(WORK_BYTES + (t.size + 300) * KV_BYTES)
    assert c.admit(t) == (0, 0)
    assert not c.reserve_chunk(t.size)
    c.reclaim("lru")
    assert c.reserve_chunk(t.size) and c.dropped
    c.checkpoint(t, 0, t.size, 0)
    assert c.active["a"] == (0, WORK_BYTES + t.size * KV_BYTES)
    assert not c.dropped and c.match(prompt("b", 66)) == (0, 0)
    c.charge("a", 225)
    c.finish(t, 226)
    assert c.used == 4352 * KV_BYTES + GDN_BYTES
    assert c.match(prompt("b", 66)) == (t.size, 0)
    assert c.state_evictions == 0


def test_retract_does_not_publish_untracked_tail():
    t = prompt("a", 65)
    c = Cache(WORK_BYTES + (t.size + 10) * KV_BYTES)
    c.admit(t)
    assert not c.reserve_chunk(t.size)
    c.reclaim("slru")
    assert c.reserve_chunk(t.size)
    c.checkpoint(t, 0, t.size, 0)
    c.retract(t.key)
    assert not c.deferred and c.used == 0 and not c.states


def test_cut_and_relative_grid_after_mixed_replay():
    t = prompt("b", 62)
    c = Cache(2**31)
    assert c.extend_end(0, 4096, 3968, 3072) == 3072
    assert c.extend_end(0, 4096, 4160, 3072) == 4096
    c.admit(t)
    c.checkpoint(t, 0, 1222, 0)
    assert c.nodes[c.active["b"][0]].depth == 1216
    assert c.active["b"][1] == WORK_BYTES + 6 * KV_BYTES
    c.checkpoint(t, 1222, 3968, 0)
    assert c.nodes[c.active["b"][0]].depth == 3910
    assert c.active["b"][1] == WORK_BYTES + 58 * KV_BYTES
    c.finish(t, 58)
    assert c.used == 3910 * KV_BYTES + 2 * GDN_BYTES
    assert c.nodes[max(c.nodes)].depth == 3910
    full, joint = c.match(prompt("c", 62))
    assert full == c.nodes[joint].depth == 3910
    other = replace(t, key="d", blocks=(*t.blocks[:-1], -1))
    full, joint = c.match(other)
    assert full == 3904
    assert c.nodes[joint].depth == 1216
    full, joint = c.match(prompt("e", 35))
    assert full == 2239
    assert {n.depth for n in c.nodes.values() if not n.state} == {0, 3904, full}


def test_two_completions_at_one_forward_count():
    t = {"a": prompt("a", 7), "b": prompt("b", 7)}
    rows = [
        (0, "queue", "a"),
        (0, "admit", "a"),
        (1, "queue", "b"),
        (1, "admit", "b"),
        (20, "release", "a"),
        (20, "drain", "b"),
    ]
    c = simulate_order(t, rows, "lru")
    releases = [row[2:] for row in c.records if row[1] == "release"]
    assert releases == [("a", 18), ("b", 19)]
    assert [r[3] for r in c.records if r[1] == "launch"] == [
        ("a",),
        ("b",),
        ("a", "b"),
        ("b",),
    ]


def test_one_token_release_has_no_pending_publication():
    turns = {"a": prompt("a", 4), "b": prompt("b", 5)}
    rows = [
        (0, "queue", "a"),
        (0, "admit", "a"),
        (1, "release", "a"),
        (1, "queue", "b"),
        (1, "admit", "b"),
        (5, "drain", "b"),
    ]
    cache = simulate_order(turns, rows, "lru")
    assert (1, "admit", "b", 256, 256) in cache.records
    assert [r[3] for r in cache.records if r[1] == "release"] == [1, 4]


def test_short_extend_does_not_invent_an_aligned_state():
    c = Cache(2**31)
    t = prompt("a", 62)
    c.admit(t)
    c.checkpoint(t, 0, 1222, 0)
    c.checkpoint(t, 1222, 3968, 0)
    c.finish(t, 1)
    t = prompt("b", 62)
    assert c.admit(t) == (3910, 3910)
    c.checkpoint(t, 3910, 3968, 3910)
    c.finish(t, 1)
    assert c.used == 3910 * KV_BYTES + 2 * GDN_BYTES


def test_boundary_observer_never_reads_generation_or_kv(tmp_path):
    class Scheduler:
        forward_ct = 71
        schedule_planner = SimpleNamespace(_waiting_prefix_refresh_calls=2)
        last_batch = None
        cur_batch_for_debug = None

    s = Scheduler()
    path = tmp_path / "commands.jsonl"
    rec = BoundaryRecorder(path)
    rec.queue(s, SimpleNamespace(rid="foreign"))
    assert not path.exists()
    req = SimpleNamespace(rid="wk-r")
    rec.queue(s, req)
    for flag in (False, False, True):
        rec.admit(SimpleNamespace(admitted=flag), None, req)
    s.forward_ct += 9
    s.last_batch = SimpleNamespace(
        forward_iter=s.forward_ct, forward_mode=SimpleNamespace(is_decode=lambda: True)
    )
    s.cur_batch_for_debug = s.last_batch
    s.cur_batch_for_debug.reqs = [SimpleNamespace(rid="wk-s")]
    rec.release(None, req)
    s.cur_batch_for_debug = None
    rec.release(None, req)
    rec.stream.close()
    assert [json.loads(line) for line in path.read_bytes().splitlines()] == [
        [0, "phase", 2],
        [0, "queue", "r"],
        [0, "defer", "r"],
        [0, "admit", "r"],
        [9, "release", "r"],
        [9, "drain", "r"],
    ]


def test_projection_drops_labels():
    trace = [
        [2, 0, "queue", "a"],
        [4, 1, "decode", [["a", 12]]],
        [4, 3, "free", "FULL", 5, 64],
        [4, 4, "release", "a", 11, 0],
    ]
    assert list(commands(trace)) == [(2, "queue", "a"), (4, "drain", "a")]


def test_short_budgets_do_not_overcommit_intermediate_slots():
    pf = dict(
        load(DATA / "profile.json"),
        max_new_tokens=2,
        lengths={"all": [2] * 12},
        cadence=None,
    )
    turns = {k: prompt(k, 128, k) for k in ("a", "b")}
    cap = SINK_BYTES + 2 * WORK_BYTES + (16384 + 1600) * KV_BYTES
    runs, _ = simulate(turns, pf, capacity=cap)
    for rows in runs.values():
        a, b = rows
        assert a["end"] <= b["admit"]
    a = turns["a"]
    results, _ = simulate(
        {"a": a}, pf, capacity=SINK_BYTES + WORK_BYTES + (a.size + 2) * KV_BYTES
    )
    assert all(rows[0]["out"] == 2 for rows in results.values())


def test_reconstruction_rejects_missing_suffix_or_unknown_operations(tmp_path):
    turns = {"a": prompt("a", 80)}
    records = [
        (0, "phase", 2),
        (0, "queue", "a"),
        (0, "admit", "a"),
        (11, "drain", "a"),
    ]
    path = tmp_path / "boundaries.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    cap = 4_041_818_112
    doc = reconstruct(turns, path, "lru", cap)
    assert doc["source"] == "conditional"
    assert (11, "release", "a", 10) in doc["events"]
    with pytest.raises(ValueError, match="Incomplete"):
        simulate_order(turns, records[1:-1], "lru")
    with pytest.raises(ValueError, match="Invalid"):
        simulate_order(turns, [(0, "state", "a")], "lru")
    with pytest.raises(ValueError, match="Invalid"):
        simulate_order(turns, [(2, "queue", "a"), (1, "admit", "a")], "lru")


def test_projection_conditions_only_on_survival_and_public_cap():
    t = prompt("a", 128)
    pf = dict(lengths={"all": list(range(1, 17))})
    assert decode_reserve(pf, {"a": t}, t, 0) == 9
    assert decode_reserve(pf, {"a": t}, t, 8, running=True) == 7
    assert (
        decode_reserve(dict(pf, max_new_tokens=10), {"a": t}, t, 8, running=True) == 2
    )
    assert decode_reserve(pf, {"a": t}, t, 16, running=True) == 4096


def test_length_bucket_is_independent_of_cache_and_request_id():
    turns = {str(n): prompt(str(n), n) for n in (63, 64, 128, 300)}
    bank = {f"0.1.{j}": [j + 1] * 12 for j in range(4)}
    profile = dict(lengths=bank, length_bucket=4096)
    sampler = StopSampler(profile, turns, 32027)
    assert [sampler(t) for t in turns.values()] == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="bucket"):
        simulate(turns, dict(profile, length_bucket=0))


def test_loopback_client_uses_observed_request_key():
    web = pytest.importorskip("aiohttp.web")
    t = prompt("branch/leaf", 2)

    async def handle(req):
        data = await req.json()
        assert data["rid"] == "wk-branch/leaf"
        return web.json_response(
            {
                "meta_info": dict(
                    prompt_tokens=t.size,
                    completion_tokens=1,
                    cached_tokens=0,
                    finish_reason={"type": "length"},
                )
            }
        )

    async def check():
        app = web.Application()
        app.router.add_post("/generate", handle)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            url = f"http://127.0.0.1:{runner.addresses[0][1]}"
            return await server_replay({t.key: t}, {t.key: 1}, url)
        finally:
            await runner.cleanup()

    assert asyncio.run(check())[0]["key"] == t.key


def test_no_access_to_future_arrivals_or_aliased_prefix_storage():
    t = prompt("a", 80)
    future = replace(
        prompt("b", 250),
        root=t.key,
        session=t.session,
        seq=1,
        floor=100_000_000_000,
        edges=((t.key, "end", 0, "same"),),
    )
    pf = dict(load(DATA / "profile.json"), project_decode=True)
    for schedule in ("fcfs", "lpm"):
        a, _ = simulate({"a": t}, pf, schedule_policy=schedule)
        b, _ = simulate({"a": t, "b": future}, pf, schedule_policy=schedule)
        assert all(rows[0] == b[p][0] for p, rows in a.items())
