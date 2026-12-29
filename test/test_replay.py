import asyncio
from copy import deepcopy

import pytest

from sglang_simulator_agentx.cli import document
from sglang_simulator_agentx.clock import Calendar
from sglang_simulator_agentx.replay import replay, server_replay
from sglang_simulator_agentx.trace import (
    Turn,
    read_trace,
    recorded_history,
    token_digest,
)


def sample_doc():
    return {
        "conversations": [
            [
                dict(
                    messages=[{"role": "user", "content": "task"}],
                    delta_token_ids=[1] * 63,
                    assistant_token_ids=[7],
                ),
                dict(
                    messages=[{"role": "user", "content": "next"}],
                    delta_token_ids=[8, 9],
                    tool_gap_ns=1,
                ),
            ]
        ]
    }


def test_exact_assistant_history():
    doc = recorded_history(sample_doc())
    turns = read_trace(doc)
    assert turns["0/m0"].tokens() == [1] * 63
    assert turns["0/m1"].tokens() == [1] * 63 + [7, 8, 9]
    assert "assistant_token_ids" not in str(doc)


def test_finite_join():
    turns = {
        "a": Turn("a", "t", "a", "r", 0, 0, 0, (), 0, (1,)),
        "b": Turn("b", "t", "a", "s", 0, 10, 0, (("a", "sent", 3, "spawn"),), 0, (2,)),
        "c": Turn(
            "c",
            "t",
            "a",
            "r",
            1,
            18,
            8,
            (("a", "end", 0, "same"), ("b", "end", 0, "join")),
            0,
            (3,),
        ),
    }
    cal = Calendar(turns)
    assert cal.pop() == (0, "a")
    cal.notify("a", "sent", 5, turns)
    assert cal.pop() == (15, "b")
    cal.notify("a", "end", 20, turns)
    assert not cal.ready
    cal.notify("b", "end", 25, turns)
    assert cal.pop() == (28, "c")


def test_reject_bad_data():
    doc = document("W2MP")
    for field, value in [
        ("out", 1),
        ("shared_blocks", -1),
        ("prompt_tokens", 0),
        ("edges", [["absent", "end", 0, "frontier"]]),
    ]:
        bad = deepcopy(doc)
        bad["conversations"][0][0][field] = value
        with pytest.raises(ValueError):
            read_trace(bad)


def test_closed_loop():
    turns = read_trace(recorded_history(sample_doc()))

    async def send(t, n):
        assert t.tokens()[-1] in (1, 9)
        await asyncio.sleep(0)
        return dict(
            cached_tokens=0,
            prompt_tokens=t.size,
            completion_tokens=n,
            finish_reason={"type": "length"},
        )

    rows = asyncio.run(replay(turns, dict.fromkeys(turns, 1), send))
    assert len(rows) == 2 and rows[0]["end"] + 1 <= rows[1]["sent"]
    with pytest.raises(ValueError):
        asyncio.run(replay(turns, {}, send))


def test_local_http_contract():
    web = pytest.importorskip("aiohttp.web")

    async def run():
        seen = []

        async def generate(request):
            body = await request.json()
            seen.append(body["input_ids"])
            assert body["sampling_params"]["ignore_eos"]
            return web.json_response(
                {
                    "meta_info": dict(
                        prompt_tokens=len(seen[-1]),
                        completion_tokens=1,
                        cached_tokens=0,
                        finish_reason={"type": "length"},
                    )
                }
            )

        app = web.Application()
        app.router.add_post("/generate", generate)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            turns = read_trace(recorded_history(sample_doc()))
            port = runner.addresses[0][1]
            rows = await server_replay(
                turns, dict.fromkeys(turns, 1), f"http://127.0.0.1:{port}"
            )
            assert rows[1]["sent"] >= rows[0]["end"]
            assert seen[1][-3:] == [7, 8, 9]
            assert [r["digest"] for r in rows] == [token_digest(ids) for ids in seen]
        finally:
            await runner.cleanup()

    asyncio.run(run())
