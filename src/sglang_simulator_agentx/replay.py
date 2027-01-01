"""Opt-in SGLang HTTP replay. The caller supplies a dedicated cold server."""

import asyncio
from time import perf_counter_ns

from .clock import Calendar
from .trace import token_digest


def validate_lengths(turns, lengths):
    if set(turns) != set(lengths) or any(
        type(n) is not int or n < 0 for n in lengths.values()
    ):
        raise ValueError("Lengths must match all request keys")


async def replay(turns, lengths, submit, *, on_start=None):
    """No polling, sleep only until a gate or a response becomes available."""
    validate_lengths(turns, lengths)
    cal = Calendar(turns)
    pending = {}
    rows = {}
    origin = perf_counter_ns()
    if on_start is not None:
        on_start(origin)  # Same-process observers only, never a remote clock.

    async def complete(k):
        meta = await submit(turns[k], lengths[k])
        return perf_counter_ns() - origin, meta

    try:
        while cal.ready or pending:
            while cal.ready and cal.ready[0][0] <= perf_counter_ns() - origin:
                _, k = cal.pop()
                sent = perf_counter_ns() - origin
                cal.notify(k, "sent", sent, turns)
                rows[k] = dict(key=k, inp=turns[k].size, sent=sent)
                pending[asyncio.create_task(complete(k))] = k
            delay = (
                max(0, (origin + cal.ready[0][0] - perf_counter_ns()) / 1e9)
                if cal.ready
                else None
            )
            if not pending:
                if delay is not None:
                    await asyncio.sleep(delay)
                continue
            done, _ = await asyncio.wait(
                pending, timeout=delay, return_when=asyncio.FIRST_COMPLETED
            )
            for future in done:
                k = pending.pop(future)
                end, meta = future.result()
                hit = meta["cached_tokens"]
                if (
                    type(hit) is not int
                    or meta["prompt_tokens"] != turns[k].size
                    or meta["completion_tokens"] != lengths[k]
                    or not 0 <= hit <= turns[k].size
                    or meta.get("finish_reason", {}).get("type") != "length"
                ):
                    raise ValueError(f"Unexpected response for {k}")
                rows[k].update(
                    cached=hit,
                    end=end,
                    out=lengths[k],
                    retractions=meta.get("num_retractions", 0),
                )
                cal.notify(k, "end", end, turns)
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    if len(rows) != len(turns):
        raise RuntimeError("Replay incomplete")
    return list(rows.values())


async def server_replay(turns, lengths, url, *, on_start=None):
    import json

    import aiohttp

    if not url.startswith(("http://127.0.0.1:", "http://[::1]:")):
        raise ValueError("Use the numeric loopback address of a dedicated instance")
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    if (
        parts.hostname not in ("127.0.0.1", "::1")
        or not parts.port
        or parts.username
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Expected local server")
    # Preparation stays outside the measured turn dependencies.
    validate_lengths(turns, lengths)
    bodies, digests = {}, {}
    for k, t in turns.items():
        ids = t.tokens()
        digests[k] = token_digest(ids)
        bodies[k] = json.dumps(
            dict(
                rid="wk-" + k,
                input_ids=ids,
                stream=False,
                priority=t.priority,
                sampling_params=dict(
                    temperature=0, ignore_eos=True, max_new_tokens=lengths[k]
                ),
            ),
            separators=(",", ":"),
        ).encode()
    timeout = aiohttp.ClientTimeout(total=7200)
    async with aiohttp.ClientSession(
        timeout=timeout, connector=aiohttp.TCPConnector(limit=0)
    ) as client:

        async def submit(turn, n):
            async with client.post(
                url.rstrip("/") + "/generate",
                data=bodies[turn.key],
                headers={"Content-Type": "application/json"},
                allow_redirects=False,
            ) as response:
                response.raise_for_status()
                return (await response.json())["meta_info"]

        rows = await replay(turns, lengths, submit, on_start=on_start)
        for row in rows:
            row["digest"] = digests[row["key"]]
        return rows
