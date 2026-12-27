"""Async load generator: streaming completions (or embeddings) from an OpenAI-compatible server, sent by N simulated
users (closed loop) or at random arrival times (open loop)."""

from __future__ import annotations

import asyncio
import json
import math
import multiprocessing
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Literal

import httpx

from .datasets import Prompt

Endpoint = Literal["completions", "embeddings"]


@dataclass
class RequestResult:
    request_id: int
    prompt_tokens: int
    output_tokens: int = 0
    scheduled_s: float | None = None  # open loop: perf_counter() time the request was due; None in closed loop
    start_s: float = 0.0  # time.perf_counter() just before the request is sent
    chunk_times_s: list[float] = field(default_factory=list)  # perf_counter() at each chunk carrying text
    end_s: float = 0.0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


async def send_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: Prompt,
    max_tokens: int,
    request_id: int,
) -> RequestResult:
    """Send one streaming completion request and time it. Never raises: failures go in `error`.

    The reply is Server-Sent Events: lines like `data: {...json...}`, ending with `data: [DONE]`.
    A chunk counts towards chunk_times_s only if it carries text; output_tokens is the server's own
    count from the final usage chunk.
    """
    result = RequestResult(request_id=request_id, prompt_tokens=prompt.prompt_tokens)
    body = {
        "model": model,
        "prompt": prompt.text,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }
    result.start_s = time.perf_counter()
    try:
        async with client.stream("POST", f"{base_url}/v1/completions", json=body) as resp:
            if resp.status_code != 200:
                await resp.aread()
                result.error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                return result
            async for line in resp.aiter_lines():
                now = time.perf_counter()  # read the clock before parsing, so JSON work is not timed
                if not line.startswith("data:"):
                    continue  # blank separator lines between events
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                choices = chunk.get("choices") or []
                if choices and choices[0].get("text"):
                    result.chunk_times_s.append(now)
                if chunk.get("usage"):
                    result.output_tokens = chunk["usage"]["completion_tokens"]
        # Without these the request cannot be measured; counting it as a success would skew the numbers.
        if not result.chunk_times_s:
            result.error = "stream ended without any text"
        elif result.output_tokens == 0:
            result.error = "stream ended without a usage chunk"
    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"[:200]
    finally:
        result.end_s = time.perf_counter()
    return result


async def send_embedding(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: Prompt,
    request_id: int,
) -> RequestResult:
    """Send one embeddings request and time it. Never raises: failures go in `error`.

    The reply arrives whole, so there are no chunks and no output tokens. prompt_tokens becomes the server's count
    from `usage`, which includes any token the server appends (docs/methodology.md D-016).
    """
    result = RequestResult(request_id=request_id, prompt_tokens=prompt.prompt_tokens)
    body = {"model": model, "input": prompt.text}
    result.start_s = time.perf_counter()
    try:
        resp = await client.post(f"{base_url}/v1/embeddings", json=body)
        result.end_s = time.perf_counter()  # the reply is complete; parsing it is not timed
        if resp.status_code != 200:
            result.error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            return result
        reply = resp.json()
        vector = reply["data"][0]["embedding"]
        result.prompt_tokens = reply["usage"]["prompt_tokens"]
        # An FP16 overflow comes back as NaN (or null), not as an HTTP error.
        if not vector or any(x is None or not math.isfinite(x) for x in vector):
            result.error = "embedding is empty or not finite"
    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"[:200]
    finally:
        result.end_s = result.end_s or time.perf_counter()
    return result


async def _send(
    client: httpx.AsyncClient,
    endpoint: Endpoint,
    base_url: str,
    model: str,
    prompt: Prompt,
    max_tokens: int,
    request_id: int,
) -> RequestResult:
    if endpoint == "embeddings":
        return await send_embedding(client, base_url, model, prompt, request_id)
    return await send_request(client, base_url, model, prompt, max_tokens, request_id)


async def run_load(
    base_urls: list[str],
    model: str,
    prompts: list[Prompt],
    concurrency: int,
    max_tokens: int,
    endpoint: Endpoint = "completions",
) -> tuple[list[RequestResult], float]:
    """Send every prompt with at most `concurrency` requests in flight; return (results, wall_time_s).

    The semaphore models N users who each send their next request as soon as the previous one
    finishes, so the server sees a steady N in flight instead of one burst of len(prompts).
    Requests go round-robin over base_urls (one URL per data-parallel replica).
    """
    semaphore = asyncio.Semaphore(concurrency)
    # More connections than in-flight requests, so no request ever waits for a free connection.
    limits = httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency + 16)

    async with httpx.AsyncClient(timeout=None, limits=limits) as client:

        async def one_user_turn(i: int, prompt: Prompt) -> RequestResult:
            async with semaphore:
                url = base_urls[i % len(base_urls)]
                return await _send(client, endpoint, url, model, prompt, max_tokens, i)

        t0 = time.perf_counter()
        results = await asyncio.gather(*(one_user_turn(i, p) for i, p in enumerate(prompts)))
        wall_time_s = time.perf_counter() - t0

    return list(results), wall_time_s


def poisson_arrivals(n: int, rate: float, rng: random.Random) -> list[float]:
    """Send times, in seconds from the start, of n requests arriving at random at `rate` per second.

    Given n arrivals of a Poisson process in a window, their times are n sorted uniform draws over it. With a
    window n / rate long, arrivals are as bursty as Poisson arrivals and every run offers exactly `rate`
    requests per second (docs/methodology.md D-015).
    """
    window_s = n / rate
    return sorted(rng.uniform(0, window_s) for _ in range(n))


async def run_poisson(
    base_urls: list[str],
    model: str,
    prompts: list[Prompt],
    send_times_s: list[float],
    max_tokens: int,
    endpoint: Endpoint = "completions",
    transport: httpx.AsyncBaseTransport | None = None,  # tests pass a mock server
) -> tuple[list[RequestResult], float]:
    """Send prompt i at send_times_s[i] seconds after the start, whether or not earlier replies have arrived.

    Open loop: a server that falls behind builds a queue, as it would with real users. Nothing on the client
    limits requests in flight and the connection pool is unbounded, so any waiting happens in the server.
    wall_time_s runs from the start of the schedule to the last finish.
    """
    t0 = time.perf_counter()
    due = [(i, p, t0 + at) for i, (p, at) in enumerate(zip(prompts, send_times_s, strict=True))]
    results = await _send_when_due(base_urls, model, due, max_tokens, endpoint, transport)
    return results, time.perf_counter() - t0


async def _send_when_due(
    base_urls: list[str],
    model: str,
    due: list[tuple[int, Prompt, float]],  # request id, prompt, time.perf_counter() at which to send it
    max_tokens: int,
    endpoint: Endpoint,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[RequestResult]:
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)

    async with httpx.AsyncClient(timeout=None, limits=limits, transport=transport) as client:

        async def one_arrival(i: int, prompt: Prompt, due_s: float) -> RequestResult:
            await asyncio.sleep(max(0.0, due_s - time.perf_counter()))
            result = await _send(client, endpoint, base_urls[i % len(base_urls)], model, prompt, max_tokens, i)
            result.scheduled_s = due_s
            return result

        return list(await asyncio.gather(*(one_arrival(*d) for d in due)))


SPLIT_LEAD_S = 1.0  # from handing the schedule to the client processes to the first send


class PoissonClients:
    """run_poisson spread over `n` processes, for rates where one Python process cannot read every stream in time
    (docs/findings.md F9). Together they send the one schedule, each taking every n-th request.

    The processes start on entry, before anything is measured. perf_counter() reads one system-wide clock on Linux
    and macOS, so times from different processes compare.
    """

    def __init__(self, n: int):
        self.n = n
        self._pool = ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"))

    def __enter__(self) -> PoissonClients:
        for ready in [self._pool.submit(_start_up) for _ in range(self.n)]:
            ready.result()
        return self

    def __exit__(self, *exc) -> None:
        self._pool.shutdown()

    def run(
        self,
        base_urls: list[str],
        model: str,
        prompts: list[Prompt],
        send_times_s: list[float],
        max_tokens: int,
        endpoint: Endpoint = "completions",
    ) -> tuple[list[RequestResult], float]:
        """As run_poisson; wall_time_s runs from the start of the schedule to the last finish."""
        t0 = time.perf_counter() + SPLIT_LEAD_S
        due = [(i, p, t0 + at) for i, (p, at) in enumerate(zip(prompts, send_times_s, strict=True))]
        shards = [
            self._pool.submit(_run_shard, base_urls, model, due[k :: self.n], max_tokens, endpoint)
            for k in range(self.n)
        ]
        results = sorted((r for s in shards for r in s.result()), key=lambda r: r.request_id)
        return results, max(r.end_s for r in results) - t0


def _start_up() -> None:
    """Loads this module in a client process, and holds it long enough that each process gets one of these."""
    time.sleep(0.5)


def _run_shard(base_urls, model, due, max_tokens, endpoint) -> list[RequestResult]:
    return asyncio.run(_send_when_due(base_urls, model, due, max_tokens, endpoint))
