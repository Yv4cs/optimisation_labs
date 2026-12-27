import asyncio
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from infer_lab.datasets import Prompt
from infer_lab.loadgen import PoissonClients, poisson_arrivals, run_poisson, send_embedding, send_request
from infer_lab.metrics import cv

PROMPT = Prompt("Hello", 1)


def _sse(*events):
    lines = [f"data: {json.dumps(e)}\n\n" for e in events] + ["data: [DONE]\n\n"]
    return "".join(lines).encode()


def _send(handler):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await send_request(client, "http://test", "m", PROMPT, max_tokens=3, request_id=7)

    return asyncio.run(go())


def test_stream_is_timed_and_usage_is_read():
    body = _sse(
        {"choices": [{"text": "a"}]},
        {"choices": [{"text": ""}]},  # empty text: not a chunk we time
        {"choices": [{"text": "b"}]},
        {"choices": [], "usage": {"completion_tokens": 3}},
    )
    r = _send(lambda req: httpx.Response(200, content=body))

    assert r.ok and r.request_id == 7
    assert r.output_tokens == 3
    assert len(r.chunk_times_s) == 2
    assert r.start_s <= r.chunk_times_s[0] <= r.chunk_times_s[1] <= r.end_s


def test_request_body_is_controlled_workload():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, content=_sse({"choices": [{"text": "a"}], "usage": {"completion_tokens": 1}}))

    _send(handler)
    assert seen["temperature"] == 0 and seen["ignore_eos"] is True and seen["stream"] is True


def test_http_error_is_recorded_not_raised():
    r = _send(lambda req: httpx.Response(503, text="overloaded"))
    assert not r.ok and "503" in r.error


def test_connection_error_is_recorded_not_raised():
    def handler(req):
        raise httpx.ConnectError("refused")

    r = _send(handler)
    assert not r.ok and "ConnectError" in r.error


def test_missing_usage_is_a_failure():
    r = _send(lambda req: httpx.Response(200, content=_sse({"choices": [{"text": "a"}]})))
    assert not r.ok


def _embed(handler):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await send_embedding(client, "http://test", "m", PROMPT, request_id=3)

    return asyncio.run(go())


def test_embedding_is_timed_and_counted_by_the_server():
    seen = {}

    def handler(req):
        seen.update(path=req.url.path, **json.loads(req.content))
        return httpx.Response(200, json={"data": [{"embedding": [0.6, 0.8]}], "usage": {"prompt_tokens": 2}})

    r = _embed(handler)
    assert r.ok and r.request_id == 3
    assert (seen["path"], seen["input"]) == ("/v1/embeddings", "Hello")
    assert r.prompt_tokens == 2  # the server's count, with the end-of-text token it appends to the 1 sent
    assert r.output_tokens == 0 and r.chunk_times_s == [] and r.start_s <= r.end_s


@pytest.mark.parametrize("vector", ["[0.1,null]", "[0.1,NaN]", "[]"], ids=["null", "nan", "empty"])
def test_broken_embedding_is_a_failure(vector):
    body = f'{{"data":[{{"embedding":{vector}}}],"usage":{{"prompt_tokens":1}}}}'
    r = _embed(lambda req: httpx.Response(200, content=body.encode()))
    assert not r.ok and "finite" in r.error


def test_embedding_http_error_is_recorded_not_raised():
    r = _embed(lambda req: httpx.Response(400, text="input too long"))
    assert not r.ok and "400" in r.error and r.end_s >= r.start_s


def test_poisson_arrivals_offer_exactly_the_rate():
    times = poisson_arrivals(300, 2.0, random.Random(0))
    assert len(times) == 300 and times == sorted(times)
    assert 0 <= times[0] and times[-1] < 150  # 300 requests within 150 s
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert 0.8 < cv(gaps) < 1.2  # bursty like exponential gaps (CV 1), not evenly spaced (CV 0)
    assert poisson_arrivals(300, 2.0, random.Random(0)) == times  # seeded: a rerun sends at the same times


def test_open_loop_sends_on_schedule_without_waiting_for_replies():
    hosts = []

    async def slow_server(req):
        hosts.append(req.url.host)
        await asyncio.sleep(0.5)  # every reply takes longer than the whole schedule
        return httpx.Response(200, content=_sse({"choices": [{"text": "a"}], "usage": {"completion_tokens": 1}}))

    results, wall_s = asyncio.run(
        run_poisson(
            ["http://a", "http://b"], "m", [PROMPT] * 3, [0.0, 0.1, 0.2], max_tokens=1,
            transport=httpx.MockTransport(slow_server),
        )
    )

    assert all(r.ok for r in results)
    assert hosts == ["a", "b", "a"]  # round-robin over replicas, in send order
    assert all(abs(r.start_s - r.scheduled_s) < 0.05 for r in results)  # each left when it was due,
    assert results[2].start_s < results[0].end_s  # while the first reply was still pending
    assert wall_s < 1.0  # 0.2 s of arrivals + one 0.5 s reply, not three replies in a row


def test_load_can_be_embeddings():
    paths = []

    def handler(req):
        paths.append(req.url.path)
        return httpx.Response(200, json={"data": [{"embedding": [1.0]}], "usage": {"prompt_tokens": 1}})

    results, _ = asyncio.run(
        run_poisson(
            ["http://a"], "m", [PROMPT] * 2, [0.0, 0.0], max_tokens=0, endpoint="embeddings",
            transport=httpx.MockTransport(handler),
        )
    )
    assert all(r.ok for r in results) and paths == ["/v1/embeddings"] * 2


class _FakeServer(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(_sse({"choices": [{"text": "a"}]}, {"choices": [], "usage": {"completion_tokens": 1}}))

    def log_message(self, *args):
        pass


def test_split_clients_send_the_one_schedule_between_them():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    send_times_s = [0.1 * i for i in range(7)]
    try:
        with PoissonClients(2) as clients:
            url = f"http://127.0.0.1:{server.server_port}"
            results, wall_s = clients.run([url], "m", [PROMPT] * 7, send_times_s, max_tokens=1)
    finally:
        server.shutdown()
    assert [r.request_id for r in results] == list(range(7)) and all(r.ok for r in results)
    due = [r.scheduled_s - results[0].scheduled_s for r in results]
    assert due == pytest.approx(send_times_s)
    assert all(0 <= r.start_s - r.scheduled_s < 0.1 for r in results)  # one clock across processes
    assert wall_s >= 0.6
