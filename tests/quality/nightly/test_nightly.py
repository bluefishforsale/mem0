"""Pins the nightly wrapper's hold on the harness, which lives in a submodule this repo does not test."""

import asyncio
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import httpx
import openai
import pytest

pytest.importorskip("psycopg")


def harness_client(**kwargs):
    return sys.modules["benchmarks.common.llm_client"].LLMClient(**kwargs)


def mem0_client(**kwargs):
    return sys.modules["benchmarks.common.mem0_client"].Mem0Client(**kwargs)


class _FakeHTTPResponse:
    def __init__(self, status, body):
        self.status = status
        self._body = body

    async def text(self):
        return self._body if isinstance(self._body, str) else json.dumps(self._body)

    async def json(self):
        return json.loads(self._body) if isinstance(self._body, str) else self._body

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")


class _FakePostContext:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeSession:
    def __init__(self, responder):
        self._responder = responder
        self.calls = 0

    def post(self, url, json=None):
        self.calls += 1
        return _FakePostContext(self._responder(self.calls, url, json))


def _make_fake_harness_modules():
    """Minimal mirrors of the pinned evaluation submodule's retry loops."""

    class LLMClient:
        # The harness's signature at the pinned commit: timeout is a keyword default.
        def __init__(
            self,
            model="gpt-4o",
            provider="openai",
            rpm=200,
            timeout=120.0,
            max_retries=5,
            client=None,
            **kwargs,
        ):
            self.model = model
            self.provider = provider
            self.max_retries = max_retries
            self.timeout = timeout
            self._client = client

        async def generate(self, system, user, temperature=0, max_tokens=4096):
            for attempt in range(self.max_retries):
                try:
                    resp = await self._client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": user}],
                    )
                    return resp.choices[0].message.content
                except Exception:
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(0)
            return ""

        async def generate_structured(self, system, user, response_format=None, temperature=0, max_tokens=4096):
            for attempt in range(self.max_retries):
                try:
                    resp = await self._client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": user}],
                        response_format={"type": "json_object"},
                    )
                    return json.loads(resp.choices[0].message.content)
                except Exception:
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(0)
            return {} if response_format is None else None

    class Mem0Client:
        def __init__(self, host="http://mem0:8000", max_retries=5, retry_delay=0.0, session=None, **kwargs):
            self.host = host
            self.max_retries = max_retries
            self.retry_delay = retry_delay
            self._session = session

        async def _get_session(self):
            return self._session

        async def add(self, messages, user_id, **kwargs):
            session = await self._get_session()
            for attempt in range(self.max_retries):
                try:
                    payload = {"messages": messages, "user_id": user_id}
                    async with session.post(f"{self.host}/memories", json=payload) as resp:
                        if resp.status >= 500:
                            raise RuntimeError(f"HTTP {resp.status}")
                        resp.raise_for_status()
                        return await resp.json()
                except Exception:
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(self.retry_delay)
                    else:
                        return None

        async def search(self, query, user_id, top_k=10, **kwargs):
            session = await self._get_session()
            async with session.post(f"{self.host}/search", json={"query": query, "user_id": user_id}) as resp:
                resp.raise_for_status()
                return (await resp.json()).get("results", [])

    llm_client_mod = types.ModuleType("benchmarks.common.llm_client")
    llm_client_mod.LLMClient = LLMClient
    mem0_client_mod = types.ModuleType("benchmarks.common.mem0_client")
    mem0_client_mod.Mem0Client = Mem0Client
    common = types.ModuleType("benchmarks.common")
    common.llm_client = llm_client_mod
    common.mem0_client = mem0_client_mod
    return common, llm_client_mod, mem0_client_mod


def _mock_openai_client(handler):
    transport = httpx.MockTransport(handler)
    return openai.AsyncOpenAI(
        api_key="test-key",
        base_url="https://provider.test/v1",
        http_client=httpx.AsyncClient(transport=transport),
    )


@pytest.fixture
def nightly(monkeypatch):
    common, llm_client_mod, mem0_client_mod = _make_fake_harness_modules()
    monkeypatch.setitem(sys.modules, "benchmarks", types.ModuleType("benchmarks"))
    monkeypatch.setitem(sys.modules, "benchmarks.common", common)
    monkeypatch.setitem(sys.modules, "benchmarks.common.llm_client", llm_client_mod)
    monkeypatch.setitem(sys.modules, "benchmarks.common.mem0_client", mem0_client_mod)

    spec = importlib.util.spec_from_file_location("nightly", Path(__file__).with_name("nightly.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_harness_default_timeout_outlasts_a_slow_local_judge(nightly):
    # 2026-11-12: the judge moved to a dense 27B that decodes at about 6 tokens per second and thinks first.
    # The harness's 120s default expired on most answers, each retried five times, and four nightly runs
    # in a row died at the six hour job limit having scored a third of the questions.
    nightly.give_the_judge_time()

    assert harness_client(model="judge", provider="openai", rpm=200).timeout == nightly.GENERATION_TIMEOUT_SECONDS
    assert nightly.GENERATION_TIMEOUT_SECONDS > 120


def test_an_explicit_timeout_from_the_harness_still_wins(nightly):
    nightly.give_the_judge_time()

    assert harness_client(model="judge", timeout=30.0).timeout == 30.0


def test_a_harness_that_dropped_the_timeout_parameter_is_refused(nightly):
    # A submodule bump that renames the parameter would otherwise swallow the value in **kwargs.
    class Renamed:
        def __init__(self, model="gpt-4o", request_timeout=120.0, **kwargs):
            pass

    sys.modules["benchmarks.common.llm_client"].LLMClient = Renamed

    with pytest.raises(RuntimeError, match="no longer takes a timeout"):
        nightly.give_the_judge_time()


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (429, {"error": {"message": "You exceeded your current quota", "code": "insufficient_quota"}}),
        (429, {"error": {"message": "You have no credits remaining"}}),
        (401, {"error": {"message": "Incorrect API key provided"}}),
        (403, {"error": {"message": "Forbidden"}}),
    ],
)
def test_llm_non_retryable_provider_errors_stop_without_retrying(nightly, status, body):
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(status, json=body)

    nightly.guard_llm_client(nightly.RunGuard())
    client = harness_client(model="judge", max_retries=5, client=_mock_openai_client(handler))

    with pytest.raises(nightly.FatalProviderError):
        asyncio.run(client.generate(system="", user="hello"))

    assert attempts == 1


def test_llm_structured_429_insufficient_quota_stops_without_retrying(nightly):
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429,
            json={"error": {"message": "You exceeded your current quota", "code": "insufficient_quota"}},
        )

    nightly.guard_llm_client(nightly.RunGuard())
    client = harness_client(model="judge", max_retries=5, client=_mock_openai_client(handler))

    with pytest.raises(nightly.FatalProviderError):
        asyncio.run(client.generate_structured(system="", user="judge this"))

    assert attempts == 1


def test_llm_transient_429_still_retries_and_succeeds(nightly):
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                json={"error": {"message": "Rate limit reached for requests", "code": "rate_limit_exceeded"}},
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "judge",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            },
        )

    nightly.guard_llm_client(nightly.RunGuard())
    client = harness_client(model="judge", max_retries=5, client=_mock_openai_client(handler))

    assert asyncio.run(client.generate(system="", user="hello")) == "ok"
    assert attempts == 2


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (429, {"error": {"message": "You exceeded your current quota", "code": "insufficient_quota"}}),
        (429, {"error": {"message": "You have no credits remaining"}}),
        (401, {"detail": "unauthorized"}),
        (403, {"detail": "forbidden"}),
        (502, {"code": "provider_quota_exhausted", "detail": "quota exhausted"}),
        (502, {"code": "provider_auth_failed", "detail": "auth failed"}),
    ],
)
def test_mem0_extraction_non_retryable_errors_stop_without_retrying(nightly, status, body):
    session = _FakeSession(lambda _n, _url, _payload: _FakeHTTPResponse(status, body))
    guard = nightly.RunGuard()
    nightly.guard_mem0_client(guard)
    client = mem0_client(max_retries=5, retry_delay=0.0, session=session)

    with pytest.raises(nightly.FatalProviderError):
        asyncio.run(client.add([{"role": "user", "content": "hi"}], user_id="locomo_0"))

    assert session.calls == 1
    assert guard.extraction_errors == 1


def test_mem0_extraction_failures_past_threshold_abort_run(nightly):
    session = _FakeSession(
        lambda _n, _url, _payload: _FakeHTTPResponse(502, {"code": "provider_unavailable", "detail": "down"})
    )
    guard = nightly.RunGuard(max_extraction_failures=2)
    nightly.guard_mem0_client(guard)
    client = mem0_client(max_retries=2, retry_delay=0.0, session=session)

    async def run_four_chunks():
        assert await client.add([{"role": "user", "content": "1"}], user_id="u") is None
        assert await client.add([{"role": "user", "content": "2"}], user_id="u") is None
        with pytest.raises(nightly.FatalProviderError, match="Extraction failed"):
            await client.add([{"role": "user", "content": "3"}], user_id="u")
        # Once aborted, later concurrent chunks stop before hitting the server again.
        calls_at_abort = session.calls
        with pytest.raises(nightly.FatalProviderError):
            await client.add([{"role": "user", "content": "4"}], user_id="u")
        assert session.calls == calls_at_abort

    asyncio.run(run_four_chunks())
    assert guard.extraction_errors == 3
    assert session.calls == 6  # 3 chunks * 2 retries each; 4th chunk never sent


def test_a_mem0_client_that_dropped_expected_methods_is_refused(nightly):
    class Renamed:
        pass

    sys.modules["benchmarks.common.mem0_client"].Mem0Client = Renamed

    with pytest.raises(RuntimeError, match="Mem0Client"):
        nightly.guard_mem0_client(nightly.RunGuard())


def test_nightly_run_with_429_insufficient_quota_exits_nonzero_skips_timestamp_and_bounds_retries(
    nightly, monkeypatch, tmp_path
):
    # 2026-12-19: extraction ran out of prepaid credits mid-run, retried for 3 hours,
    # and still pushed mem0_locomo_last_success_timestamp_seconds and a starved score.
    monkeypatch.setattr(nightly, "OUT", tmp_path)
    monkeypatch.setenv("CONVERSATIONS", "0")
    monkeypatch.setenv("JUDGE_MODEL", "judge")
    monkeypatch.setenv("PUSHGATEWAY_URL", "http://pushgateway.test")

    session = _FakeSession(
        lambda _n, _url, _payload: _FakeHTTPResponse(
            429,
            {"error": {"message": "You exceeded your current quota", "code": "insufficient_quota"}},
        )
    )
    pushed_puts = []
    pushed_posts = []

    class _OK:
        def raise_for_status(self):
            pass

    monkeypatch.setattr(nightly.requests, "put", lambda url, data, timeout: (pushed_puts.append((url, data)), _OK())[1])
    monkeypatch.setattr(
        nightly.requests, "post", lambda url, data, timeout: (pushed_posts.append((url, data)), _OK())[1]
    )

    def fake_run_module(mod_name, run_name=None):
        assert mod_name == "benchmarks.locomo.run"
        client = mem0_client(max_retries=5, retry_delay=0.0, session=session)

        async def ingest_many_chunks():
            for i in range(20):
                await client.add([{"role": "user", "content": f"turn {i}"}], user_id="locomo_0")

        asyncio.run(ingest_many_chunks())

    monkeypatch.setattr(nightly.runpy, "run_module", fake_run_module)

    def run_in_process(cmd, check=False):
        idx = cmd.index("--harness")
        try:
            nightly.run_harness(cmd[idx + 1 :])
        except SystemExit as exc:
            if check and exc.code:
                raise subprocess.CalledProcessError(exc.code, cmd) from exc

    monkeypatch.setattr(nightly.subprocess, "run", run_in_process)

    with pytest.raises(SystemExit) as exc:
        nightly.main()

    assert exc.value.code != 0
    assert session.calls == 1
    assert not (tmp_path / "metrics.json").exists()
    assert pushed_puts == []
    assert len(pushed_posts) == 1
    url, body = pushed_posts[0]
    assert url == f"http://pushgateway.test/metrics/job/{nightly.JOB}"
    assert "mem0_locomo_extraction_errors 1" in body
    assert "mem0_locomo_last_success_timestamp_seconds" not in body
    assert "mem0_locomo_score" not in body


def test_nightly_run_with_llm_429_insufficient_quota_exits_nonzero_and_bounds_retries(
    nightly, monkeypatch, tmp_path
):
    monkeypatch.setattr(nightly, "OUT", tmp_path)
    monkeypatch.setenv("CONVERSATIONS", "0")
    monkeypatch.setenv("JUDGE_MODEL", "judge")
    monkeypatch.setenv("PUSHGATEWAY_URL", "http://pushgateway.test")

    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429,
            json={"error": {"message": "You exceeded your current quota", "code": "insufficient_quota"}},
        )

    pushed_puts = []
    pushed_posts = []

    class _OK:
        def raise_for_status(self):
            pass

    monkeypatch.setattr(nightly.requests, "put", lambda url, data, timeout: (pushed_puts.append((url, data)), _OK())[1])
    monkeypatch.setattr(
        nightly.requests, "post", lambda url, data, timeout: (pushed_posts.append((url, data)), _OK())[1]
    )

    def fake_run_module(mod_name, run_name=None):
        client = harness_client(model="judge", max_retries=5, client=_mock_openai_client(handler))
        asyncio.run(client.generate(system="", user="answer this"))

    monkeypatch.setattr(nightly.runpy, "run_module", fake_run_module)

    def run_in_process(cmd, check=False):
        idx = cmd.index("--harness")
        try:
            nightly.run_harness(cmd[idx + 1 :])
        except SystemExit as exc:
            if check and exc.code:
                raise subprocess.CalledProcessError(exc.code, cmd) from exc

    monkeypatch.setattr(nightly.subprocess, "run", run_in_process)

    with pytest.raises(SystemExit) as exc:
        nightly.main()

    assert exc.value.code != 0
    assert attempts == 1
    assert not (tmp_path / "metrics.json").exists()
    assert pushed_puts == []
    assert pushed_posts == []


def test_nightly_run_with_extraction_failures_past_threshold_exits_nonzero_and_pushes_error_gauge(
    nightly, monkeypatch, tmp_path
):
    monkeypatch.setattr(nightly, "OUT", tmp_path)
    monkeypatch.setattr(nightly, "MAX_EXTRACTION_FAILURES", 2)
    monkeypatch.setenv("CONVERSATIONS", "0")
    monkeypatch.setenv("JUDGE_MODEL", "judge")
    monkeypatch.setenv("PUSHGATEWAY_URL", "http://pushgateway.test")

    session = _FakeSession(
        lambda _n, _url, _payload: _FakeHTTPResponse(502, {"code": "provider_unavailable", "detail": "down"})
    )
    pushed_puts = []
    pushed_posts = []

    class _OK:
        def raise_for_status(self):
            pass

    monkeypatch.setattr(nightly.requests, "put", lambda url, data, timeout: (pushed_puts.append((url, data)), _OK())[1])
    monkeypatch.setattr(
        nightly.requests, "post", lambda url, data, timeout: (pushed_posts.append((url, data)), _OK())[1]
    )

    def fake_run_module(mod_name, run_name=None):
        client = mem0_client(max_retries=2, retry_delay=0.0, session=session)

        async def ingest_many_chunks():
            for i in range(20):
                await client.add([{"role": "user", "content": f"turn {i}"}], user_id="locomo_0")

        asyncio.run(ingest_many_chunks())

    monkeypatch.setattr(nightly.runpy, "run_module", fake_run_module)

    def run_in_process(cmd, check=False):
        idx = cmd.index("--harness")
        try:
            nightly.run_harness(cmd[idx + 1 :])
        except SystemExit as exc:
            if check and exc.code:
                raise subprocess.CalledProcessError(exc.code, cmd) from exc

    monkeypatch.setattr(nightly.subprocess, "run", run_in_process)

    with pytest.raises(SystemExit) as exc:
        nightly.main()

    assert exc.value.code != 0
    assert session.calls == 6  # 3 chunks * 2 retries; stopped at limit + 1 instead of 20 chunks
    assert not (tmp_path / "metrics.json").exists()
    assert pushed_puts == []
    assert len(pushed_posts) == 1
    assert "mem0_locomo_extraction_errors 3" in pushed_posts[0][1]
    assert "mem0_locomo_last_success_timestamp_seconds" not in pushed_posts[0][1]


def test_healthy_exposition_includes_extraction_errors(nightly, monkeypatch):
    monkeypatch.setenv("JUDGE_MODEL", "judge")
    monkeypatch.setenv("COMMIT_SHA", "abc123")
    body = nightly.exposition(
        {
            "score": {"overall": 91.0},
            "accuracy": {"overall": 91.0},
            "questions": 10,
            "memories_extracted": 50,
            "memory_tokens_mean": 12.5,
            "returned_tokens_mean": 80.0,
            "extraction_errors": 0,
        },
        duration=42.0,
    )
    assert "mem0_locomo_extraction_errors 0" in body
    assert "mem0_locomo_last_success_timestamp_seconds " in body


def _always(status, body):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status, json=body)

    return handler, calls


def test_one_lost_extraction_chunk_aborts_by_default(nightly):
    # A run that lost even one chunk to the provider scores a conversation it never fully read.
    session = _FakeSession(
        lambda _n, _url, _payload: _FakeHTTPResponse(502, {"code": "provider_unavailable", "detail": "down"})
    )
    guard = nightly.RunGuard()
    nightly.guard_mem0_client(guard)
    client = mem0_client(max_retries=2, retry_delay=0.0, session=session)

    with pytest.raises(nightly.FatalProviderError, match="Extraction failed"):
        asyncio.run(client.add([{"role": "user", "content": "hi"}], user_id="locomo_0"))

    assert session.calls == 2


def test_an_answer_lost_to_transient_provider_errors_aborts_the_run(nightly):
    # 2026-12-19: blank answers from a starved provider were judged WRONG and posted as a quality drop.
    handler, calls = _always(500, {"error": {"message": "upstream exploded"}})
    guard = nightly.RunGuard()
    nightly.guard_llm_client(guard)
    client = harness_client(model="answerer", max_retries=3, client=_mock_openai_client(handler))

    with pytest.raises(nightly.FatalProviderError, match="no model answer"):
        asyncio.run(client.generate(system="", user="answer this"))

    assert len(calls) == 3  # transient errors keep their bounded retries
    assert guard.answer_errors == 1


def test_a_verdict_lost_to_transient_provider_errors_aborts_the_run(nightly):
    handler, calls = _always(503, {"error": {"message": "overloaded"}})
    guard = nightly.RunGuard()
    nightly.guard_llm_client(guard)
    client = harness_client(model="judge", max_retries=2, client=_mock_openai_client(handler))

    with pytest.raises(nightly.FatalProviderError, match="no model answer"):
        asyncio.run(client.generate_structured(system="", user="judge this"))

    assert len(calls) == 2
    assert guard.answer_errors == 1


def test_a_provider_error_followed_by_an_answer_is_not_counted(nightly):
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(500, json={"error": {"message": "blip"}})
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "answerer",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            },
        )

    guard = nightly.RunGuard()
    nightly.guard_llm_client(guard)
    client = harness_client(model="answerer", max_retries=3, client=_mock_openai_client(handler))

    assert asyncio.run(client.generate(system="", user="answer this")) == "ok"
    assert guard.answer_errors == 0


def test_an_empty_answer_with_no_provider_error_is_left_to_the_judge(nightly):
    # The model answering nothing is a quality result, not an outage.
    def handler(request):
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "answerer",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
            },
        )

    guard = nightly.RunGuard()
    nightly.guard_llm_client(guard)
    client = harness_client(model="answerer", max_retries=3, client=_mock_openai_client(handler))

    assert asyncio.run(client.generate(system="", user="answer this")) == ""
    assert guard.answer_errors == 0


def test_nightly_run_with_a_lost_answer_exits_nonzero_and_posts_no_score(nightly, monkeypatch, tmp_path):
    monkeypatch.setattr(nightly, "OUT", tmp_path)
    monkeypatch.setenv("CONVERSATIONS", "0")
    monkeypatch.setenv("JUDGE_MODEL", "judge")
    monkeypatch.setenv("PUSHGATEWAY_URL", "http://pushgateway.test")

    handler, calls = _always(500, {"error": {"message": "upstream exploded"}})
    pushed_puts = []

    class _OK:
        def raise_for_status(self):
            pass

    monkeypatch.setattr(nightly.requests, "put", lambda url, data, timeout: (pushed_puts.append((url, data)), _OK())[1])
    monkeypatch.setattr(nightly.requests, "post", lambda url, data, timeout: _OK())

    def fake_run_module(mod_name, run_name=None):
        client = harness_client(model="answerer", max_retries=2, client=_mock_openai_client(handler))
        asyncio.run(client.generate(system="", user="answer this"))

    monkeypatch.setattr(nightly.runpy, "run_module", fake_run_module)

    def run_in_process(cmd, check=False):
        idx = cmd.index("--harness")
        try:
            nightly.run_harness(cmd[idx + 1 :])
        except SystemExit as exc:
            if check and exc.code:
                raise subprocess.CalledProcessError(exc.code, cmd) from exc

    monkeypatch.setattr(nightly.subprocess, "run", run_in_process)

    with pytest.raises(SystemExit) as exc:
        nightly.main()

    assert exc.value.code != 0
    assert len(calls) == 2
    assert not (tmp_path / "metrics.json").exists()
    assert pushed_puts == []
