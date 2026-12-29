"""Runs LOCOMO against the nightly stack and turns the result into metrics.

Exists so extraction and end-to-end answer quality, which the per-PR gate in
tests/quality/ cannot see without a real LLM, still get a trend line and an
alert. Pushes to a Prometheus Pushgateway when PUSHGATEWAY_URL is set.
"""

import asyncio
import contextvars
import inspect
import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

import psycopg
import requests

OUT = Path("/out")
CUTOFF = 10
JOB = "mem0_locomo_nightly"
EXTRACTION_ERRORS_FILE = "extraction_errors.json"
# A chunk the provider never extracted is a conversation scored on part of
# itself, so one is enough to make the score meaningless.
MAX_EXTRACTION_FAILURES = 0

# Server-side codes from server/errors.py that will not recover on retry.
NON_RETRYABLE_SERVER_CODES = frozenset({"provider_auth_failed", "provider_quota_exhausted"})

# How long one answer or one verdict may take. The harness allows 120s and has
# no flag for it, which was fine while the judge was a model that answered in
# seconds. Since 2026-11-12 it runs a dense 27B that decodes at about 6 tokens
# per second and thinks before it answers, so most generations ran past 120s,
# each was retried five times, and the run died at the job limit having scored a
# third of the questions. 900s is room for a few thousand tokens at that speed.
GENERATION_TIMEOUT_SECONDS = 900


class FatalProviderError(RuntimeError):
    """Non-retryable provider error, extraction failure limit reached, or an item left without a model answer."""


class _StopRetrying(BaseException):
    """Unwinds the submodule's `except Exception:` retry loop without duplicating its body."""

    def __init__(self, error: FatalProviderError):
        self.error = error


class RunGuard:
    """Shared failure state across concurrent harness tasks in one run."""

    def __init__(self, max_extraction_failures: int = MAX_EXTRACTION_FAILURES):
        self.max_extraction_failures = max_extraction_failures
        self.extraction_errors = 0
        self.answer_errors = 0
        self.fatal_error: FatalProviderError | None = None

    def check_aborted(self) -> None:
        if self.fatal_error is not None:
            raise self.fatal_error

    def abort(self, error: FatalProviderError, *, extraction: bool = False) -> FatalProviderError:
        if extraction:
            self.extraction_errors += 1
        if self.fatal_error is None:
            self.fatal_error = error
        return self.fatal_error

    def record_extraction_failure(self) -> None:
        self.extraction_errors += 1
        if self.extraction_errors > self.max_extraction_failures:
            raise self.abort(
                FatalProviderError(
                    f"Extraction failed {self.extraction_errors} times "
                    f"(limit {self.max_extraction_failures}); aborting run"
                )
            )

    def record_answer_failure(self, call: str, model: str) -> None:
        # The harness judges a blank answer WRONG and a blank verdict WRONG, so
        # one item lost to the provider already skews the score with no trace.
        self.answer_errors += 1
        raise self.abort(
            FatalProviderError(f"{call} for {model} got no model answer after provider errors; aborting run")
        )


def _body_indicates_quota_exhausted(text: str) -> bool:
    lowered = text.lower()
    return "insufficient_quota" in lowered or "no credits" in lowered


def is_fatal_provider_error(exc: BaseException) -> bool:
    name = type(exc).__name__
    status = getattr(exc, "status_code", getattr(exc, "status", None))
    if name in ("AuthenticationError", "PermissionDeniedError") or status in (401, 403):
        return True
    if name == "RateLimitError" or status == 429:
        code = getattr(exc, "code", None)
        if isinstance(code, str) and code.lower() == "insufficient_quota":
            return True
        body = getattr(exc, "body", None)
        return _body_indicates_quota_exhausted(f"{exc} {body or ''}")
    return False


def fatal_http_error(status: int, body: str) -> str | None:
    if status in (401, 403):
        return f"Provider authentication failed (HTTP {status})"
    if status < 400:
        return None
    try:
        parsed = json.loads(body)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict):
        code = parsed.get("code")
        if code in NON_RETRYABLE_SERVER_CODES:
            detail = parsed.get("detail") or code
            return f"Non-retryable upstream error ({code}): {detail}"
    if _body_indicates_quota_exhausted(body):
        return f"Provider quota or credits exhausted (HTTP {status})"
    return None


def give_the_judge_time():
    """Raises the harness's default generation timeout, leaving an explicit one alone."""
    from benchmarks.common import llm_client

    original = llm_client.LLMClient.__init__
    # NOTE: if a bump of the evaluation submodule renames this parameter, the
    # value below lands in **kwargs, is ignored, and the 120s default is back
    # with nothing to show for it. Fail here instead.
    if "timeout" not in inspect.signature(original).parameters:
        raise RuntimeError("the harness's LLMClient no longer takes a timeout; see GENERATION_TIMEOUT_SECONDS")

    def patient(self, *args, **kwargs):
        kwargs.setdefault("timeout", GENERATION_TIMEOUT_SECONDS)
        original(self, *args, **kwargs)

    llm_client.LLMClient.__init__ = patient


# How the latest provider call inside one generate/generate_structured ended.
# The value is a dict, not a flag, because before Python 3.12 asyncio.wait_for
# runs the call in a task with a copied context: rebinding the var there would
# not reach the caller, mutating the shared dict does.
_last_call = contextvars.ContextVar("nightly_last_call", default=None)


def _note_call(failed: bool) -> None:
    outcome = _last_call.get()
    if outcome is not None:
        outcome["failed"] = failed


def _wrap_create(create_fn):
    async def checked_create(*args, **kwargs):
        try:
            resp = await create_fn(*args, **kwargs)
        except asyncio.CancelledError:
            # The harness's asyncio.wait_for timeout lands here as a cancellation.
            _note_call(failed=True)
            raise
        except Exception as exc:
            _note_call(failed=True)
            if is_fatal_provider_error(exc):
                err = FatalProviderError(f"Non-retryable provider error: {exc}")
                err.__cause__ = exc
                raise _StopRetrying(err)
            raise
        _note_call(failed=False)
        return resp

    return checked_create


def guard_llm_client(guard: RunGuard | None = None) -> RunGuard:
    """Stops LLMClient on non-retryable provider errors instead of retrying and scoring blanks."""
    from benchmarks.common import llm_client

    guard = guard or RunGuard()
    cls = llm_client.LLMClient
    for attr in ("generate", "generate_structured"):
        if not callable(getattr(cls, attr, None)):
            raise RuntimeError(f"the harness's LLMClient no longer exposes {attr}")

    original_init = cls.__init__
    original_generate = cls.generate
    original_structured = cls.generate_structured

    def guarded_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        client = getattr(self, "_client", None)
        if client is None:
            return
        # NOTE: LLMClient already runs its own retry loop; leaving the SDK's
        # default max_retries=2 multiplies retries and retries 429 quota errors
        # before our check sees them.
        if hasattr(client, "with_options"):
            client = client.with_options(max_retries=0)
            self._client = client
        chat = getattr(client, "chat", None)
        completions = getattr(chat, "completions", None)
        if completions is not None and callable(getattr(completions, "create", None)):
            completions.create = _wrap_create(completions.create)
        messages = getattr(client, "messages", None)
        if messages is not None and callable(getattr(messages, "create", None)):
            messages.create = _wrap_create(messages.create)

    def _wrap_call(fn):
        async def wrapper(self, *args, **kwargs):
            guard.check_aborted()
            outcome = {"failed": False}
            token = _last_call.set(outcome)
            try:
                result = await fn(self, *args, **kwargs)
            except _StopRetrying as stop:
                raise guard.abort(stop.error) from stop.error.__cause__
            finally:
                _last_call.reset(token)
            # The harness returns "" or {} or None once its retries run out.
            # Empty after a final attempt that failed means the provider, not
            # the model, left this item without an answer.
            if outcome["failed"] and not result:
                guard.record_answer_failure(fn.__name__, getattr(self, "model", "?"))
            return result

        return wrapper

    cls.__init__ = guarded_init
    cls.generate = _wrap_call(original_generate)
    cls.generate_structured = _wrap_call(original_structured)
    return guard


class _CheckedPost:
    def __init__(self, ctx):
        self._ctx = ctx

    async def __aenter__(self):
        resp = await self._ctx.__aenter__()
        if resp.status >= 400:
            body = await resp.text()
            reason = fatal_http_error(resp.status, body)
            if reason is not None:
                await self._ctx.__aexit__(None, None, None)
                raise _StopRetrying(FatalProviderError(reason))
        return resp

    async def __aexit__(self, exc_type, exc, tb):
        return await self._ctx.__aexit__(exc_type, exc, tb)


def guard_mem0_client(guard: RunGuard | None = None) -> RunGuard:
    """Fails fast on non-retryable extraction errors and caps total ingest failures."""
    from benchmarks.common import mem0_client

    guard = guard or RunGuard()
    cls = mem0_client.Mem0Client
    for attr in ("_get_session", "add", "search"):
        if not callable(getattr(cls, attr, None)):
            raise RuntimeError(f"the harness's Mem0Client no longer exposes {attr}")

    original_get_session = cls._get_session
    original_add = cls.add
    original_search = cls.search

    async def guarded_get_session(self, *args, **kwargs):
        session = await original_get_session(self, *args, **kwargs)
        if session is not None and not getattr(session, "_nightly_guarded", False):
            original_post = session.post
            session.post = lambda *a, **kw: _CheckedPost(original_post(*a, **kw))
            session._nightly_guarded = True
        return session

    async def guarded_add(self, *args, **kwargs):
        guard.check_aborted()
        try:
            result = await original_add(self, *args, **kwargs)
        except _StopRetrying as stop:
            raise guard.abort(stop.error, extraction=True) from stop.error.__cause__
        if result is None:
            guard.record_extraction_failure()
        return result

    async def guarded_search(self, *args, **kwargs):
        guard.check_aborted()
        try:
            return await original_search(self, *args, **kwargs)
        except _StopRetrying as stop:
            raise guard.abort(stop.error) from stop.error.__cause__

    cls._get_session = guarded_get_session
    cls.add = guarded_add
    cls.search = guarded_search
    return guard


def _output_dir_from_argv(argv) -> Path:
    for i, arg in enumerate(argv):
        if arg == "--output-dir" and i + 1 < len(argv):
            return Path(argv[i + 1])
        if arg.startswith("--output-dir="):
            return Path(arg.split("=", 1)[1])
    return OUT


def _write_extraction_errors(out_dir: Path, count: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / EXTRACTION_ERRORS_FILE).write_text(json.dumps({"extraction_errors": count}) + "\n")


def _read_extraction_errors(out_dir: Path) -> int:
    path = out_dir / EXTRACTION_ERRORS_FILE
    if not path.exists():
        return 0
    return int(json.loads(path.read_text()).get("extraction_errors", 0))


def run_harness(argv):
    # In this process, because the timeout and retry loops live inside the
    # harness and the only way to reach them is to be the interpreter that imports it.
    guard = RunGuard(max_extraction_failures=MAX_EXTRACTION_FAILURES)
    give_the_judge_time()
    guard_llm_client(guard)
    guard_mem0_client(guard)
    out_dir = _output_dir_from_argv(argv)
    sys.argv = ["benchmarks.locomo.run", *argv]
    try:
        runpy.run_module("benchmarks.locomo.run", run_name="__main__")
    except FatalProviderError as exc:
        print(f"fatal: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    finally:
        _write_extraction_errors(out_dir, guard.extraction_errors)


def run_benchmark():
    cmd = [
        sys.executable, __file__, "--harness",
        "--project-name", "nightly",
        "--backend", "oss",
        "--mem0-host", "http://mem0:8000",
        "--conversations", os.environ["CONVERSATIONS"],
        "--top-k", str(CUTOFF),
        "--top-k-cutoffs", str(CUTOFF),
        "--provider", "openai",
        "--answerer-model", os.environ["JUDGE_MODEL"],
        "--judge-model", os.environ["JUDGE_MODEL"],
        # llama.cpp serves one request at a time; more workers only queue there.
        "--max-workers", "2",
        "--dataset-path", "/data/locomo10.json",
        "--output-dir", str(OUT),
    ]
    if os.environ.get("MAX_QUESTIONS"):
        cmd += ["--max-questions", os.environ["MAX_QUESTIONS"]]
    subprocess.run(cmd, check=True)


def estimate_tokens(text):
    # chars/4, the same estimate as the per-PR gate.
    return len(text) / 4


def collect():
    [results_path] = sorted(OUT.glob("locomo_results_*.json"))[-1:]
    results = json.loads(results_path.read_text())
    at_cutoff = results["metrics_by_cutoff"][f"top_{CUTOFF}"]
    evaluations = results["evaluations"]

    with psycopg.connect(os.environ["PG_DSN"]) as conn:
        count, mean_chars = conn.execute(
            "SELECT count(*), coalesce(avg(length(payload->>'data')), 0) "
            "FROM mem0_local WHERE payload->>'user_id' LIKE 'locomo_%'"
        ).fetchone()

    returned = [
        sum(estimate_tokens(r.get("memory", "")) for r in e["retrieval"]["search_results"][:CUTOFF])
        for e in evaluations
    ]
    return {
        "score": {"overall": at_cutoff["overall"]["avg_score"],
                  **{k: v["avg_score"] for k, v in at_cutoff["by_category"].items()}},
        "accuracy": {"overall": at_cutoff["overall"]["accuracy"],
                     **{k: v["accuracy"] for k, v in at_cutoff["by_category"].items()}},
        "questions": len(evaluations),
        "memories_extracted": count,
        "memory_tokens_mean": float(mean_chars) / 4,
        "returned_tokens_mean": sum(returned) / len(returned) if returned else 0.0,
    }


def exposition(metrics, duration):
    commit = os.environ.get("COMMIT_SHA", "unknown")
    judge = os.environ["JUDGE_MODEL"]
    lines = [f'mem0_locomo_run_info{{commit="{commit}",judge_model="{judge}"}} 1']
    for category, value in metrics["score"].items():
        lines.append(f'mem0_locomo_score{{category="{category}"}} {value}')
    for category, value in metrics["accuracy"].items():
        lines.append(f'mem0_locomo_accuracy{{category="{category}"}} {value}')
    lines += [
        f"mem0_locomo_questions {metrics['questions']}",
        f"mem0_locomo_memories_extracted {metrics['memories_extracted']}",
        f"mem0_locomo_extraction_errors {metrics.get('extraction_errors', 0)}",
        f"mem0_locomo_memory_tokens_mean {metrics['memory_tokens_mean']}",
        f"mem0_locomo_returned_tokens_mean {metrics['returned_tokens_mean']}",
        f"mem0_locomo_duration_seconds {duration}",
        f"mem0_locomo_last_success_timestamp_seconds {time.time()}",
    ]
    return "\n".join(lines) + "\n"


def push_extraction_errors(gateway: str, count: int) -> None:
    # NOTE: POST (not PUT) so Pushgateway only updates this gauge and keeps the
    # previous run's last_success_timestamp_seconds and scores intact.
    body = f"mem0_locomo_extraction_errors {count}\n"
    try:
        requests.post(f"{gateway}/metrics/job/{JOB}", data=body, timeout=30).raise_for_status()
    except requests.RequestException as exc:
        print(f"warning: failed to push extraction error gauge: {exc}", file=sys.stderr)


def main():
    started = time.time()
    gateway = os.environ.get("PUSHGATEWAY_URL")
    errors_path = OUT / EXTRACTION_ERRORS_FILE
    if errors_path.exists():
        errors_path.unlink()

    try:
        run_benchmark()
    except subprocess.CalledProcessError as exc:
        errors = _read_extraction_errors(OUT)
        if gateway and errors > 0:
            push_extraction_errors(gateway, errors)
        raise SystemExit(exc.returncode or 1) from exc

    errors = _read_extraction_errors(OUT)
    if errors > MAX_EXTRACTION_FAILURES:
        if gateway:
            push_extraction_errors(gateway, errors)
        print(
            f"fatal: extraction failed {errors} times (limit {MAX_EXTRACTION_FAILURES}); "
            "skipping score and success timestamp push",
            file=sys.stderr,
        )
        raise SystemExit(1)

    metrics = collect()
    metrics["extraction_errors"] = errors
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))

    if gateway:
        body = exposition(metrics, time.time() - started)
        # PUT replaces the whole group, so a category that disappears does not
        # linger with yesterday's value.
        requests.put(f"{gateway}/metrics/job/{JOB}", data=body, timeout=30).raise_for_status()
        print(f"pushed to {gateway}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--harness"]:
        run_harness(sys.argv[2:])
    else:
        main()
