from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

import pytest

from lazybridge import Agent, Session
from lazybridge.engines.codex import app_server
from lazybridge.engines.codex.app_server import (
    CodexAppServerClient,
    CodexRequestRejected,
    CodexTransportError,
    CodexTurnUncertain,
)
from lazybridge.engines.codex.engine import CodexEngine, _is_transient
from lazybridge.engines.coding import ApprovalDecision, ApprovalRequest, CodexPolicy, CodingAgentConfig
from lazybridge.ext.approval import Rule, TieredGate, ticket_gist

FIXTURE = str(Path(__file__).parent / "fixtures" / "fake_app_server.py")

# Bound every subprocess test so a broken fixture or protocol regression
# fails fast instead of hanging CI.
_TIMEOUT = 10.0


def test_run_idle_timeout_cancels_and_reaps_server(monkeypatch):
    reaped = []
    reap = app_server._reap

    async def record_reap(process):
        reaped.append(process)
        await reap(process)

    monkeypatch.setattr(app_server, "_reap", record_reap)
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "idle_silence"))
    agent = Agent(CodexEngine(client=client, stream_idle_timeout=0.2, request_timeout=5))
    start = time.monotonic()
    result = agent("go")
    assert not result.ok
    assert result.error.type == "TimeoutError"
    assert "went idle" in result.error.message
    assert time.monotonic() - start < 3
    assert len(reaped) == 1
    assert reaped[0].returncode is not None


@pytest.mark.parametrize(("scenario", "idle"), [("idle_steady", 0.3), ("idle_disabled", None)])
def test_run_idle_clock_resets_or_is_disabled(scenario, idle):
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, scenario))
    result = Agent(CodexEngine(client=client, stream_idle_timeout=idle, request_timeout=5))("go")
    assert result.ok


@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch):
    monkeypatch.setattr(app_server, "_STARTUP_RETRY_DELAY", (0.0, 0.0))


async def _call_tool(tool: str, arguments: dict) -> dict:
    assert tool == "get_quote"
    assert arguments == {"symbol": "AMZN"}
    return {"success": True, "contentItems": [{"type": "inputText", "text": "123.45"}]}


class _QuoteTool:
    name = "get_quote"
    description = "Return a quote"

    class _Def:
        parameters = {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}

    def definition(self):
        return self._Def()


def test_full_turn_round_trip_including_a_tool_call():
    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "happy"))
        chunks: list[str] = []

        async def on_text(chunk: str) -> None:
            chunks.append(chunk)

        result = await client.run(
            prompt="quote AMZN",
            model="gpt-5-codex",
            cwd=None,
            dynamic_tools=[
                {"type": "function", "name": "get_quote", "description": "d", "inputSchema": _QuoteTool._Def.parameters}
            ],
            on_tool_call=_call_tool,
            on_text=on_text,
        )
        return result, chunks

    result, chunks = asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))

    assert result.text == "AMZN is 123.45"
    assert result.model == "gpt-effective"
    # Usage is the last cumulative ``total`` reported by
    # thread/tokenUsage/updated, not the first one nor the per-call ``last``.
    assert result.input_tokens == 55
    assert result.output_tokens == 7
    # ``cachedInputTokens`` is a subset of ``inputTokens`` (OpenAI convention).
    assert result.cache_read_input_tokens == 40
    assert result.cache_creation_input_tokens == 0
    # The App Server reports no dollar cost under ChatGPT-plan auth.
    assert result.cost_usd == 0.0
    assert chunks == ["AMZN is ", "123.45"]


def test_thread_source_is_sent_on_a_new_thread():
    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "happy"))

        async def unexpected_tool_call(tool, arguments):
            raise AssertionError("no tool call was expected")

        return await client.run(
            prompt="just chat",
            model=None,
            cwd=None,
            dynamic_tools=[],
            on_tool_call=unexpected_tool_call,
            thread_source="lazybridge",
        )

    result = asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))
    # The fixture's own assertion (threadSource == "lazybridge" in the
    # thread/start params) is what actually proves the wire shape; reaching
    # a normal result means it passed.
    assert result.text == "AMZN is 123.45"


def test_thread_source_is_never_resent_on_resume():
    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "resume"))

        async def unexpected_tool_call(tool, arguments):
            raise AssertionError("no tool call was expected")

        # Passing thread_source alongside thread_id must NOT put it on the
        # wire — the fixture's resume_main asserts its absence.
        return await client.run(
            prompt="follow-up",
            model=None,
            cwd="C:/work",
            dynamic_tools=[{"type": "function", "name": "noop", "description": "d", "inputSchema": {}}],
            on_tool_call=unexpected_tool_call,
            thread_id="thread-1",
            thread_source="lazybridge",
        )

    result = asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))
    assert result.thread_id == "thread-1"


@pytest.mark.parametrize("reviewer", ["user", "auto_review"])
@pytest.mark.parametrize("method", ["thread/start", "thread/resume"])
async def test_approvals_reviewer_on_start_and_resume(method, reviewer):
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "approvals_reviewer", method, reviewer))
    config = CodingAgentConfig(
        codex=CodexPolicy(sandbox="workspace-write", approval_policy="on-request", approvals_reviewer=reviewer),
    )
    thread_id = "thread-1" if method == "thread/resume" else None
    agent = Agent(CodexEngine(client=client, config=config, thread_id=thread_id, request_timeout=_TIMEOUT))

    result = await agent.run("go")

    assert result.ok, result.error
    assert result.text() == "done"


async def test_approvals_reviewer_is_not_sent_when_approval_policy_is_never():
    # The "happy" scenario asserts approvalPolicy "never" and no approvalsReviewer.
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "happy"))
    config = CodingAgentConfig(codex=CodexPolicy(approval_policy="never", approvals_reviewer="auto_review"))
    agent = Agent(CodexEngine(client=client, config=config, request_timeout=_TIMEOUT))

    result = await agent.run("go")

    assert result.ok, result.error


_REVIEW_ACTION = {"type": "command", "command": "git status", "cwd": "C:/work", "source": "shell"}
_REVIEW_PARAMS = {
    "threadId": "thread-1",
    "turnId": "turn-1",
    "reviewId": "review-1",
    "targetItemId": "item-1",
    "action": _REVIEW_ACTION,
    "review": {"status": "approved", "riskLevel": "low", "rationale": "Read-only command"},
}


def _review_agent(session, params, phase="completed"):
    message = {"method": f"item/autoApprovalReview/{phase}", "params": params}
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "extra_message", json.dumps(message)))
    return Agent(CodexEngine(client=client, request_timeout=_TIMEOUT), session=session)


def _review_events(session):
    return [event for event in session.events.query() if event["event_type"] == "codex_auto_approval_review"]


@pytest.mark.parametrize("stream", [False, True])
async def test_completed_auto_review_is_audited_on_the_session(stream):
    with Session() as session:
        agent = _review_agent(session, _REVIEW_PARAMS)
        if stream:
            assert "".join([chunk async for chunk in agent.stream("go")]) == "done"
        else:
            result = await agent.run("go")
            assert result.ok, result.error

        (event,) = _review_events(session)
        assert event["run_id"]
        assert event["payload"] == {
            "review_id": "review-1",
            "target_item_id": "item-1",
            "action": _REVIEW_ACTION,
            "status": "approved",
            "risk_level": "low",
            "rationale": "Read-only command",
        }


@pytest.mark.parametrize(
    "params",
    [
        ["unexpected"],
        {**_REVIEW_PARAMS, "review": []},
        {**_REVIEW_PARAMS, "review": {"status": {}, "riskLevel": 3, "rationale": []}},
        {**_REVIEW_PARAMS, "action": {"type": "futureAction"}},
        {**_REVIEW_PARAMS, "review": {"status": "futureStatus"}},
    ],
)
async def test_malformed_or_unknown_auto_review_is_audited_without_failing_the_turn(params):
    with Session() as session:
        result = await _review_agent(session, params).run("go")

        assert result.ok, result.error
        (event,) = _review_events(session)
        assert event["payload"]["malformed"] is True


async def test_auto_review_audit_bounds_action_and_rationale():
    action = {**_REVIEW_ACTION, "command": "x" * 8000}
    review = {**_REVIEW_PARAMS["review"], "rationale": "y" * 8000}
    with Session() as session:
        result = await _review_agent(session, {**_REVIEW_PARAMS, "action": action, "review": review}).run("go")

        assert result.ok, result.error
        (event,) = _review_events(session)
        payload = event["payload"]
        assert payload["action_truncated"] is True
        assert len(json.dumps(payload["action"])) <= 4200
        assert len(payload["rationale"]) == 2048
        assert "malformed" not in payload


async def test_deeply_nested_auto_review_action_survives_session_redaction():
    action = "unexpected"
    for _ in range(550):
        action = [action]

    with Session() as session:
        result = await _review_agent(session, {**_REVIEW_PARAMS, "action": action}).run("go")

        assert result.ok, result.error
        (event,) = _review_events(session)
        assert event["payload"]["malformed"] is True
        assert "unexpected" in event["payload"]["action"]


async def test_started_auto_review_is_not_a_completed_audit_entry():
    with Session() as session:
        result = await _review_agent(session, _REVIEW_PARAMS, phase="started").run("go")

        assert result.ok, result.error
        assert _review_events(session) == []


def test_no_tools_requested_skips_the_tool_round_trip():
    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "happy"))

        async def unexpected_tool_call(tool, arguments):
            raise AssertionError("no tool call was expected")

        return await client.run(
            prompt="just chat",
            model=None,
            cwd=None,
            dynamic_tools=[],
            on_tool_call=unexpected_tool_call,
        )

    result = asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))

    assert result.text == "AMZN is 123.45"


def test_a_server_tool_call_id_colliding_with_a_pending_request_still_works():
    """The server numbers its requests to us independently of our own.

    If ``item/tool/call`` arrives carrying an id we still have in flight
    (here: our own ``turn/start``), dispatching on the id alone would
    resolve that request's future with the tool-call params and never
    answer the tool call — the run would then hang until the engine's
    request_timeout fires.
    """

    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "id_collision"))
        return await client.run(
            prompt="quote AMZN",
            model=None,
            cwd=None,
            dynamic_tools=[
                {"type": "function", "name": "get_quote", "description": "d", "inputSchema": _QuoteTool._Def.parameters}
            ],
            on_tool_call=_call_tool,
        )

    result = asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))

    assert result.text == "AMZN is 123.45"


def test_a_terminal_error_notification_raises_and_a_retryable_one_does_not():
    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "error_notification"))
        return await client.run(prompt="quote AMZN", model=None, cwd=None, dynamic_tools=[], on_tool_call=_call_tool)

    with pytest.raises(RuntimeError, match="stream disconnected"):
        asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))


def test_a_failed_turn_status_raises_with_the_reported_message():
    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "turn_failed"))
        return await client.run(
            prompt="quote AMZN",
            model=None,
            cwd=None,
            dynamic_tools=[],
            on_tool_call=_call_tool,
        )

    with pytest.raises(RuntimeError, match="rate limited"):
        asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))


@pytest.mark.parametrize("params", [["unexpected"], "unexpected", {}], ids=["list", "string", "empty"])
async def test_approval_request_without_object_params_uses_empty_payload(params):
    seen = []

    async def gate(request):
        seen.append(request)
        return ApprovalDecision.deny("Missing details")

    message = {"id": 0, "method": "item/fileChange/requestApproval", "params": params}
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "extra_message", json.dumps(message)))
    result = await asyncio.wait_for(
        client.run(prompt="go", model=None, cwd=None, dynamic_tools=[], on_tool_call=_call_tool, approval_gate=gate),
        timeout=_TIMEOUT,
    )

    assert result.text == "done"
    (request,) = seen
    assert request.name == "file changes"
    assert request.arguments == request.raw == {}
    assert request.display_arguments == {"item": "item not announced"}


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("item/agentMessage/delta", None),
        ("thread/tokenUsage/updated", ["unexpected"]),
        ("error", {"willRetry": True, "error": "unexpected"}),
    ],
    ids=["delta-null", "usage-list", "retryable-error-string"],
)
async def test_notifications_without_object_payloads_do_not_end_the_turn(method, params):
    progress = {"on_activity": asyncio.Event().set}
    message = {"method": method, "params": params}
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "extra_message", json.dumps(message)))
    result = await asyncio.wait_for(
        client.run(prompt="go", model=None, cwd=None, dynamic_tools=[], on_tool_call=_call_tool, progress=progress),
        timeout=_TIMEOUT,
    )

    assert result.text == "done"
    assert not progress.get("rejected")


@pytest.mark.parametrize(
    ("method", "params", "timing"),
    [
        ("error", {"willRetry": False, "error": {}}, "after_ack"),
        ("error", {"willRetry": False, "error": None}, "after_ack"),
        ("error", {"willRetry": False}, "after_ack"),
        ("error", {"willRetry": False, "error": "unexpected"}, "after_ack"),
        ("error", {"error": {}}, "after_ack"),
        ("error", {}, "after_ack"),
        ("error", None, "after_ack"),
        ("error", {"willRetry": "true"}, "after_ack"),
        ("turn/completed", {}, "after_ack"),
        ("turn/completed", None, "after_ack"),
        ("turn/completed", {"turn": "unexpected"}, "before_ack"),
    ],
    ids=[
        "error-empty",
        "error-null",
        "error-missing",
        "error-string",
        "retry-missing-empty-error",
        "retry-missing-missing-error",
        "retry-missing-null-params",
        "retry-string",
        "turn-missing",
        "params-null",
        "before-ack",
    ],
)
async def test_malformed_terminal_message_fails_before_timeout(method, params, timing):
    progress = {}
    message = {"method": method, "params": params}
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "terminal_message", json.dumps(message), timing))
    with pytest.raises(CodexTurnUncertain, match=f"outcome is unknown: malformed terminal {method}") as exc:
        await asyncio.wait_for(
            client.run(prompt="go", model=None, cwd=None, dynamic_tools=[], on_tool_call=_call_tool, progress=progress),
            timeout=_TIMEOUT,
        )

    assert exc.value.thread_id == "thread-1"
    assert exc.value.turn_id == ("turn-1" if timing == "after_ack" else None)
    assert progress["turn_sent"] is True
    assert not progress.get("rejected")


@pytest.mark.parametrize("message", [[], "unexpected", None], ids=["list", "string", "null"])
async def test_non_object_json_message_is_skipped(message):
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "extra_message", json.dumps(message)))
    result = await asyncio.wait_for(
        client.run(prompt="go", model=None, cwd=None, dynamic_tools=[], on_tool_call=_call_tool),
        timeout=_TIMEOUT,
    )
    assert result.text == "done"


@pytest.mark.parametrize("result", [["unexpected"], {"turn": "unexpected"}], ids=["result-list", "turn-string"])
async def test_turn_start_reply_tolerates_non_object_result_fields(result):
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "turn_result", json.dumps(result)))
    turn = await asyncio.wait_for(
        client.run(prompt="go", model=None, cwd=None, dynamic_tools=[], on_tool_call=_call_tool),
        timeout=_TIMEOUT,
    )
    assert turn.text == "done"


@pytest.mark.parametrize(
    "message",
    [
        {"method": "item/tool/call", "params": {"tool": "unexpected"}},
        {"id": [], "method": "item/tool/call", "params": {"tool": "unexpected"}},
        {"method": "item/fileChange/requestApproval"},
        {"id": {}, "method": "item/fileChange/requestApproval"},
    ],
    ids=["tool-missing", "tool-list", "approval-missing", "approval-object"],
)
async def test_message_without_a_valid_request_id_is_skipped(message):
    tools = []
    approvals = []

    async def on_tool_call(tool, arguments):
        tools.append(tool)
        return {"success": True}

    async def gate(request):
        approvals.append(request.reason)
        return ApprovalDecision.deny("Test gate")

    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "extra_message", json.dumps(message), "probe"))
    result = await asyncio.wait_for(
        client.run(prompt="go", model=None, cwd=None, dynamic_tools=[], on_tool_call=on_tool_call, approval_gate=gate),
        timeout=_TIMEOUT,
    )
    assert result.text == "done"
    assert tools == []
    assert approvals == ["probe"]


async def test_response_with_unhashable_id_is_skipped_before_ack():
    message = {"id": [], "result": {}}
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "extra_message", json.dumps(message), "before_ack"))
    result = await asyncio.wait_for(
        client.run(prompt="go", model=None, cwd=None, dynamic_tools=[], on_tool_call=_call_tool),
        timeout=_TIMEOUT,
    )
    assert result.text == "done"


@pytest.mark.parametrize("error", ["unexpected", {}], ids=["string", "empty"])
async def test_failed_turn_without_object_error_reports_its_status(error):
    message = {"method": "turn/completed", "params": {"turn": {"status": "failed", "error": error}}}
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "extra_message", json.dumps(message)))
    with pytest.raises(RuntimeError, match=r"^Codex turn failed$"):
        await asyncio.wait_for(
            client.run(prompt="go", model=None, cwd=None, dynamic_tools=[], on_tool_call=_call_tool),
            timeout=_TIMEOUT,
        )


def test_developer_instructions_are_sent_on_thread_start():
    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "developer_instructions"))
        return await client.run(
            prompt="just chat",
            model=None,
            cwd=None,
            dynamic_tools=[],
            on_tool_call=_call_tool,
            developer_instructions="Be concise.",
        )

    result = asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))

    assert result.text == "AMZN is 123.45"


def test_a_message_larger_than_the_stream_reader_default_is_read():
    """A single JSON-RPC line over ``StreamReader``'s 64 KiB default limit.

    Regression: the App Server puts whole file contents and command output
    (a real ``git diff``) in one notification, so this is routine traffic —
    without an explicit ``limit=`` on the subprocess, ``readline()`` raised
    ``ValueError: Separator is found, but chunk is longer than limit`` and the
    turn died with "Codex App Server reader failed" (hit live on the first
    diff-scoped code review).
    """
    chunks: list[str] = []

    async def on_text(chunk: str) -> None:
        chunks.append(chunk)

    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "huge_message"))
        return await client.run(
            prompt="read a big file",
            model=None,
            cwd=None,
            dynamic_tools=[],
            on_tool_call=_call_tool,
            on_text=on_text,
        )

    result = asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))

    assert result.text == "big"
    assert len(chunks) == 1 and len(chunks[0]) == 256 * 1024


class TestDurableThreads:
    """``thread/resume``: Codex keeps the transcript, the caller keeps an id.

    Verified live against codex-cli 0.148.0 before being fixtured here: a
    thread started with ``ephemeral=False`` resumes from a *different*
    subprocess and still knows what the first turn said, while an ephemeral
    one answers ``no rollout found for thread id``.
    """

    @staticmethod
    async def _run(scenario: str, **kwargs):
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, scenario))
        return await client.run(
            prompt="carry on",
            model=None,
            cwd="C:/work/project",
            dynamic_tools=[
                {"type": "function", "name": "get_quote", "description": "d", "inputSchema": _QuoteTool._Def.parameters}
            ],
            on_tool_call=_call_tool,
            **kwargs,
        )

    def test_resuming_returns_the_thread_answer_and_id(self):
        result = asyncio.run(asyncio.wait_for(self._run("resume", thread_id="thread-1"), timeout=_TIMEOUT))

        assert result.text == "resumed answer"
        assert result.thread_id == "thread-1"
        assert result.model == "gpt-resumed"

    def test_usage_is_this_turn_not_the_thread_total(self):
        # The fixture replays 100/20 already spent, then reports 155/27
        # cumulative — this turn cost 55/7, and reporting 155/27 would inflate
        # every turn by the whole history before it.
        result = asyncio.run(asyncio.wait_for(self._run("resume", thread_id="thread-1"), timeout=_TIMEOUT))

        assert (result.input_tokens, result.output_tokens) == (55, 7)

    def test_a_death_during_resume_before_the_turn_is_retried_once(self, tmp_path):
        # Live 09–10/10/2026: bridge jobs died with 0xC0000409 in phase
        # thread/resume, turn_sent=False. Resuming again is idempotent.
        marker = tmp_path / "spawned"
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "flaky_resume", str(marker)))

        result = asyncio.run(
            asyncio.wait_for(
                client.run(
                    prompt="carry on",
                    model=None,
                    cwd="C:/work/project",
                    dynamic_tools=[
                        {
                            "type": "function",
                            "name": "get_quote",
                            "description": "d",
                            "inputSchema": _QuoteTool._Def.parameters,
                        }
                    ],
                    on_tool_call=_call_tool,
                    thread_id="thread-1",
                ),
                timeout=_TIMEOUT,
            )
        )

        assert marker.exists()
        assert result.text == "resumed answer"
        assert result.thread_id == "thread-1"

    def test_a_completion_for_another_turn_is_ignored(self):
        result = asyncio.run(asyncio.wait_for(self._run("resume_stale_turn", thread_id="thread-1"), timeout=_TIMEOUT))

        assert result.text == "resumed answer"  # not "STALE"

    def test_a_turn_lost_after_acceptance_is_not_retryable(self):
        # turn/start was acknowledged, then the server died: the turn may
        # already be committed to the durable rollout, so replaying it would
        # duplicate it (and any tool side effect).
        with pytest.raises(CodexTurnUncertain) as excinfo:
            asyncio.run(asyncio.wait_for(self._run("resume_dies_mid_turn", thread_id="thread-1"), timeout=_TIMEOUT))

        assert excinfo.value.thread_id == "thread-1"
        assert excinfo.value.turn_id == "turn-2"
        assert not isinstance(excinfo.value, (ConnectionError, TimeoutError, OSError))

    def test_an_ephemeral_run_still_fails_loudly_mid_turn(self):
        # Same death, ephemeral thread: nothing survives the subprocess, so a
        # retry is a clean restart and the error must stay transient.
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "exit_mid_turn"))

        async def run():
            return await client.run(prompt="hi", model=None, cwd=None, dynamic_tools=[], on_tool_call=_call_tool)

        with pytest.raises(ConnectionError):
            asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))


def test_server_exit_before_initialize_fails_immediately():
    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "exit_immediately"))
        return await client.run(
            prompt="just chat",
            model=None,
            cwd=None,
            dynamic_tools=[],
            on_tool_call=_call_tool,
        )

    with pytest.raises(ConnectionError, match="exited before completing"):
        asyncio.run(asyncio.wait_for(run(), timeout=2.0))


def test_server_exit_mid_turn_fails_instead_of_hanging():
    """The turn waiter must be resolved too, not just in-flight requests.

    ``turn/start`` is acknowledged immediately, so by the time the App Server
    dies there is usually nothing left in ``pending`` — only the completion
    future. Leaving it unresolved is invisible under the default
    ``request_timeout`` (it just looks like a slow turn) and hangs forever
    with ``request_timeout=None`` or ``stream_idle_timeout=None``.
    """

    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "exit_mid_turn"))
        return await client.run(
            prompt="quote AMZN",
            model=None,
            cwd=None,
            dynamic_tools=[],
            on_tool_call=_call_tool,
        )

    with pytest.raises(ConnectionError, match="exited before completing"):
        asyncio.run(asyncio.wait_for(run(), timeout=5.0))


def test_native_command_approval_is_forwarded_to_the_shared_gate():
    seen = []

    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "command_approval"))

        async def gate(request):
            seen.append(request)
            return ApprovalDecision.allow_for_session()

        return await client.run(
            prompt="inspect",
            model=None,
            cwd="C:/work/project",
            dynamic_tools=[],
            on_tool_call=_call_tool,
            sandbox="workspace-write",
            approval_policy="on-request",
            approval_gate=gate,
        )

    result = asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))

    assert result.text == "approved"
    assert seen[0].kind == "command"
    assert seen[0].name == "codex-shell"
    assert seen[0].raw["command"] == "C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"


@pytest.mark.parametrize("protocol", ["legacy", "v2"])
def test_native_approvals_display_announced_item_context_for_the_current_turn(protocol):
    seen = []
    prompts = []

    class Channel:
        async def ask(self, prompt):
            prompts.append(prompt)
            return True

    # Announced display text must not make a request match an automatic allow rule.
    tiered_gate = TieredGate(channel=Channel(), rules=(Rule("allow", "powershell.exe*"), Rule("ask", "*")))

    async def gate(request):
        seen.append(request)
        return await tiered_gate(request)

    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "approval_item_context", protocol))
        params = dict(
            prompt="inspect",
            model=None,
            cwd="D:/job",
            dynamic_tools=[],
            on_tool_call=_call_tool,
            sandbox="workspace-write",
            approval_policy="on-request",
            approval_gate=gate,
        )
        first = await client.run(**params)
        await client.run(**params, thread_id=first.thread_id)

    asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))

    command, patch, unknown, next_turn = seen
    assert (
        command.raw
        == command.arguments
        == {
            "threadId": "thread-1",
            "turnId": "turn-1",
            "itemId": "exec-command",
            "startedAtMs": 123,
            "reason": "Needs approval",
        }
    )
    quote = "'" if protocol == "legacy" and sys.platform != "win32" else '"'
    command_text = f"powershell.exe -Command {quote}git add tests/x.py{quote}"
    assert command.display_arguments == {"command": command_text, "cwd": "file:///D:/work/repo"}
    change = {
        "path": r"D:\work\repo\tests\x.py",
        "type": "add",
        "sha256": hashlib.sha256(b"patch body\n").hexdigest(),
    }
    if protocol == "v2":
        change.update(type="update", move_path=r"D:\work\repo\tests\moved.py")
    assert patch.display_arguments == {"changes": [change]}
    assert unknown.display_arguments == {"item": "item not announced"}
    assert next_turn.raw["itemId"] == command.raw["itemId"]
    assert next_turn.display_arguments == unknown.display_arguments

    assert len(prompts) == 4
    assert ticket_gist(prompts[0]) == command_text
    assert prompts[0].splitlines()[-1].strip() == "cwd: D:/job"
    command_arguments = json.loads(prompts[0].splitlines()[1].split("arguments:", 1)[1])
    assert command_arguments["item_cwd"] == "file:///D:/work/repo"
    patch_arguments = json.loads(prompts[1].splitlines()[1].split("arguments:", 1)[1])
    assert patch_arguments["changes"] == patch.display_arguments["changes"]
    assert "patch body" not in prompts[1]
    assert "item not announced" in ticket_gist(prompts[2])


@pytest.mark.parametrize(
    "item",
    [
        {"type": "fileChange", "changes": [{"path": "x.py", "kind": "add", "diff": "patch"}]},
        {"type": "fileChange", "changes": [{"path": "x.py", "kind": {"type": "add"}}]},
        {"type": "fileChange", "changes": [{"path": "x.py", "kind": {"type": "add"}, "diff": 42}]},
        {"type": "CommandExecution", "cwd": "D:/job", "command": ["tool", 42]},
        {"type": "unrecognisedItem", "command": "tool"},
    ],
    ids=["string-kind", "missing-diff", "non-string-patch", "non-string-argv", "unknown-item-type"],
)
def test_native_approvals_fall_back_for_unrecognised_item_shapes(item):
    seen = []

    async def gate(request):
        seen.append(request)
        return ApprovalDecision.allow()

    async def run():
        client = CodexAppServerClient(
            command=(sys.executable, FIXTURE, "approval_item_context", "malformed", json.dumps(item))
        )
        return await client.run(
            prompt="inspect",
            model=None,
            cwd="D:/job",
            dynamic_tools=[],
            on_tool_call=_call_tool,
            sandbox="workspace-write",
            approval_policy="on-request",
            approval_gate=gate,
        )

    result = asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))

    assert result.text == "done"
    (request,) = seen
    assert request.display_arguments == {"item": "item shape not recognised"}


def test_session_approval_prompt_shows_the_grant_cwd():
    prompts = []

    class Channel:
        async def ask(self, prompt):
            prompts.append(prompt)
            return True

    grant_cwd = "D:/job"
    item_cwd = "D:/different"
    gate = TieredGate(channel=Channel(), rules=(Rule("session", "*"),))
    request = ApprovalRequest(
        provider="codex",
        kind="command",
        name="codex-shell",
        cwd=grant_cwd,
        display_arguments={"command": "git status", "cwd": item_cwd},
    )

    assert asyncio.run(gate(request)).action == "allow_session"
    (prompt,) = prompts
    assert prompt.splitlines()[-1].strip() == f"cwd: {grant_cwd}"
    arguments = json.loads(prompt.splitlines()[1].split("arguments:", 1)[1])
    assert arguments["item_cwd"] == item_cwd
    assert "cwd" not in arguments


def test_writable_roots_sent_as_sandbox_workspace_write_config_override():
    """No dedicated ``ThreadStartParams`` field exists for this (verified
    against the App Server's generated JSON Schema — see ``app_server.py``);
    it has to go through the free-form ``config`` override using the
    ``config.toml`` field name, snake_case, unlike the rest of this params
    dict."""

    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "writable_roots"))
        return await client.run(
            prompt="commit",
            model=None,
            cwd="C:/repo-worktree",
            dynamic_tools=[],
            on_tool_call=_call_tool,
            sandbox="workspace-write",
            writable_roots=["C:/repo/.git/worktrees/feature"],
        )

    result = asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))
    assert result.text


class TestNativeReview:
    """``review/start``: Codex' own review harness, driven by a typed target.

    Measured live against codex-cli 0.148.0 on a repo with one planted defect:
    all three targets work inline and produce severity-tagged findings with
    file:line; `detached` completes on a different thread and raises an
    approval request the parent never sees, so only inline is wired.
    """

    def test_a_review_target_replaces_the_prompted_turn(self):
        async def run():
            client = CodexAppServerClient(command=(sys.executable, FIXTURE, "native_review"))
            return await client.run(
                prompt="THIS PROMPT IS NOT SENT",
                model=None,
                cwd="C:/work/project",
                dynamic_tools=[],
                on_tool_call=_call_tool,
                review_target={"type": "baseBranch", "branch": "main"},
            )

        result = asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))

        # The fixture asserts the request shape (review/start, inline, target);
        # here we assert the caller gets the findings back like any other turn.
        assert "[P1]" in result.text
        assert (result.input_tokens, result.output_tokens) == (70, 9)


class TestTurnAttributionRaces:
    """The windows around ``turn/start``'s acknowledgement.

    Every one of these was found by Codex reviewing this engine's own diff:
    the turn id arrives in a response, but notifications about that turn — and
    replays of older ones — do not wait for it.
    """

    @staticmethod
    async def _run(scenario: str):
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, scenario))
        return await client.run(
            prompt="carry on",
            model=None,
            cwd="C:/work/project",
            dynamic_tools=[
                {"type": "function", "name": "get_quote", "description": "d", "inputSchema": _QuoteTool._Def.parameters}
            ],
            on_tool_call=_call_tool,
            thread_id="thread-1",
        )

    def test_a_replay_arriving_before_the_ack_is_not_the_answer(self):
        # Accepting it would return the previous turn's text as this call's
        # result — silently, with no error anywhere.
        result = asyncio.run(asyncio.wait_for(self._run("resume_replay_before_ack"), timeout=_TIMEOUT))

        assert result.text == "resumed answer"

    def test_our_own_usage_arriving_before_the_ack_still_counts(self):
        # 100/20 is history; 140/24 and 155/27 are this turn, the first of
        # them reported before we knew our turn id.
        result = asyncio.run(asyncio.wait_for(self._run("resume_usage_before_ack"), timeout=_TIMEOUT))

        assert (result.input_tokens, result.output_tokens) == (55, 7)

    def test_dying_before_the_ack_is_uncertain_not_retryable(self):
        # The server may have accepted the turn already; replaying it could
        # duplicate a committed turn and its tool side effects.
        with pytest.raises(CodexTurnUncertain) as excinfo:
            asyncio.run(asyncio.wait_for(self._run("resume_dies_before_ack"), timeout=_TIMEOUT))

        assert not isinstance(excinfo.value, (ConnectionError, TimeoutError, OSError))
        assert excinfo.value.thread_id == "thread-1"


class TestPreAckCompletion:
    """A completion can outrun its own acknowledgement."""

    def test_our_completion_arriving_before_the_ack_is_still_the_answer(self):
        # Held, not dropped: only the turn id can say whether an early
        # completion is ours or a replay, so it waits for the id instead of
        # being discarded (which hung the call until timeout).
        async def run():
            client = CodexAppServerClient(command=(sys.executable, FIXTURE, "resume_completed_before_ack"))
            return await client.run(
                prompt="carry on",
                model=None,
                cwd="C:/work/project",
                dynamic_tools=[
                    {
                        "type": "function",
                        "name": "get_quote",
                        "description": "d",
                        "inputSchema": _QuoteTool._Def.parameters,
                    }
                ],
                on_tool_call=_call_tool,
                thread_id="thread-1",
            )

        result = asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))

        assert result.text == "resumed answer"
        assert (result.input_tokens, result.output_tokens) == (55, 7)


def test_a_server_rejection_is_an_error_not_an_uncertain_turn():
    """A JSON-RPC error answer is definitive: nothing was accepted.

    Dressing it as ``CodexTurnUncertain`` would hide the server's actual
    message (invalid review target, unknown thread) behind "resume and
    inspect", and mark a turn that never started as unretryable.
    """

    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "rejects_the_turn"))
        return await client.run(
            prompt="carry on",
            model=None,
            cwd="C:/work/project",
            dynamic_tools=[
                {"type": "function", "name": "get_quote", "description": "d", "inputSchema": _QuoteTool._Def.parameters}
            ],
            on_tool_call=_call_tool,
            thread_id="thread-1",
        )

    with pytest.raises(CodexRequestRejected, match="invalid review target"):
        asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))


def test_a_rejected_turn_is_recorded_as_not_having_run():
    """``sent`` and ``ran`` are different facts, and the difference is recorded
    where a cancellation cannot lose it — in the reader, as the rejection is
    read, rather than where it is caught."""
    progress: dict = {}

    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "rejects_the_turn"))
        return await client.run(
            prompt="carry on",
            model=None,
            cwd="C:/work/project",
            dynamic_tools=[
                {"type": "function", "name": "get_quote", "description": "d", "inputSchema": _QuoteTool._Def.parameters}
            ],
            on_tool_call=_call_tool,
            thread_id="thread-1",
            progress=progress,
        )

    with pytest.raises(CodexRequestRejected):
        asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))

    assert progress["thread_id"] == "thread-1"
    assert progress["turn_sent"] is True
    assert progress["rejected"] is True


@pytest.mark.parametrize("error", ["unexpected", {}], ids=["string", "empty"])
async def test_turn_start_response_without_object_error_leaves_outcome_unknown(error):
    progress = {}
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "malformed_error_response", json.dumps(error)))
    with pytest.raises(CodexTurnUncertain, match="outcome is unknown: Codex App Server error"):
        await asyncio.wait_for(
            client.run(
                prompt="carry on",
                model=None,
                cwd="C:/work/project",
                dynamic_tools=[
                    {
                        "type": "function",
                        "name": "get_quote",
                        "description": "d",
                        "inputSchema": _QuoteTool._Def.parameters,
                    }
                ],
                on_tool_call=_call_tool,
                thread_id="thread-1",
                progress=progress,
            ),
            timeout=_TIMEOUT,
        )

    assert progress["turn_sent"] is True
    assert not progress.get("rejected")


# --------------------------------------------------------------------------- #
# Per-agent configuration overrides
# --------------------------------------------------------------------------- #
def test_a_policy_override_reaches_this_subprocess_and_no_config_file():
    """`-c key=value` is how a setting stays scoped to one agent.

    The alternative is `~/.codex/config.toml`, which every Codex on the
    machine reads — so an agent that needed to compact earlier would change
    the behaviour of every other one too.
    """
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "happy"))
    argv = client._spawn_command(("model_auto_compact_token_limit=140000",))
    assert argv[-2:] == ("-c", "model_auto_compact_token_limit=140000")
    assert argv[:-2] == (sys.executable, FIXTURE, "happy", "--strict-config")


def test_overrides_are_not_dropped_when_the_command_is_supplied():
    """Losing them here would lose exactly what the caller asked for."""
    client = CodexAppServerClient(command=("codex", "app-server"))
    argv = client._spawn_command(("a=1", "b=2"))
    assert argv == ("codex", "app-server", "--strict-config", "-c", "a=1", "-c", "b=2")


def test_no_override_leaves_the_command_untouched():
    """No override, no `--strict-config` either.

    The flag validates the entire resolved configuration, file included, not
    just this call's own `-c` values — an agent that never sets a per-agent
    override must see zero change in whether its existing config.toml is
    accepted.
    """
    client = CodexAppServerClient(command=("codex", "app-server"))
    assert client._spawn_command() == ("codex", "app-server")


def test_an_override_always_travels_with_strict_config():
    """Verified live against the real `codex` CLI (not exercised here, no
    network): without `--strict-config`, `-c` with an invented key exits 0
    and stderr is discarded, so an override a running Codex build does not
    recognise is a silent no-op. This is the one guard against that: an
    override can never be spawned without the flag that would surface it."""
    client = CodexAppServerClient(command=("codex", "app-server"))
    for overrides in (("a=1",), ("a=1", "b=2"), ("model_auto_compact_token_limit=1",)):
        assert "--strict-config" in client._spawn_command(overrides)


def test_a_turn_still_completes_with_overrides_on_the_command_line():
    """The extra argv must not disturb the protocol itself."""

    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "happy"))
        return await client.run(
            prompt="quote AMZN",
            model="gpt-5-codex",
            cwd=".",
            dynamic_tools=[],
            on_tool_call=_call_tool,
            config_overrides=("model_auto_compact_token_limit=140000",),
        )

    result = asyncio.run(asyncio.wait_for(run(), _TIMEOUT))
    assert result.text


# --------------------------------------------------------------------------- #
# Transport failures: diagnostics, the single startup retry, bounded cleanup
# --------------------------------------------------------------------------- #
async def _run_scenario(*argv: str):
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, *argv))
    return await client.run(prompt="hi", model=None, cwd=None, dynamic_tools=[], on_tool_call=_call_tool)


def _lines(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.exists() else []


class TestTransportFailures:
    def test_windows_fast_fail_diagnostic_is_human_readable(self):
        rendered = app_server._returncode_diagnostic(3221226505)
        assert rendered == "3221226505 (0xC0000409) fast-fail/abort"

    def test_a_startup_failure_is_retried_once_and_the_retry_can_succeed(self, tmp_path):
        marker = tmp_path / "spawned"

        result = asyncio.run(asyncio.wait_for(_run_scenario("flaky_startup", str(marker)), timeout=_TIMEOUT))

        assert result.text == "AMZN is 123.45"
        assert marker.exists()

    def test_a_startup_failure_twice_surfaces_diagnostics_after_exactly_two_spawns(self, tmp_path):
        spawns = tmp_path / "spawns"

        with pytest.raises(CodexTransportError) as excinfo:
            asyncio.run(asyncio.wait_for(_run_scenario("always_fail_startup", str(spawns)), timeout=_TIMEOUT))

        exc = excinfo.value
        assert _lines(spawns) == ["spawn", "spawn"]
        assert isinstance(exc, ConnectionError)
        assert exc.returncode == 7
        assert isinstance(exc.pid, int)
        assert exc.phase == "initialize"
        assert exc.turn_sent is False
        assert "startup-boom" in exc.stderr_tail
        for fragment in (f"pid={exc.pid}", "returncode=7", "phase=initialize", "startup-boom"):
            assert fragment in str(exc)

    def test_a_failure_after_the_turn_was_written_is_never_retried(self, tmp_path):
        side_effects = tmp_path / "side_effects"

        with pytest.raises(CodexTransportError) as excinfo:
            asyncio.run(asyncio.wait_for(_run_scenario("die_after_turn", str(side_effects)), timeout=_TIMEOUT))

        exc = excinfo.value
        # A replay would have repeated the side effect.
        assert _lines(side_effects) == ["side-effect"]
        assert exc.turn_sent is True
        assert exc.returncode == 9
        assert exc.phase == "turn/start"
        assert "post-submit-boom" in exc.stderr_tail
        for fragment in (f"pid={exc.pid}", "returncode=9", "phase=turn/start", "post-submit-boom"):
            assert fragment in str(exc)
        # The engine's own retry loop must not replay it either.
        assert _is_transient(exc) is False

    def test_a_startup_transport_error_stays_transient_for_the_engine(self):
        assert _is_transient(CodexTransportError("x", phase="initialize", turn_sent=False)) is True

    def test_a_post_thread_start_transport_error_is_not_transient_for_the_engine(self):
        assert _is_transient(CodexTransportError("x", phase="thread/start", turn_sent=False)) is False

    def test_only_the_stderr_tail_is_kept_when_the_child_floods_it(self):
        with pytest.raises(CodexTransportError) as excinfo:
            asyncio.run(asyncio.wait_for(_run_scenario("stderr_flood_die"), timeout=_TIMEOUT))

        exc = excinfo.value
        assert len(exc.stderr_tail.encode()) <= app_server._STDERR_TAIL_BYTES
        assert exc.stderr_tail.endswith("TAIL-MARK")
        assert "HEAD-MARK" not in exc.stderr_tail
        assert len(str(exc)) < app_server._STDERR_MESSAGE_CHARS + 500

    def test_a_chatty_child_does_not_deadlock_a_healthy_run(self):
        result = asyncio.run(asyncio.wait_for(_run_scenario("stderr_flood_ok"), timeout=_TIMEOUT))

        assert result.text == "AMZN is 123.45"


class _FakeStdin:
    def __init__(self) -> None:
        self.closed = False
        self.blocked = asyncio.Event()

    def write(self, data: bytes) -> None:
        pass

    async def drain(self) -> None:
        self.blocked.set()
        await asyncio.Event().wait()  # a full pipe: never completes

    def close(self) -> None:
        self.closed = True


class _FakeProcess:
    pid = 4242

    def __init__(self, *, honors_terminate: bool) -> None:
        self.stdin = _FakeStdin()
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self.returncode: int | None = None
        self.calls: list[str] = []
        self._honors_terminate = honors_terminate
        self._exited = asyncio.Event()

    def _exit(self, code: int) -> None:
        self.returncode = code
        self._exited.set()

    def terminate(self) -> None:
        self.calls.append("terminate")
        if self._honors_terminate:
            self._exit(-15)

    def kill(self) -> None:
        self.calls.append("kill")
        self._exit(-9)

    async def wait(self) -> int | None:
        await self._exited.wait()
        return self.returncode


class TestBoundedCleanup:
    @staticmethod
    async def _cancel_during_drain(monkeypatch, *, honors_terminate: bool):
        before = asyncio.all_tasks()
        monkeypatch.setattr(app_server, "_EXIT_GRACE", 0.05)
        process = _FakeProcess(honors_terminate=honors_terminate)
        spawns: list[tuple] = []

        async def fake_spawn(*argv, **kwargs):
            spawns.append(argv)
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
        client = CodexAppServerClient(command=("codex", "app-server"))
        task = asyncio.create_task(
            client.run(prompt="hi", model=None, cwd=None, dynamic_tools=[], on_tool_call=_call_tool)
        )
        await process.stdin.blocked.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        leftovers = [t for t in asyncio.all_tasks() if t not in before and not t.done()]
        return process, spawns, leftovers

    def test_cancelling_a_blocked_write_propagates_cleans_up_and_never_retries(self, monkeypatch):
        process, spawns, leftovers = asyncio.run(
            asyncio.wait_for(self._cancel_during_drain(monkeypatch, honors_terminate=True), timeout=_TIMEOUT)
        )

        assert len(spawns) == 1
        assert process.stdin.closed
        assert process.calls == ["terminate"]
        assert process.returncode is not None
        assert leftovers == []  # the stderr drain was cancelled and collected too

    def test_a_child_that_ignores_terminate_is_killed_and_reaped(self, monkeypatch):
        process, spawns, leftovers = asyncio.run(
            asyncio.wait_for(self._cancel_during_drain(monkeypatch, honors_terminate=False), timeout=_TIMEOUT)
        )

        assert len(spawns) == 1
        assert process.calls == ["terminate", "kill"]
        assert process.returncode == -9
        assert leftovers == []

    def test_a_second_cancellation_during_teardown_does_not_skip_the_kill(self, monkeypatch):
        async def scenario():
            monkeypatch.setattr(app_server, "_EXIT_GRACE", 0.05)
            monkeypatch.setattr(app_server, "_STDIN_EOF_GRACE", 0.05)
            process = _FakeProcess(honors_terminate=False)

            async def fake_spawn(*argv, **kwargs):
                return process

            monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
            client = CodexAppServerClient(command=("codex", "app-server"))
            task = asyncio.create_task(
                client.run(prompt="hi", model=None, cwd=None, dynamic_tools=[], on_tool_call=_call_tool)
            )
            await process.stdin.blocked.wait()
            task.cancel()
            while not process.stdin.closed:  # teardown has started
                await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return process

        process = asyncio.run(asyncio.wait_for(scenario(), timeout=_TIMEOUT))

        assert process.calls == ["terminate", "kill"]
        assert process.returncode == -9

    def test_a_child_that_survives_kill_does_not_hang_teardown(self, monkeypatch):
        monkeypatch.setattr(app_server, "_EXIT_GRACE", 0.05)
        monkeypatch.setattr(app_server, "_STDIN_EOF_GRACE", 0.05)

        class Wedged(_FakeProcess):
            def kill(self) -> None:
                self.calls.append("kill")  # never exits

        async def scenario():
            process = Wedged(honors_terminate=False)
            await app_server._reap(process)
            return process

        process = asyncio.run(asyncio.wait_for(scenario(), timeout=_TIMEOUT))

        assert process.calls == ["terminate", "kill"]
        assert process.returncode is None

    def test_a_death_after_thread_start_but_before_the_turn_is_retried_once(self, tmp_path):
        # Live 10/10/2026: the weekly died with 0xC0000409 in phase thread/start,
        # turn_sent=False. No turn ran and the thread id never reached us, so a
        # fresh process is a clean restart; it is still bounded to one retry.
        spawns = tmp_path / "spawns"

        with pytest.raises(CodexTransportError) as excinfo:
            asyncio.run(asyncio.wait_for(_run_scenario("die_after_thread_start", str(spawns)), timeout=_TIMEOUT))

        assert _lines(spawns) == ["spawn", "spawn"]
        assert excinfo.value.phase == "thread/start"
        assert excinfo.value.turn_sent is False

    def test_a_flaky_thread_start_is_retried_and_the_retry_can_succeed(self, tmp_path):
        marker = tmp_path / "spawned"

        result = asyncio.run(asyncio.wait_for(_run_scenario("flaky_thread_start", str(marker)), timeout=_TIMEOUT))

        assert result.text == "AMZN is 123.45"
        assert marker.exists()


class TestSpawnFailures:
    @staticmethod
    def _spawn_raising(monkeypatch, exc: BaseException) -> list[tuple]:
        spawns: list[tuple] = []

        async def fake_spawn(*argv, **kwargs):
            spawns.append(argv)
            raise exc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
        return spawns

    def test_a_transient_spawn_error_is_retried_once_then_reported_with_its_phase(self, monkeypatch):
        spawns = self._spawn_raising(monkeypatch, OSError("resource temporarily unavailable"))

        with pytest.raises(CodexTransportError, match="failed to spawn") as excinfo:
            asyncio.run(asyncio.wait_for(_run_scenario("happy"), timeout=_TIMEOUT))

        assert len(spawns) == 2
        assert excinfo.value.phase == "spawn"
        assert excinfo.value.turn_sent is False

    def test_a_missing_executable_is_a_configuration_error_and_is_not_retried(self, monkeypatch):
        spawns = self._spawn_raising(monkeypatch, FileNotFoundError("no codex"))

        with pytest.raises(FileNotFoundError):
            asyncio.run(asyncio.wait_for(_run_scenario("happy"), timeout=_TIMEOUT))

        assert len(spawns) == 1


def test_idle_clock_paused_during_client_wait():
    # A tool call or approval gate slower than stream_idle_timeout must not
    # cancel the turn: the server is waiting on us, not stalled.
    engine = CodexEngine(
        client=CodexAppServerClient(command=(sys.executable, FIXTURE, "happy")),
        stream_idle_timeout=0.1,
        request_timeout=5,
    )
    progress: dict = {}

    async def call():
        progress["on_activity"]()  # turn sent
        with app_server._client_wait(progress):
            await asyncio.sleep(0.4)
        return "ok"

    assert asyncio.run(engine._run_with_idle_timeout(call, progress)) == "ok"
    assert progress.get("client_waits") == 0


def test_idle_clock_still_trips_after_client_wait():
    engine = CodexEngine(
        client=CodexAppServerClient(command=(sys.executable, FIXTURE, "happy")),
        stream_idle_timeout=0.1,
        request_timeout=5,
    )
    progress: dict = {}

    async def call():
        progress["on_activity"]()
        with app_server._client_wait(progress):
            await asyncio.sleep(0.2)
        await asyncio.sleep(5)

    with pytest.raises(TimeoutError, match="went idle"):
        asyncio.run(engine._run_with_idle_timeout(call, progress))


def test_slow_teardown_after_turn_completed_is_not_an_idle_timeout(monkeypatch):
    # Reaping the server after turn/completed can outlast stream_idle_timeout;
    # the known successful result must win over a spurious idle timeout.
    reap = app_server._reap

    async def slow_reap(process):
        await asyncio.sleep(0.4)
        await reap(process)

    monkeypatch.setattr(app_server, "_reap", slow_reap)
    client = CodexAppServerClient(command=(sys.executable, FIXTURE, "happy"))
    result = Agent(CodexEngine(client=client, stream_idle_timeout=0.1, request_timeout=10))("go")
    assert result.ok, result.error


# --- tool calls are served off the reader --------------------------------

_TOOL_DEF = [{"type": "function", "name": "get_quote", "description": "d", "inputSchema": _QuoteTool._Def.parameters}]


def _run_tool_scenario(scenario, on_tool_call, **kwargs):
    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, scenario))
        return await client.run(
            prompt="quote AMZN", model=None, cwd=None, dynamic_tools=_TOOL_DEF, on_tool_call=on_tool_call, **kwargs
        )

    return asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))


def _run_tool_scenario_args(scenario, extra, on_tool_call):
    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, scenario, extra))
        return await client.run(
            prompt="quote AMZN", model=None, cwd=None, dynamic_tools=_TOOL_DEF, on_tool_call=on_tool_call
        )

    return asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))


def test_notifications_are_drained_while_a_slow_tool_runs():
    """The reader keeps consuming stdout during a tool call (no inline await)."""
    state = {"tool_running": False, "during": 0, "total": 0}

    async def slow(tool, arguments):
        state["tool_running"] = True
        try:
            await asyncio.sleep(1.0)
            return await _call_tool(tool, arguments)
        finally:
            state["tool_running"] = False

    async def on_text(chunk):
        state["total"] += 1
        state["during"] += state["tool_running"]

    result = _run_tool_scenario("tool_with_chatter", slow, on_text=on_text)

    assert result.text == "done"
    assert state["total"] == 4000
    assert state["during"] > 0  # chunks were consumed while the tool was still running


def test_turn_completed_while_a_tool_is_still_running_ends_the_turn_and_cancels_the_tool():
    seen = {"cancelled": False}

    async def never_finishes(tool, arguments):
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            seen["cancelled"] = True
            raise

    result = _run_tool_scenario("tool_then_complete", never_finishes)

    assert result.text == "done"
    assert seen["cancelled"]


def test_child_exit_during_a_tool_call_fails_promptly_with_transport_error():
    seen = {"cancelled": False}

    async def never_finishes(tool, arguments):
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            seen["cancelled"] = True
            raise

    start = time.monotonic()
    with pytest.raises(CodexTransportError) as caught:
        _run_tool_scenario("tool_then_exit", never_finishes, ephemeral=True)

    assert time.monotonic() - start < 10
    assert caught.value.returncode == 7
    assert "child-died-mid-tool" in str(caught.value)
    assert seen["cancelled"]


def test_fast_tool_round_trip_is_unchanged():
    result = _run_tool_scenario("happy", _call_tool)
    assert result.text == "AMZN is 123.45"


def test_overlapping_approvals_are_decided_one_at_a_time_with_their_own_answers():
    active = {"now": 0, "max": 0}

    async def gate(request):
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        try:
            await asyncio.sleep(0.2)
            # Answer by *this* request's reason: crossed answers would show.
            return ApprovalDecision.allow() if request.reason == "first" else ApprovalDecision.deny()
        finally:
            active["now"] -= 1

    async def run():
        client = CodexAppServerClient(command=(sys.executable, FIXTURE, "two_approvals"))
        return await client.run(
            prompt="x",
            model=None,
            cwd=None,
            dynamic_tools=[],
            on_tool_call=_call_tool,
            sandbox="workspace-write",
            approval_policy="on-request",
            approval_gate=gate,
        )

    result = asyncio.run(asyncio.wait_for(run(), timeout=_TIMEOUT))

    assert result.text == "ok"
    assert active["max"] == 1


def test_a_tool_that_ignores_cancellation_cannot_hang_a_completed_turn(monkeypatch, caplog):
    monkeypatch.setattr(app_server, "_CLIENT_TASK_TEARDOWN_GRACE", 0.3)

    async def stubborn(tool, arguments):
        while True:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                await asyncio.sleep(5)  # swallows cancellation and keeps going

    start = time.monotonic()
    with caplog.at_level("WARNING", logger=app_server.__name__):
        result = _run_tool_scenario("tool_then_complete", stubborn)

    assert result.text == "done"
    assert time.monotonic() - start < 8
    assert any("abandoning" in r.getMessage() for r in caplog.records)


def test_no_response_is_written_after_the_turn_ended(tmp_path):
    late = tmp_path / "late.txt"

    async def swallows_cancel(tool, arguments):
        # Swallows the cancellation and answers anyway: the client must not send it.
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(60)
        return {"success": True, "contentItems": [{"type": "inputText", "text": "late"}]}

    result = _run_tool_scenario_args("tool_late_response", str(late), swallows_cancel)

    assert result.text == "done"
    assert not late.exists() or late.read_text() == ""


def test_a_gated_tool_approval_and_a_server_approval_share_one_serialised_gate():
    """Tool approvals (engine gate) and server approvals must not overlap."""
    from lazybridge.engines.codex.engine import CodexEngine as Engine
    from lazybridge.engines.coding import ApprovalRequest, CodexPolicy, CodingAgentConfig

    from .test_engine import FakeAppServer, get_quote

    active = {"now": 0, "max": 0}
    answers: dict[str, str] = {}

    async def gate(request):
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        try:
            await asyncio.sleep(0.2)
            answers[request.kind] = request.name
            return ApprovalDecision.allow()
        finally:
            active["now"] -= 1

    class Overlapping(FakeAppServer):
        async def run(self, *, approval_gate=None, on_tool_call=None, dynamic_tools=(), **kwargs):
            server_request = ApprovalRequest(provider="codex", kind="command", name="codex-shell", arguments={})
            tool_call = on_tool_call(dynamic_tools[0]["name"], {"symbol": "AMZN"})
            server_side = approval_gate(server_request)
            await asyncio.gather(tool_call, server_side)
            return self.result

    agent = Agent(
        name="gated",
        engine=Engine(
            client=Overlapping(),
            config=CodingAgentConfig(codex=CodexPolicy(preapprove_dynamic_tools=False), approval_gate=gate),
        ),
        tools=[get_quote],
    )
    assert asyncio.run(agent.run("go")).ok
    assert active["max"] == 1
    assert answers == {"command": "codex-shell", "tool": "get_quote"}


def test_sync_agent_call_returns_when_a_tool_ignores_cancellation(monkeypatch):
    """Abandoned callbacks are registered with the sync bridge, not awaited at loop exit."""
    monkeypatch.setattr(app_server, "_CLIENT_TASK_TEARDOWN_GRACE", 0.3)

    async def get_quote(symbol: str) -> str:
        """Quote."""
        while True:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                pass  # swallows every cancellation, forever

    engine = CodexEngine(client=CodexAppServerClient(command=(sys.executable, FIXTURE, "tool_then_complete")))
    agent = Agent(name="stubborn", engine=engine, tools=[get_quote])

    start = time.monotonic()
    result = agent("quote AMZN")  # synchronous: runs on its own loop

    assert result.ok, result.error
    assert time.monotonic() - start < 12
