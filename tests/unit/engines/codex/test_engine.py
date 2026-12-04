from __future__ import annotations

import asyncio
from typing import Any

import pytest
from pydantic import BaseModel

from lazybridge import Agent, Memory, Session, Tool
from lazybridge.core.types import AudioContent, ImageContent
from lazybridge.engines.codex.app_server import (
    CodexRunResult,
    CodexTransportError,
    _is_agent_output,
    is_crash_returncode,
)
from lazybridge.engines.codex.engine import CodexEngine
from lazybridge.engines.coding import ApprovalDecision, CodexPolicy, CodingAgentConfig
from lazybridge.session import EventType


class FakeAppServer:
    """Stand-in for ``CodexAppServerClient`` — same shape, no subprocess."""

    def __init__(self, result: CodexRunResult | None = None, fail_times: int = 0, exc_factory=None):
        self.calls = 0
        self.prompts: list[str] = []
        self.dynamic_tools_seen: list[list[dict]] = []
        self.attachments_seen: list[list[dict]] = []
        self.effort_seen: list[str | None] = []
        self.output_schemas_seen: list[dict | None] = []
        self.developer_instructions_seen: list[str | None] = []
        self.thread_ids_seen: list[str | None] = []
        self.ephemeral_seen: list[bool] = []
        self.review_targets_seen: list[dict | None] = []
        self.thread_sources_seen: list[str | None] = []
        self.config_overrides_seen: list[tuple[str, ...]] = []
        self.writable_roots_seen: list[list[str] | None] = []
        self.approvals_reviewers_seen: list[str] = []
        self.result = result or CodexRunResult(
            text="AMZN is available", input_tokens=11, output_tokens=7, cost_usd=0.002
        )
        self.fail_times = fail_times
        self.exc_factory = exc_factory or (lambda: ConnectionError("reset"))
        self.tool_results: list[dict] = []

    async def run(
        self,
        *,
        prompt,
        model,
        cwd,
        dynamic_tools,
        on_tool_call,
        developer_instructions=None,
        on_text=None,
        attachments=None,
        effort=None,
        output_schema=None,
        sandbox="read-only",
        writable_roots=None,
        approval_policy="never",
        approvals_reviewer="user",
        approval_gate=None,
        thread_id=None,
        ephemeral=True,
        review_target=None,
        progress=None,
        thread_source=None,
        config_overrides=(),
    ):
        if progress is not None:
            # What the real client publishes as it goes, so the engine can
            # tell "nothing sent yet" from "turn accepted, fate unknown".
            progress["thread_id"] = self.result.thread_id or "thread-live"
            progress["turn_sent"] = True
        self.calls += 1
        self.review_targets_seen.append(review_target)
        self.thread_sources_seen.append(thread_source)
        self.config_overrides_seen.append(tuple(config_overrides))
        self.writable_roots_seen.append(writable_roots)
        self.approvals_reviewers_seen.append(approvals_reviewer)
        self.prompts.append(prompt)
        self.thread_ids_seen.append(thread_id)
        self.ephemeral_seen.append(ephemeral)
        self.dynamic_tools_seen.append(dynamic_tools)
        self.attachments_seen.append(attachments or [])
        self.effort_seen.append(effort)
        self.output_schemas_seen.append(output_schema)
        self.developer_instructions_seen.append(developer_instructions)
        if self.calls <= self.fail_times:
            raise self.exc_factory()
        if dynamic_tools:
            # Recorded, not asserted: a gated run legitimately gets a
            # success=False payload back instead of a tool result.
            self.tool_results.append(await on_tool_call(dynamic_tools[0]["name"], {"symbol": "AMZN"}))
        if on_text:
            for chunk in ("streamed ", "answer"):
                await on_text(chunk)
        return self.result


def get_quote(symbol: str) -> dict[str, str]:
    """Return a deterministic quote lookup."""
    return {"symbol": symbol}


class CrashingTurnClient:
    def __init__(self, *, observed: str | None = None) -> None:
        self.calls = 0
        self.observed = observed

    async def run(self, *, progress, **kwargs):
        self.calls += 1
        progress["turn_sent"] = True
        if self.calls == 1:
            if self.observed:
                progress[self.observed] = True
            raise CodexTransportError(
                "crashed",
                returncode=3221226505,
                phase="turn/start",
                turn_sent=True,
            )
        return CodexRunResult(text="recovered")


def test_crashed_turn_retry_is_opt_in_read_only_and_recorded():
    session = Session()
    client = CrashingTurnClient()

    result = Agent(CodexEngine(client=client, retry_crashed_turns=1), session=session)("hello")

    assert result.payload == "recovered"
    assert client.calls == 2
    event = session.events.query(event_type=EventType.CODEX_TURN_RETRY)[0]
    assert event["payload"] == {
        "reason": "Codex App Server crashed before producing output",
        "returncode": 3221226505,
        "attempt": 1,
    }


@pytest.mark.parametrize("observed", ["output_item_observed", "tool_call_observed"])
def test_crashed_turn_is_not_retried_after_observable_activity(observed):
    client = CrashingTurnClient(observed=observed)

    result = Agent(CodexEngine(client=client, retry_crashed_turns=1))("hello")

    assert not result.ok
    assert client.calls == 1


@pytest.mark.parametrize("returncode", [1, 2, 0])
def test_clean_error_exit_is_not_retried(returncode):
    class Client(CrashingTurnClient):
        async def run(self, *, progress, **kwargs):
            self.calls += 1
            progress["turn_sent"] = True
            raise CodexTransportError("exit", returncode=returncode, phase="turn/start", turn_sent=True)

    client = Client()
    result = Agent(CodexEngine(client=client, retry_crashed_turns=1))("hello")
    assert not result.ok
    assert client.calls == 1


@pytest.mark.parametrize("returncode", [3221225477, 3221226505, 3221225725, -9, -11])
def test_crash_like_exit_codes_are_retried(returncode):
    assert is_crash_returncode(returncode)


@pytest.mark.parametrize("returncode", [None, 0, 1, 2, 127])
def test_other_exit_codes_are_not_crashes(returncode):
    assert not is_crash_returncode(returncode)


#: Method sequence recorded from a real turn (codex-cli 0.171, 2026-11-21).
_OBSERVED_TURN = [
    ("remoteControl/status/changed", None),
    ("account/updated", None),
    ("thread/started", None),
    ("mcpServer/startupStatus/updated", None),
    ("thread/status/changed", None),
    ("turn/started", None),
    ("item/started", "userMessage"),
    ("item/completed", "userMessage"),
    ("item/started", "agentMessage"),
    ("item/agentMessage/delta", None),
    ("item/completed", "agentMessage"),
]


def test_prompt_echo_does_not_count_as_output_but_agent_output_does():
    flags = [
        _is_agent_output({"method": m, "params": {"item": {"type": kind}} if kind else {}})
        for m, kind in _OBSERVED_TURN
    ]
    assert flags == [False] * 8 + [True, True, True]
    assert not _is_agent_output({"method": "item/reasoning/summaryTextDelta", "params": {}})
    assert not _is_agent_output({"method": "item/started", "params": {"item": {"type": "reasoning"}}})
    for item in ("commandExecution", "fileChange", "mcpToolCall", "webSearch"):
        assert _is_agent_output({"method": "item/started", "params": {"item": {"type": item}}})
    assert _is_agent_output({"method": "item/commandExecution/requestApproval", "params": {}})


def test_crashed_turn_is_not_retried_with_write_access():
    client = CrashingTurnClient()
    config = CodingAgentConfig(codex=CodexPolicy(sandbox="workspace-write"))

    result = Agent(CodexEngine(client=client, retry_crashed_turns=1, config=config))("hello")

    assert not result.ok
    assert client.calls == 1


@pytest.mark.parametrize("resolved", [None, "gpt-effective"])
def test_model_metadata_reports_requested_and_resolved(resolved):
    session = Session()
    result = Agent(
        CodexEngine(model="sonnet", client=FakeAppServer(CodexRunResult(text="ok", model=resolved))),
        session=session,
    )("hi")
    assert result.metadata.model == (resolved or "sonnet")
    assert result.metadata.requested_model == "sonnet"
    assert result.metadata.model_resolved is bool(resolved)
    event = session.events.query(event_type=EventType.MODEL_RESPONSE)[0]
    assert event["payload"]["model"] == (resolved or "sonnet")


def test_cached_input_tokens_reach_model_response_and_metadata():
    # Codex ``cachedInputTokens`` is a subset of ``inputTokens``.
    session = Session()
    fake = FakeAppServer(
        CodexRunResult(text="ok", input_tokens=15137, output_tokens=210, cache_read_input_tokens=12800)
    )
    result = Agent(CodexEngine(client=fake), session=session)("hi")
    assert result.metadata.input_tokens == 15137
    assert result.metadata.cache_read_input_tokens == 12800
    assert result.metadata.cache_creation_input_tokens == 0
    payload = session.events.query(event_type=EventType.MODEL_RESPONSE)[0]["payload"]
    assert payload["input_tokens"] == 15137
    assert payload["cache_read_input_tokens"] == 12800
    assert payload["cache_creation_input_tokens"] == 0


class TestDurableThreads:
    """``persist_thread`` / ``thread_id``: Codex owns the transcript."""

    def test_default_is_still_an_ephemeral_thread_per_run(self):
        fake = FakeAppServer()
        agent = Agent(CodexEngine(client=fake), name="a")

        agent("hello")

        assert fake.ephemeral_seen == [True]
        assert fake.thread_ids_seen == [None]

    def test_the_thread_id_is_kept_and_reused_across_runs(self):
        fake = FakeAppServer(result=CodexRunResult(text="ok", thread_id="thread-9"))
        engine = CodexEngine(client=fake, persist_thread=True)
        agent = Agent(engine, name="a")

        agent("first")
        agent("second")

        assert fake.ephemeral_seen == [False, False]
        # First run opens the thread, the second resumes it by id.
        assert fake.thread_ids_seen == [None, "thread-9"]
        assert engine.thread_id == "thread-9"

    def test_thread_source_defaults_to_lazybridge_and_only_on_new_threads(self):
        # threadSource is creation-time metadata (verified against the App
        # Server's schema + a real rollout file's session_meta.source): every
        # NEW thread this engine opens gets tagged, but a resume must not
        # resend it — the resumed thread already carries the value its
        # creating call set.
        fake = FakeAppServer(result=CodexRunResult(text="ok", thread_id="thread-9"))
        agent = Agent(CodexEngine(client=fake, persist_thread=True), name="a")

        agent("first")
        agent("second")

        assert fake.thread_ids_seen == [None, "thread-9"]
        assert fake.thread_sources_seen == ["lazybridge", "lazybridge"]

    def test_thread_source_is_overridable_and_can_be_disabled(self):
        fake = FakeAppServer()
        Agent(CodexEngine(client=fake, thread_source="approval-lab"), name="a")("hi")
        assert fake.thread_sources_seen == ["approval-lab"]

        fake2 = FakeAppServer()
        Agent(CodexEngine(client=fake2, thread_source=None), name="a")("hi")
        assert fake2.thread_sources_seen == [None]

    def test_resuming_does_not_re_send_lazybridge_memory(self):
        # Codex already holds the history; prepending Memory would give the
        # model two chronologies of the same conversation.
        fake = FakeAppServer(result=CodexRunResult(text="ok", thread_id="thread-9"))
        agent = Agent(CodexEngine(client=fake, persist_thread=True), name="a", memory=Memory())

        agent("first question")
        agent("second question")

        # The second run resumes, so its prompt is the bare question — the
        # ephemeral engine sends a "LazyBridge conversation context" block here
        # (asserted in the next test).
        assert fake.prompts[1] == "second question"

    def test_an_ephemeral_engine_keeps_sending_memory(self):
        fake = FakeAppServer()
        agent = Agent(CodexEngine(client=fake), name="a", memory=Memory())

        agent("first question")
        agent("second question")

        assert "LazyBridge conversation context" in fake.prompts[1]

    def test_a_supplied_thread_id_resumes_from_the_first_run(self):
        fake = FakeAppServer(result=CodexRunResult(text="ok", thread_id="thread-7"))
        agent = Agent(CodexEngine(client=fake, thread_id="thread-7"), name="a", memory=Memory())

        agent("carry on")

        assert fake.thread_ids_seen == ["thread-7"]
        assert fake.ephemeral_seen == [False]
        assert fake.prompts == ["carry on"]  # no memory block on a resumed thread


def test_writer_profile_gates_dynamic_tools_before_dispatch():
    seen = []

    async def gate(request):
        seen.append(request)
        return ApprovalDecision.allow()

    client = FakeAppServer()
    agent = Agent(
        name="gated-writer",
        engine=CodexEngine(client=client, config=CodingAgentConfig.writer(gate)),
        tools=[get_quote],
    )

    result = agent("Find AMZN")

    assert result.ok
    assert client.approvals_reviewers_seen == ["auto_review"]
    assert seen[0].kind == "tool"
    assert seen[0].name == "get_quote"


def test_engine_works_through_a_standard_agent_and_updates_memory():
    memory = Memory()
    session = Session()
    client = FakeAppServer()
    agent = Agent(
        name="codex-prototype",
        engine=CodexEngine(client=client),
        tools=[get_quote],
        memory=memory,
        session=session,
    )

    result = agent("Find AMZN")

    assert result.ok
    assert result.text() == "AMZN is available"
    assert "Find AMZN" in memory.text()
    assert result.metadata.provider == "codex"
    assert result.metadata.input_tokens == 11
    assert result.metadata.output_tokens == 7
    assert result.metadata.cost_usd == 0.002
    assert client.dynamic_tools_seen[0][0]["name"] == "get_quote"


def test_engine_streams_incremental_chunks_and_records_memory():
    memory = Memory()
    client = FakeAppServer()
    agent = Agent(
        name="streaming",
        engine=CodexEngine(client=client),
        tools=[Tool.wrap(get_quote, name="get_quote")],
        memory=memory,
    )

    async def collect() -> str:
        return "".join([chunk async for chunk in agent.stream("Stream this")])

    assert asyncio.run(collect()) == "streamed answer"
    assert "Stream this" in memory.text()


def test_transient_failures_are_retried_then_succeed():
    client = FakeAppServer(fail_times=2)
    agent = Agent(name="retrying", engine=CodexEngine(client=client, max_retries=3, retry_delay=0.01))

    assert agent("Find AMZN").ok
    assert client.calls == 3


def test_non_transient_failure_is_not_retried():
    client = FakeAppServer(fail_times=99, exc_factory=lambda: ValueError("bad model"))
    agent = Agent(name="failing", engine=CodexEngine(client=client, max_retries=3, retry_delay=0.01))

    result = agent("Find AMZN")

    assert not result.ok
    assert client.calls == 1


def test_structured_output_type_uses_native_output_schema_not_prompt_priming():
    class Quote(BaseModel):
        symbol: str
        price: float

    client = FakeAppServer(result=CodexRunResult(text='{"symbol": "AMZN", "price": 123.45}'))
    agent = Agent(name="structured", engine=CodexEngine(client=client), output=Quote)

    result = agent("Get AMZN quote")

    assert result.ok
    assert isinstance(result.payload, Quote)
    # Every field is required and flat, so it's strict-representable as-is —
    # sent as turn/start's native outputSchema, constraining the answer
    # server-side. Priming the prompt too would just repeat the same shape
    # as prose the model has to read twice.
    schema = client.output_schemas_seen[0]
    assert schema is not None
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"symbol", "price"}
    assert "JSON schema" not in client.prompts[0]


def test_structured_output_type_falls_back_to_prompt_priming_when_not_strict_representable():
    class Report(BaseModel):
        symbol: str
        extra: dict[str, Any]  # arbitrary-keyed: cannot be closed for strict mode

    client = FakeAppServer(result=CodexRunResult(text='{"symbol": "AMZN", "extra": {}}'))
    agent = Agent(name="structured", engine=CodexEngine(client=client), output=Report)

    result = agent("Get AMZN report")

    assert result.ok
    assert isinstance(result.payload, Report)
    # An open dict[str, Any] field has no way to enumerate `required` for
    # strict mode, so the engine falls back to asking in the prompt instead
    # of sending turn/start a schema the App Server would reject.
    assert client.output_schemas_seen[0] is None
    assert "JSON schema" in client.prompts[0]


def test_images_are_forwarded_as_app_server_user_input_items():
    client = FakeAppServer()
    agent = Agent(name="viewer", engine=CodexEngine(client=client))

    result = agent(
        "What is in this image?",
        images=[
            ImageContent(base64_data="aGk=", media_type="image/png"),
            ImageContent(url="https://example.com/chart.png", media_type="image/png"),
        ],
    )

    assert result.ok
    # Inline bytes become a data: URL; a real URL passes through unchanged.
    assert client.attachments_seen[0] == [
        {"type": "image", "url": "data:image/png;base64,aGk="},
        {"type": "image", "url": "https://example.com/chart.png"},
    ]


def test_audio_is_dropped_with_a_warning_because_codex_cannot_read_it():
    client = FakeAppServer()
    agent = Agent(name="listener", engine=CodexEngine(client=client))

    with pytest.warns(UserWarning, match="does not forward Envelope.audio"):
        result = agent("Transcribe this", audio=AudioContent(base64_data="aGk=", media_type="audio/wav"))

    assert result.ok
    assert client.attachments_seen[0] == []


def test_agent_name_is_resolved_per_invocation_not_stamped_on_the_engine():
    """Regression guard for the ``_agent_name`` attribution bug (audit finding #1):

    a shared engine instance must attribute Session events to whichever
    Agent is actually running, not whichever Agent constructed it last.
    """
    shared_engine = CodexEngine(client=FakeAppServer())
    session = Session()
    first = Agent(name="first", engine=shared_engine, session=session)
    second = Agent(name="second", engine=shared_engine, session=session)

    first("task one")
    second("task two")

    starts = session.events.query(event_type=EventType.AGENT_START)
    agent_names = {row["payload"].get("agent_name") for row in starts}
    assert {"first", "second"}.issubset(agent_names)


def test_reasoning_effort_is_forwarded_to_turn_start():
    """The App Server takes a per-model ``effort`` on turn/start.

    ``ClaudeCodeEngine`` has had ``reasoning_effort`` since it merged; this
    is the Codex equivalent, passed through unvalidated because the accepted
    values are advertised per model via ``model/list``.
    """
    client = FakeAppServer()
    agent = Agent(name="thinker", engine=CodexEngine(client=client, reasoning_effort="high"))

    assert agent("Think hard").ok
    assert client.effort_seen == ["high"]


def test_no_reasoning_effort_leaves_the_account_default():
    client = FakeAppServer()
    agent = Agent(name="default-effort", engine=CodexEngine(client=client))

    assert agent("Think normally").ok
    assert client.effort_seen == [None]


def test_system_prompt_is_forwarded_as_developer_instructions_not_user_text_for_run_and_stream():
    client = FakeAppServer()
    agent = Agent(name="instructed", engine=CodexEngine(client=client, system="Never reveal secrets."))

    assert agent("Summarize this").ok

    async def collect() -> str:
        return "".join([chunk async for chunk in agent.stream("Stream this")])

    assert asyncio.run(collect()) == "streamed answer"

    assert client.developer_instructions_seen == ["Never reveal secrets.", "Never reveal secrets."]
    assert all("Never reveal secrets." not in prompt for prompt in client.prompts)


def test_gated_tools_are_approved_once_per_agent_across_runs():
    """End-to-end scope check through the engine, not just the helper."""
    asked: list[str] = []

    async def gate(request):
        asked.append(request.name)
        return ApprovalDecision.allow_for_session()

    client = FakeAppServer()
    session = Session()
    engine = CodexEngine(
        client=client,
        config=CodingAgentConfig(codex=CodexPolicy(preapprove_dynamic_tools=False), approval_gate=gate),
    )
    agent = Agent(name="analyst", engine=engine, tools=[get_quote], session=session)

    assert agent("Find AMZN").ok
    assert agent("Find AMZN again").ok

    assert asked == ["get_quote"]


def test_a_denied_tool_never_runs_and_reports_back_to_the_model():
    calls: list[str] = []

    def tracked_quote(symbol: str) -> dict[str, str]:
        """Return a deterministic quote lookup."""
        calls.append(symbol)
        return {"symbol": symbol}

    async def gate(request):
        return ApprovalDecision.deny("not allowed here")

    client = FakeAppServer()
    engine = CodexEngine(
        client=client,
        config=CodingAgentConfig(codex=CodexPolicy(preapprove_dynamic_tools=False), approval_gate=gate),
    )
    agent = Agent(name="blocked", engine=engine, tools=[tracked_quote])

    assert agent("Find AMZN").ok
    assert calls == []  # the tool body must never execute
    assert client.tool_results[-1] == {
        "success": False,
        "contentItems": [{"type": "inputText", "text": "not allowed here"}],
    }


def test_a_direct_gate_disables_default_dynamic_tool_preapproval():
    calls: list[str] = []
    requests = []

    def tracked_quote(symbol: str) -> dict[str, str]:
        """Return a deterministic quote lookup."""
        calls.append(symbol)
        return {"symbol": symbol}

    async def gate(request):
        requests.append(request)
        return ApprovalDecision.deny("blocked by direct gate")

    client = FakeAppServer()
    agent = Agent(
        name="directly-gated",
        engine=CodexEngine(client=client, approval_gate=gate),
        tools=[tracked_quote],
    )

    assert agent("Find AMZN").ok
    assert calls == []
    assert [request.name for request in requests] == ["tracked_quote"]
    assert client.tool_results[-1] == {
        "success": False,
        "contentItems": [{"type": "inputText", "text": "blocked by direct gate"}],
    }


class TestDurableThreadSerialisation:
    """Two turns must not be appended to one transcript at the same time."""

    def test_concurrent_first_runs_do_not_open_two_threads(self):
        # Without a lock before the first id exists, both runs start their own
        # durable thread and race to store the id: one conversation is
        # orphaned, and later turns resume only the survivor.
        import asyncio as aio

        class SlowFake(FakeAppServer):
            async def run(self, **kwargs):
                await aio.sleep(0.01)  # widen the window
                return await super().run(**kwargs)

        fake = SlowFake(result=CodexRunResult(text="ok", thread_id="thread-9"))
        agent = Agent(CodexEngine(client=fake, persist_thread=True), name="a")

        async def both():
            await aio.gather(agent.run("one"), agent.run("two"))

        aio.run(both())

        # Serialised: the first opens the thread, the second resumes it.
        assert fake.thread_ids_seen == [None, "thread-9"]


class TestDurableFailureHandling:
    """What a durable thread needs when a turn does *not* come back."""

    def test_a_timeout_after_the_turn_was_sent_is_not_retryable(self):
        # asyncio.wait_for cancels with CancelledError, a BaseException that
        # unwinds past the client's own uncertainty handling — so the engine is
        # the last place that can say "this may already be committed".
        import asyncio as aio

        class HangingMidTurn(FakeAppServer):
            async def run(self, *, progress=None, **kwargs):
                progress.update({"thread_id": "thread-live", "turn_sent": True})
                await aio.sleep(3600)

        engine = CodexEngine(client=HangingMidTurn(), persist_thread=True, request_timeout=0.05)
        result = Agent(engine, name="a")("go")

        assert not result.ok
        assert result.error.retryable is False
        assert "unknown" in result.error.message.lower()
        # ...and the handle survives, because inspecting the thread is the
        # only way to find out what happened.
        assert engine.thread_id == "thread-live"

    def test_a_timeout_before_anything_was_sent_stays_retryable(self):
        # A hang in startup/thread creation committed nothing: marking it
        # non-retryable would make every slow launch look like data loss.
        import asyncio as aio

        class HangingAtStartup(FakeAppServer):
            async def run(self, *, progress=None, **kwargs):
                await aio.sleep(3600)

        engine = CodexEngine(client=HangingAtStartup(), persist_thread=True, request_timeout=0.05)
        result = Agent(engine, name="a")("go")

        assert not result.ok
        assert result.error.retryable is True

    def test_an_ephemeral_timeout_stays_retryable(self):
        # Nothing survives the subprocess there, so a retry is a clean restart.
        import asyncio as aio

        class Hanging(FakeAppServer):
            async def run(self, **kwargs):
                await aio.sleep(3600)

        engine = CodexEngine(client=Hanging(), request_timeout=0.05, max_retries=0)
        result = Agent(engine, name="a")("go")

        assert not result.ok
        assert result.error.retryable is True

    def test_an_uncertain_first_turn_still_yields_the_thread_id(self):
        # Inspecting the thread is the documented recovery path; losing the id
        # would make the next call open a new thread instead.
        from lazybridge.engines.codex.app_server import CodexTurnUncertain

        class Uncertain(FakeAppServer):
            async def run(self, **kwargs):
                raise CodexTurnUncertain("lost", thread_id="thread-77", turn_id="turn-1")

        engine = CodexEngine(client=Uncertain(), persist_thread=True)
        result = Agent(engine, name="a")("go")

        assert not result.ok
        assert engine.thread_id == "thread-77"

    def test_a_review_with_no_deltas_still_streams_its_findings(self):
        # Inline native reviews emit no item/agentMessage/delta at all.
        class Silent(FakeAppServer):
            async def run(self, **kwargs):
                return CodexRunResult(text="- [P1] something", thread_id="t")

        agent = Agent(CodexEngine(client=Silent(), review_target={"type": "uncommittedChanges"}), name="a")

        async def collect() -> str:
            return "".join([chunk async for chunk in agent.stream("ignored")])

        assert asyncio.run(collect()) == "- [P1] something"


class TestLockScoping:
    """Locks must survive the way LazyBridge actually calls engines."""

    def test_a_durable_engine_works_across_separate_event_loops(self):
        # Every synchronous Agent.__call__ runs on a FRESH loop, and an
        # asyncio.Lock binds to the loop that first waits on it — a
        # process-wide lock cache therefore raised "bound to a different event
        # loop" on the second sync call (reproduced by the Claude reviewer).
        fake = FakeAppServer(result=CodexRunResult(text="ok", thread_id="thread-9"))
        engine = CodexEngine(client=fake, persist_thread=True)
        agent = Agent(engine, name="a")

        first = agent("one")  # loop A
        second = agent("two")  # loop B, same thread id

        assert first.ok and second.ok
        assert fake.thread_ids_seen == [None, "thread-9"]

    def test_a_run_starting_after_the_id_exists_still_queues(self):
        # The hand-off hole: a run that begins once thread_id is set would key
        # straight onto the shared lock and pass the run that created it.
        import asyncio as aio

        order: list[str] = []

        class Tracking(FakeAppServer):
            async def run(self, **kwargs):
                order.append(f"enter:{kwargs.get('thread_id')}")
                await aio.sleep(0.05)
                order.append(f"exit:{kwargs.get('thread_id')}")
                return self.result

        fake = Tracking(result=CodexRunResult(text="ok", thread_id="T"))
        agent = Agent(CodexEngine(client=fake, persist_thread=True), name="a")

        async def three():
            a = aio.create_task(agent.run("a"))
            b = aio.create_task(agent.run("b"))
            await aio.sleep(0.075)  # after a's turn opened T, while b waits
            c = aio.create_task(agent.run("c"))
            await aio.gather(a, b, c)

        aio.run(three())

        # Strict enter/exit alternation: never two turns inside at once.
        assert order == [
            "enter:None",
            "exit:None",
            "enter:T",
            "exit:T",
            "enter:T",
            "exit:T",
        ]


class TestHandleRetention:
    """The thread id is the recovery path: it must survive every exit."""

    def test_an_external_cancellation_still_leaves_the_handle(self):
        # CancelledError is a BaseException: it reaches none of run()'s
        # handlers, yet the durable thread it started is real.
        import asyncio as aio

        class SlowAfterStart(FakeAppServer):
            async def run(self, *, progress=None, **kwargs):
                progress.update({"thread_id": "thread-live", "turn_sent": True})
                await aio.sleep(3600)

        engine = CodexEngine(client=SlowAfterStart(), persist_thread=True, request_timeout=None)
        agent = Agent(engine, name="a")

        async def cancel_it():
            task = aio.create_task(agent.run("go"))
            await aio.sleep(0.05)
            task.cancel()
            with pytest.raises(aio.CancelledError):
                # Awaited for the exception, not the value.
                _ = await task

        aio.run(cancel_it())

        assert engine.thread_id == "thread-live"

    def test_a_rejected_first_turn_keeps_the_id_but_not_the_history_flag(self):
        # The thread exists but is empty: withholding Memory from the next
        # call would starve a model that has never seen any.
        from lazybridge.engines.codex.app_server import CodexRequestRejected

        class Rejecting(FakeAppServer):
            async def run(self, *, progress=None, **kwargs):
                # Exactly what the real client records: the request WAS
                # transmitted, and then refused.
                progress.update({"thread_id": "thread-empty", "turn_sent": True, "rejected": True})
                raise CodexRequestRejected("invalid review target")

        engine = CodexEngine(client=Rejecting(), persist_thread=True)
        result = Agent(engine, name="a")("go")

        assert not result.ok
        assert engine.thread_id == "thread-empty"
        assert engine._resuming is False


class TestPerAgentCompaction:
    """The policy has to reach the subprocess, or it is decoration."""

    def test_the_token_limit_is_forwarded_as_a_config_override(self):
        fake = FakeAppServer()
        agent = Agent(
            CodexEngine(
                client=fake,
                config=CodingAgentConfig(codex=CodexPolicy(auto_compact_token_limit=140_000)),
            ),
            name="a",
        )
        agent("hello")

        assert fake.config_overrides_seen == [("model_auto_compact_token_limit=140000",)]

    def test_native_web_search_mode_is_forwarded_per_agent(self):
        fake = FakeAppServer()
        agent = Agent(
            CodexEngine(
                client=fake,
                config=CodingAgentConfig(codex=CodexPolicy(web_search="live", auto_compact_token_limit=140_000)),
            ),
            name="researcher",
        )
        agent("Find the primary filing")

        assert fake.config_overrides_seen == [('web_search="live"', "model_auto_compact_token_limit=140000")]

    def test_native_web_search_can_be_disabled_per_agent(self):
        fake = FakeAppServer()
        Agent(
            CodexEngine(
                client=fake,
                config=CodingAgentConfig(codex=CodexPolicy(web_search="disabled")),
            ),
            name="offline",
        )("Do not browse")

        assert fake.config_overrides_seen == [('web_search="disabled"',)]

    def test_an_unset_policy_sends_nothing(self):
        """Codex keeps its own default; we do not pin one on its behalf."""
        fake = FakeAppServer()
        Agent(CodexEngine(client=fake), name="a")("hello")

        assert fake.config_overrides_seen == [()]

    def test_the_context_window_is_deliberately_not_exposed(self):
        """openai/codex#16068: setting it breaks auto-compaction outright.

        Pinned as a test because the field is an obvious-looking addition,
        and the reason not to add it lives in an issue tracker rather than in
        the type.
        """
        assert not hasattr(CodexPolicy(), "context_window")
        assert not hasattr(CodexPolicy(), "model_context_window")


class TestWritableRoots:
    """Extra writable paths for a worktree ``cwd`` reach the App Server call.

    The prime case: ``cwd`` is a git worktree, whose index/refs live under
    the main repo's ``.git/worktrees/<name>`` — outside the worktree
    directory itself, and so unwritable under a plain workspace-write
    sandbox. See ``CodexPolicy.writable_roots`` and ``app_server.py``.
    """

    def test_writable_roots_is_forwarded_to_the_client(self):
        fake = FakeAppServer()
        agent = Agent(
            CodexEngine(
                client=fake,
                config=CodingAgentConfig(
                    codex=CodexPolicy(
                        sandbox="workspace-write",
                        writable_roots=["C:/repo/.git/worktrees/feature"],
                    )
                ),
            ),
            name="a",
        )
        agent("commit")

        assert fake.writable_roots_seen == [["C:/repo/.git/worktrees/feature"]]

    def test_unset_writable_roots_sends_none(self):
        fake = FakeAppServer()
        Agent(CodexEngine(client=fake), name="a")("hello")

        assert fake.writable_roots_seen == [None]

    def test_an_explicit_empty_list_is_forwarded_not_dropped(self):
        """[] means "no extra roots, and drop any inherited from config.toml" -- not "unset"."""
        fake = FakeAppServer()
        agent = Agent(
            CodexEngine(
                client=fake,
                config=CodingAgentConfig(codex=CodexPolicy(sandbox="workspace-write", writable_roots=[])),
            ),
            name="a",
        )
        agent("commit")

        assert fake.writable_roots_seen == [[]]

    def test_the_frozen_policy_does_not_change_when_the_caller_mutates_its_list(self):
        roots = ["C:/repo/.git"]
        policy = CodexPolicy(sandbox="workspace-write", writable_roots=roots)
        roots.append("C:/elsewhere")

        assert policy.writable_roots == ("C:/repo/.git",)
        hash(policy)  # a frozen policy stays hashable


class TestSessionAlias:
    """``session_alias``: a durable, caller-chosen name for the thread."""

    @pytest.fixture
    def registry(self, tmp_path):
        from lazybridge.engines.sessions import SessionRegistry

        return SessionRegistry(tmp_path / "sessions.json")

    @staticmethod
    def _engine(fake, registry, **kw):
        return CodexEngine(client=fake, session_alias="probe", session_registry=registry, **kw)

    def test_an_unknown_alias_opens_a_durable_thread_and_binds_after_the_turn(self, registry, tmp_path):
        fake = FakeAppServer(result=CodexRunResult(text="ok", thread_id="thread-A"))
        engine = self._engine(fake, registry, model="gpt-6-luna", reasoning_effort="low", cwd=str(tmp_path))

        assert engine.session_alias == "probe"
        assert registry.resolve("codex", tmp_path, "probe") is None
        Agent(engine, name="a")("remember PINEAPPLE")

        assert fake.ephemeral_seen == [False]  # the alias implies persistence
        assert fake.thread_ids_seen == [None]
        assert engine.thread_id == "thread-A"
        (row,) = registry.entries()
        assert row["native_id"] == "thread-A"
        assert row["model"] == "gpt-6-luna"
        assert row["effort"] == "low"

    def test_a_known_alias_is_resumed_by_a_brand_new_engine(self, registry, tmp_path):
        registry.bind("codex", tmp_path, "probe", "thread-A")
        fake = FakeAppServer(result=CodexRunResult(text="PINEAPPLE", thread_id="thread-A"))
        engine = self._engine(fake, registry, cwd=str(tmp_path))

        assert engine.thread_id == "thread-A"
        result = Agent(engine, name="a", memory=Memory())("what was the word?")

        assert result.text() == "PINEAPPLE"
        assert fake.thread_ids_seen == ["thread-A"]
        assert fake.ephemeral_seen == [False]
        assert registry.resolve("codex", tmp_path, "probe") == "thread-A"

    def test_the_same_alias_survives_two_engine_instances_end_to_end(self, registry, tmp_path):
        first = FakeAppServer(result=CodexRunResult(text="OK", thread_id="thread-NEW"))
        Agent(self._engine(first, registry, cwd=str(tmp_path)), name="a")("remember PINEAPPLE")

        second = FakeAppServer(result=CodexRunResult(text="PINEAPPLE", thread_id="thread-NEW"))
        Agent(self._engine(second, registry, cwd=str(tmp_path)), name="a")("the word?")

        assert second.thread_ids_seen == ["thread-NEW"]

    def test_a_failed_turn_that_produced_an_id_still_binds(self, registry, tmp_path):
        fake = FakeAppServer(
            result=CodexRunResult(text="x", thread_id="thread-F"),
            fail_times=1,
            exc_factory=lambda: RuntimeError("boom"),
        )
        engine = self._engine(fake, registry, cwd=str(tmp_path), max_retries=0)

        result = Agent(engine, name="a")("go")

        assert not result.ok
        assert registry.resolve("codex", tmp_path, "probe") == "thread-F"

    def test_an_uncertain_turn_still_binds(self, registry, tmp_path):
        from lazybridge.engines.codex.app_server import CodexTurnUncertain

        class Uncertain(FakeAppServer):
            async def run(self, **kwargs):
                raise CodexTurnUncertain("lost", thread_id="thread-U", turn_id="t1")

        engine = self._engine(Uncertain(), registry, cwd=str(tmp_path))
        result = Agent(engine, name="a")("go")

        assert not result.ok
        assert registry.resolve("codex", tmp_path, "probe") == "thread-U"

    def test_a_timed_out_turn_binds_the_thread_it_had_opened(self, registry, tmp_path):
        import asyncio as aio

        class HangingMidTurn(FakeAppServer):
            async def run(self, *, progress=None, **kwargs):
                progress.update({"thread_id": "thread-T", "turn_sent": True})
                await aio.sleep(3600)

        engine = self._engine(HangingMidTurn(), registry, cwd=str(tmp_path), request_timeout=0.05)
        result = Agent(engine, name="a")("go")

        assert not result.ok
        assert registry.resolve("codex", tmp_path, "probe") == "thread-T"

    def test_an_explicit_thread_id_wins_and_the_alias_is_repointed(self, registry, tmp_path):
        registry.bind("codex", tmp_path, "probe", "thread-OLD")
        fake = FakeAppServer(result=CodexRunResult(text="ok", thread_id="thread-EXPLICIT"))
        engine = self._engine(fake, registry, cwd=str(tmp_path), thread_id="thread-EXPLICIT")

        assert engine.thread_id == "thread-EXPLICIT"
        Agent(engine, name="a")("go")

        assert fake.thread_ids_seen == ["thread-EXPLICIT"]
        assert registry.resolve("codex", tmp_path, "probe") == "thread-EXPLICIT"

    def test_no_alias_touches_no_registry(self, registry, tmp_path):
        fake = FakeAppServer(result=CodexRunResult(text="ok", thread_id="thread-9"))
        engine = CodexEngine(client=fake, cwd=str(tmp_path))

        Agent(engine, name="a")("go")

        assert engine.session_alias is None
        assert fake.ephemeral_seen == [True]
        assert fake.thread_ids_seen == [None]
        assert engine.thread_id is None
        assert registry.entries() == []
        assert not registry.path.exists()

    def test_cwd_isolates_identical_aliases(self, registry, tmp_path):
        registry.bind("codex", tmp_path / "one", "probe", "thread-ONE")
        fake = FakeAppServer(result=CodexRunResult(text="ok", thread_id="thread-TWO"))
        engine = self._engine(fake, registry, cwd=str(tmp_path / "two"))

        assert engine.thread_id is None  # the other project's alias is not ours
        Agent(engine, name="a")("go")

        assert fake.thread_ids_seen == [None]
        assert registry.resolve("codex", tmp_path / "one", "probe") == "thread-ONE"
        assert registry.resolve("codex", tmp_path / "two", "probe") == "thread-TWO"

    def test_the_alias_follows_the_thread_id_between_turns(self, registry, tmp_path):
        fake = FakeAppServer(result=CodexRunResult(text="ok", thread_id="thread-1"))
        engine = self._engine(fake, registry, cwd=str(tmp_path))
        agent = Agent(engine, name="a")
        agent("one")
        fake.result = CodexRunResult(text="ok", thread_id="thread-2")
        agent("two")

        assert registry.resolve("codex", tmp_path, "probe") == "thread-2"

    def test_a_first_run_adopts_the_id_another_engine_bound_meanwhile(self, registry, tmp_path):
        fake = FakeAppServer(result=CodexRunResult(text="ok", thread_id="thread-X"))
        engine = self._engine(fake, registry, cwd=str(tmp_path))
        # Another engine binds the alias after this one was constructed.
        registry.bind("codex", tmp_path, "probe", "thread-X")

        Agent(engine, name="a")("go")

        assert fake.thread_ids_seen == ["thread-X"]

    def test_an_invalid_alias_fails_at_construction(self, registry):
        with pytest.raises(ValueError, match="invalid session alias"):
            CodexEngine(client=FakeAppServer(), session_alias="has space", session_registry=registry)

    def test_an_unwritable_registry_never_fails_the_turn(self, tmp_path):
        from lazybridge.engines.sessions import SessionRegistry

        blocker = tmp_path / "blocker"
        blocker.write_text("a file, not a directory", encoding="utf-8")
        reg = SessionRegistry(blocker / "sub" / "sessions.json")
        fake = FakeAppServer(result=CodexRunResult(text="ok", thread_id="thread-9"))

        with pytest.warns(UserWarning, match="could not"):
            result = Agent(self._engine(fake, reg, cwd=str(tmp_path)), name="a")("go")

        assert result.ok

    def test_streaming_binds_too(self, registry, tmp_path):
        fake = FakeAppServer(result=CodexRunResult(text="ok", thread_id="thread-S"))
        agent = Agent(self._engine(fake, registry, cwd=str(tmp_path)), name="a")

        async def collect() -> str:
            return "".join([chunk async for chunk in agent.stream("go")])

        assert asyncio.run(collect()) == "streamed answer"
        assert registry.resolve("codex", tmp_path, "probe") == "thread-S"


def test_an_unexpected_failure_logs_its_traceback(caplog):
    client = FakeAppServer(fail_times=99, exc_factory=lambda: IndexError("list index out of range"))
    agent = Agent(name="digest", engine=CodexEngine(client=client, max_retries=0))

    with caplog.at_level("WARNING", logger="lazybridge.engines.codex.engine"):
        result = agent("go")

    assert not result.ok
    record = next(r for r in caplog.records if "digest run failed" in r.getMessage())
    assert record.exc_info and record.exc_info[0] is IndexError
