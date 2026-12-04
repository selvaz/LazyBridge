"""Prototype ``Engine`` implementation backed by Claude Agent SDK."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import time
import uuid
import warnings
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeVar, get_origin

from lazybridge.engines._tool_clock import ToolClock, wait_with_tool_clock
from lazybridge.engines.base import resolve_agent_name
from lazybridge.engines.coding import (
    ApprovalGate,
    CodingAgentConfig,
    closing_iter,
    loop_scoped_lock,
    remembering_gate,
    session_approvals,
)
from lazybridge.engines.sessions import AliasBinding, SessionRegistry
from lazybridge.envelope import Envelope, EnvelopeMetadata
from lazybridge.model_tiers import translate_model
from lazybridge.policy import PolicyDenied, current_policy_context
from lazybridge.session import EventType

from .mcp_adapter import to_mcp_tools
from .protocol import MCP_SERVER_NAME, ClaudeSdkClient, ClaudeSdkOptions, StreamIdleGuard
from .sdk_client import AgentSdkClient, ClaudeSdkRequestError

_logger = logging.getLogger(__name__)

_T = TypeVar("_T")

#: Exception types treated as transient and worth retrying — connection /
#: process-level failures, not logical errors (bad model, tool failure,
#: malformed args). Mirrors ``LLMEngine``'s "429/5xx/network/timeout" retry
#: policy at the granularity available to a CLI/SDK-backed engine: there is
#: no per-HTTP-call visibility here, only pass/fail on the whole SDK call.
_TRANSIENT_ERROR_TYPES: tuple[type[BaseException], ...] = (TimeoutError, ConnectionError, OSError)
#: OSError subclasses that indicate a permanent configuration problem
#: (missing/unreadable ``claude`` executable) rather than a transient
#: connection blip — must not be retried.
_NON_TRANSIENT_OS_TYPES: tuple[type[OSError], ...] = (
    FileNotFoundError,
    PermissionError,
    NotADirectoryError,
    IsADirectoryError,
)
#: HTTP status codes on ``ClaudeSdkRequestError.status`` treated as
#: transient provider failures — mirrors LLMEngine's "429/5xx" policy.
_TRANSIENT_HTTP_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}

#: The Claude Agent SDK's own message reader (``_internal/query.py``) raises
#: a bare, untyped ``Exception`` when the CLI subprocess crashes right after
#: emitting a result frame while a background tool task was still in flight
#: (see the SDK's own comment referencing upstream issue #1088) — it
#: replaces the resulting ``ProcessError`` with the last result's text,
#: producing messages like "Claude Code returned an error result: success"
#: even though that turn actually completed. There is no typed exception to
#: match on, so match the SDK-authored prefix instead. A fresh retry (no
#: ``resume``) reruns the same turn and reliably succeeds in practice.
_SDK_RESULT_RACE_PREFIX = "Claude Code returned an error result:"
_SDK_INITIALIZE_TIMEOUT = "Control request timeout: initialize"


def _guards_stream_idle(client: ClaudeSdkClient) -> bool:
    """Default to the engine's idle guard for clients without the capability."""
    return isinstance(client, StreamIdleGuard) and client.guards_stream_idle


def _is_transient(exc: BaseException) -> bool:
    if exc.__cause__ is not None and exc.__cause__ is not exc:
        return _is_transient(exc.__cause__)
    if _SDK_INITIALIZE_TIMEOUT in str(exc):
        return True
    if isinstance(exc, ClaudeSdkRequestError):
        return exc.status in _TRANSIENT_HTTP_STATUS
    if isinstance(exc, _NON_TRANSIENT_OS_TYPES):
        return False
    if isinstance(exc, _TRANSIENT_ERROR_TYPES):
        return True
    return type(exc) is Exception and str(exc).startswith(_SDK_RESULT_RACE_PREFIX)


def _output_schema(output_type: Any) -> dict[str, Any] | None:
    """Derive the JSON schema for ``output_type``, or ``None``.

    ``output_type`` reaches ``run``/``stream`` on every call (it can change
    turn to turn, e.g. during ``Agent._validate_and_retry``'s correction
    loop). Returns ``None`` for the default ``str``/``Any`` output type
    (nothing to constrain) or when the schema can't be derived — in which
    case the run falls back to LazyBridge's post-hoc JSON parse and retry.
    """
    if output_type is str or output_type is Any:
        return None
    if not (isinstance(output_type, type) or get_origin(output_type) is not None):
        return None
    try:
        from pydantic import BaseModel, TypeAdapter

        if isinstance(output_type, type) and issubclass(output_type, BaseModel):
            return dict(output_type.model_json_schema())
        return dict(TypeAdapter(output_type).json_schema())
    except Exception:
        return None


def _output_format(output_type: Any) -> dict[str, Any] | None:
    """Native structured output for the Agent SDK, mirroring ``LLMEngine``.

    The SDK's ``output_format`` (``--json-schema`` on the CLI) constrains the
    final message server-side and returns the parsed object on
    ``ResultMessage.structured_output`` — the same guarantee ``LLMEngine``
    gets from ``StructuredOutputConfig``, and strictly better than asking for
    JSON in the prompt: no prose to strip, no wasted ``_validate_and_retry``
    turns. Verified live (claude_agent_sdk 0.2.128) to accept a plain Pydantic
    schema, optional fields and ``$defs`` included — no strict-mode rewrite
    needed, unlike Codex's ``turn/start`` ``outputSchema``.
    """
    schema = _output_schema(output_type)
    return {"type": "json_schema", "schema": schema} if schema is not None else None


class ClaudeCodeEngine:
    """A standard LazyBridge Engine whose model loop is Claude Code.

    It deliberately accepts the same run parameters as ``LLMEngine`` and is
    stateless at the Claude SDK layer: LazyBridge ``Memory``
    remains the one conversation memory and is updated after a successful run.

    Time spent inside your own application tools, e.g. sub-agents, does not
    count toward ``request_timeout`` or ``stream_idle_timeout``. Overlapping
    tool calls pause the request budget once; the idle window restarts after
    the last tool finishes. Native Claude tools still count as runtime time.
    Buffered ``run`` calls have a hard ``request_timeout`` across
    initialization, retries, and processing. Streaming calls deliberately do
    not: only their initialization is bounded by ``initialize_timeout`` and
    subsequent stalls by ``stream_idle_timeout``.

    **Durable sessions.** ``persist_session=True`` keeps the Claude Code
    session and exposes :attr:`session_id`; ``ClaudeCodeEngine(session_id=...)``
    resumes it — from a *later process*, since the SDK stores sessions on disk.
    That is the mirror of ``CodexEngine(persist_thread=...)``, and it is what
    makes a follow-up question cheap: Claude still has what it read.

    It differs from ``session_mode="runtime"``, which parks the id on a
    LazyBridge ``Session`` object and therefore never leaves the process. When
    an explicit ``session_id`` is set it wins over the parked one.

    Resuming moves where the conversation lives, so it also stops prepending
    ``Memory`` to the prompt (Claude has the history; sending it again states
    the same turns twice) and serialises runs per session id on the running
    event loop — one session is one transcript.

    **Session aliases.** ``session_alias="review"`` names the durable session:
    the engine resumes whatever session that alias is bound to (for this
    ``cwd``) in the :class:`~lazybridge.engines.sessions.SessionRegistry`,
    opens a fresh durable session if the alias is new, and (re)binds the alias
    to the session id as soon as the SDK reports it, so a turn that then fails
    or times out is still resumable by name. An explicit ``session_id`` wins
    over the registry and the alias is re-pointed at it. An alias implies
    ``persist_session``. It is unrelated to ``session_name``, which only labels
    the runtime-mode slot. Without ``session_alias`` nothing changes.
    """

    def __init__(
        self,
        model: str = "sonnet",
        *,
        cwd: str | None = None,
        system: str | None = None,
        max_turns: int = 20,
        file_roots: list[str | Path] | None = None,
        web: bool = True,
        reasoning_effort: str | None = None,
        thinking: str | int | None = None,
        fallback_model: str | None = None,
        session_mode: str = "memory",
        session_name: str | None = None,
        session_id: str | None = None,
        persist_session: bool = False,
        request_timeout: float | None = 120.0,
        initialize_timeout: float = 120.0,
        stream_idle_timeout: float | None = 90.0,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        tool_timeout: float | None = None,
        config: CodingAgentConfig | None = None,
        approval_gate: ApprovalGate | None = None,
        client: ClaudeSdkClient | None = None,
        tag: str | None = "lazybridge",
        session_alias: str | None = None,
        session_registry: SessionRegistry | None = None,
    ) -> None:
        # An OpenAI tier id ("gpt-6.1-terra") is translated to the Claude
        # equivalent; the Claude CLI rejects the OpenAI namespace.
        self.requested_model = model
        self.model = translate_model(model, "claude_code") or model
        self.cwd = cwd
        self.system = system
        self.max_turns = max_turns
        if request_timeout is not None and request_timeout <= 0:
            raise ValueError(f"request_timeout must be > 0 or None, got {request_timeout!r}")
        self.request_timeout = request_timeout
        if initialize_timeout <= 0:
            raise ValueError(f"initialize_timeout must be > 0, got {initialize_timeout!r}")
        self.initialize_timeout = initialize_timeout
        if stream_idle_timeout is not None and stream_idle_timeout <= 0:
            raise ValueError(f"stream_idle_timeout must be > 0 or None, got {stream_idle_timeout!r}")
        self.stream_idle_timeout = stream_idle_timeout
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries!r}")
        self.max_retries = max_retries
        if retry_delay <= 0:
            raise ValueError(f"retry_delay must be > 0, got {retry_delay!r}")
        self.retry_delay = retry_delay
        if tool_timeout is not None and tool_timeout <= 0:
            raise ValueError(f"tool_timeout must be > 0 or None, got {tool_timeout!r}")
        self.tool_timeout = tool_timeout
        # No explicit config preserves the pre-1.1 behaviour. Choose
        # ``CodingAgentConfig.reviewer()`` or ``.writer(gate)`` to opt into
        # the fail-closed profiles.
        self.config = config or CodingAgentConfig()
        configured_gate = self.config.approval_gate
        if approval_gate is not None and configured_gate is not None and approval_gate is not configured_gate:
            raise ValueError("approval_gate conflicts with CodingAgentConfig.approval_gate")
        self._direct_approval_gate = approval_gate is not None
        self.approval_gate = approval_gate if approval_gate is not None else configured_gate
        if self.config.claude.ask_tools and self.approval_gate is None:
            raise ValueError("ask_tools requires an approval_gate")
        # ``file_roots`` confines file tools through a hook. Require a gate
        # for tools like Bash that can operate outside those roots.
        _hook_confined = {"Read", "Glob", "Grep", "Edit", "Write", "NotebookEdit", "WebSearch", "WebFetch"}
        unconfined = tuple(t for t in self.config.claude.extra_tools if t not in _hook_confined)
        if unconfined and self.approval_gate is None:
            raise ValueError(
                f"extra_tools grants {unconfined} which file_roots cannot confine; "
                "configure CodingAgentConfig.approval_gate so a policy governs them "
                "(granting Bash without a gate would be an unconfined shell)"
            )
        roots = file_roots if file_roots is not None else ([cwd] if cwd else [])
        self.file_roots = tuple(str(Path(root).resolve()) for root in roots if root is not None)
        self.web = web
        if reasoning_effort not in {None, "low", "medium", "high", "xhigh", "max"}:
            raise ValueError("reasoning_effort must be low, medium, high, xhigh, max, or None")
        self.reasoning_effort = reasoning_effort
        self.thinking = self._thinking_config(thinking)
        self.fallback_model = fallback_model
        if session_mode not in {"memory", "runtime"}:
            raise ValueError("session_mode must be 'memory' or 'runtime'")
        self.session_mode = session_mode
        self.session_name = session_name
        #: Caller-chosen durable name for this engine's session; see the class
        #: docstring. ``None`` (the default) leaves session handling untouched.
        self.session_alias = session_alias
        self._alias: AliasBinding | None = None
        if session_alias is not None:
            self._alias = AliasBinding("claude", session_alias, cwd, session_registry)
            # An explicit id wins; otherwise adopt whatever the alias is bound to.
            if session_id is None:
                session_id = self._alias.known_id()
            persist_session = True
        #: Claude Code session to resume, and after each run the session the
        #: run used. Unlike ``session_mode="runtime"`` — which parks the id on
        #: a LazyBridge ``Session`` object and so only spans one process — this
        #: is a plain handle the caller keeps, so a *later process* can resume
        #: the same conversation (the SDK stores sessions on disk).
        self.session_id = session_id
        self.persist_session = persist_session or session_id is not None
        #: True once this engine is continuing an existing session, so the
        #: prompt stops carrying LazyBridge ``Memory``: Claude already has the
        #: history, and sending it again states past turns twice.
        self._resuming = session_id is not None
        #: Applied, once, to every NEW durable session this engine creates —
        #: never on resume, a tag already set stays set. Unlike Codex's
        #: ``thread_source`` (sent at creation, on the wire), the Agent SDK
        #: has no such field: this is instead appended post-hoc via the
        #: SDK's own ``tag_session()`` (a ``{"type":"tag",...}`` JSONL entry
        #: in the session file — the same mechanism ``list_sessions()``/the
        #: interactive CLI's session picker read). Defaults to
        #: ``"lazybridge"`` so every session this engine starts is
        #: identifiable later — ``list_sessions()`` has no server-side tag
        #: filter, so filter its returned list by ``.tag == "lazybridge"``,
        #: then ``delete_session(s.session_id)`` for a retention/cleanup
        #: pass. Pass ``None`` to skip tagging. Requires
        #: ``persist_session=True`` (or a ``session_id``) — an ephemeral
        #: session has nothing durable to tag.
        self.tag = tag
        #: Guards the run that *creates* the session, before there is an id to
        #: key the shared per-session lock on.
        self._own_lock_key = f"claude-own:{uuid.uuid4().hex}"
        self._client = client or AgentSdkClient()

    @property
    def _own_lock(self) -> asyncio.Lock:
        """This engine's own lock, scoped to the RUNNING event loop.

        An engine is reused across ``asyncio.run()`` calls (every synchronous
        ``Agent.__call__`` is a fresh loop); a plain ``asyncio.Lock`` would bind
        to the first loop that contended on it and raise on the next.
        """
        return loop_scoped_lock(self._own_lock_key)

    @staticmethod
    def _thinking_config(value: str | int | None) -> dict[str, Any] | None:
        if value is None:
            return None
        if value in {"adaptive", "disabled"}:
            return {"type": value}
        if isinstance(value, int) and value > 0:
            return {"type": "enabled", "budget_tokens": value}
        raise ValueError("thinking must be 'adaptive', 'disabled', a positive token budget, or None")

    def _runtime_slot(self, agent_name: str) -> str:
        return f"claude-code:{self.session_name or agent_name}"

    def _session_lock(self) -> Any:
        """Serialise turns that continue the same Claude Code session.

        One session is one transcript: two turns appended at once interleave.
        Before the first durable turn there is no id to key on, and that is not
        a free pass — two concurrent first turns would open two sessions and
        race to store their ids — so a persistent engine always queues on a
        lock of its own first.

        The own lock is taken FIRST and held for the whole turn, then the
        alias lock (aliased engines), then the session id's lock; that order is
        used everywhere, so no two turns can ever wait on each other's locks.
        Taking the own lock unconditionally closes a hand-off hole: once the
        first turn published an id, a later call used to key straight onto the
        id lock and bypass the own lock a still-queued first call was holding.

        All locks are scoped to the running event loop; see ``loop_scoped_lock``.
        """
        if not self.persist_session:
            return contextlib.nullcontext()
        return self._persistent_session_lock()

    @contextlib.asynccontextmanager
    async def _persistent_session_lock(self) -> Any:
        async with self._own_lock:
            if self._alias is not None:
                alias = self._alias
                async with loop_scoped_lock(f"claude-alias:{alias.kind}:{alias.scope}:{alias.alias}"):
                    self._refresh_alias()
                    async with self._id_lock():
                        yield
            else:
                async with self._id_lock():
                    yield

    @contextlib.asynccontextmanager
    async def _id_lock(self) -> Any:
        """The shared lock of this engine's session id, when it has one.

        Serialises a *different* engine resuming the same session by its raw
        id (or through another alias); a no-op while no id exists yet, since
        then the own/alias lock already covers the creating turn.
        """
        if not self.session_id:
            yield
            return
        async with loop_scoped_lock(f"claude-session:{self.session_id}"):
            yield

    def _resume_id(self, session: Any | None, agent_name: str) -> str | None:
        # An explicit handle wins over the Session-parked one: the caller
        # naming a session is a stronger statement than the ambient default.
        if self.session_id:
            return self.session_id
        if self.session_mode != "runtime" or session is None:
            return None
        state = getattr(session, "_lazybridge_runtime_sessions", {})
        return state.get(self._runtime_slot(agent_name))

    def _tag_new_session(self, session_id: str) -> None:
        """Best-effort ``tag_session()`` call for a session just created.

        Called only when this engine transitions from no-session to
        having one — never on every turn of an already-tagged session,
        since the SDK appends a JSONL line per call and "most recent tag
        wins" makes repeat calls pointless I/O, not idempotent no-ops.
        Failure is a warning, not a raised error: a tag is identification
        metadata, not something a run's success should depend on.
        """
        if self.tag is None:
            return
        try:
            from claude_agent_sdk import tag_session

            tag_session(session_id, self.tag, directory=self.cwd)
        except Exception as exc:  # defensive: tagging must never break a run
            warnings.warn(f"ClaudeCodeEngine: could not tag session {session_id!r}: {exc}", stacklevel=2)

    def _learn_session(self, session_id: str | None) -> None:
        """Alias engines only: keep and bind a session id the moment it is known.

        Runs from the SDK's early ``on_session_id`` report and from the failure
        handlers, so an interrupted or failed turn still leaves the alias
        pointing at its session. The success path keeps its own bookkeeping
        and only adds the bind.
        """
        if self._alias is None or not session_id:
            return
        if not self._resuming:
            self._tag_new_session(session_id)
        self.session_id = session_id
        self._resuming = True
        self._alias.bind(session_id, model=self.model, effort=self.reasoning_effort)

    def _refresh_alias(self) -> None:
        """Adopt an id another engine bound to our alias since construction.

        Only while this engine has no session yet; called inside the session
        lock so a queued first run sees the id the run ahead of it created.
        """
        if self._alias is not None and not self.session_id:
            known = self._alias.known_id()
            if known:
                self.session_id = known
                self._resuming = True

    def _remember_session(self, session: Any | None, agent_name: str, runtime_id: str | None) -> None:
        if self.session_mode != "runtime" or session is None or not runtime_id:
            return
        state = getattr(session, "_lazybridge_runtime_sessions", None)
        if state is None:
            state = {}
            session._lazybridge_runtime_sessions = state
        state[self._runtime_slot(agent_name)] = runtime_id

    def _attachments(self, env: Envelope[Any]) -> tuple[dict[str, Any], ...]:
        """Convert ``Envelope.images`` into Anthropic image content blocks.

        Only inline bytes are forwarded: the CLI accepts a ``base64`` source
        (verified live) but rejects a ``url`` one, so URL-only images are
        dropped with a warning rather than silently costing a turn — pass a
        path or bytes and LazyBridge's ``_coerce_image`` inlines them.

        ``Envelope.audio`` is never forwarded: Claude accepts no audio input.
        """
        blocks: list[dict[str, Any]] = []
        for image in env.images or []:
            data = getattr(image, "base64_data", None)
            if data:
                blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": getattr(image, "media_type", None) or "image/png",
                            "data": data,
                        },
                    }
                )
            else:
                warnings.warn(
                    f"{type(self).__name__}: Claude Code accepts inline image bytes only — "
                    f"the URL image {getattr(image, 'url', None)!r} was dropped from this run. "
                    "Pass a local path or bytes instead (ImageContent.from_path).",
                    UserWarning,
                    stacklevel=4,
                )
        if env.audio is not None:
            warnings.warn(
                f"{type(self).__name__} does not forward Envelope.audio: Claude accepts no "
                "audio input — attachment dropped from this run.",
                UserWarning,
                stacklevel=4,
            )
        return tuple(blocks)

    def _prompt(self, env: Envelope[Any], memory: Any | None) -> str:
        parts: list[str] = []
        if memory is not None:
            history = self._memory_text(memory)
            if history:
                parts.append(f"Conversation context from LazyBridge:\n{history}")
        if env.context:
            parts.append(f"Additional context:\n{env.context}")
        parts.append(env.task or env.text())
        return "\n\n".join(part for part in parts if part)

    @staticmethod
    def _memory_text(memory: Any) -> str:
        if not hasattr(memory, "messages"):
            return str(memory.text())
        lines: list[str] = []
        for message in memory.messages():
            role = str(getattr(message, "role", "user")).replace("Role.", "").title()
            lines.append(f"{role}: {getattr(message, 'content', '')}")
        return "\n".join(lines)

    async def _idle_guarded_stream(
        self, agen: AsyncIterator[Any], tool_clock: ToolClock | None = None
    ) -> AsyncGenerator[Any, None]:
        """Yield items from ``agen``, raising on inter-chunk idle timeout.

        Mirrors ``LLMEngine._idle_guarded_stream``: catches a stalled SDK
        stream (no chunk for ``stream_idle_timeout`` seconds) instead of
        pinning the consumer forever.  A transparent passthrough when
        ``stream_idle_timeout`` is ``None``.
        """
        async with closing_iter(agen) as inner:
            if self.stream_idle_timeout is None or _guards_stream_idle(self._client):
                async for item in inner:
                    yield item
                return
            aiter = inner.__aiter__()
            while True:
                try:
                    item = await wait_with_tool_clock(
                        aiter.__anext__(), self.stream_idle_timeout, tool_clock, idle=True
                    )
                except StopAsyncIteration:
                    return
                except TimeoutError as exc:
                    raise TimeoutError(
                        f"Claude Code stream went idle for {self.stream_idle_timeout}s without "
                        "delivering a chunk (set ClaudeCodeEngine(stream_idle_timeout=...) to a "
                        "higher value if streams legitimately pause that long)."
                    ) from exc
                yield item

    async def _call_with_retries(
        self,
        make_call: Callable[[], Awaitable[_T]],
        tool_clock: ToolClock | None = None,
        stderr_lines: deque[str] | None = None,
    ) -> _T:
        """Run ``make_call()`` under ``request_timeout``, retrying transient failures.

        ``make_call`` is a thunk (not a bare coroutine) because a coroutine
        object can only be awaited once — each retry needs a fresh one.
        Mirrors ``LLMEngine``/``Executor``'s ``max_retries``/``retry_delay``
        with exponential backoff and jitter, at the coarse whole-call
        granularity available here (see ``_is_transient``).

        ``request_timeout`` is the processing budget for the *entire* retry
        loop, not each individual attempt — resetting the deadline per attempt would let
        ``max_retries`` stalled attempts plus backoff block for a multiple
        of the advertised timeout (e.g. ~4x with the defaults) instead of
        the deadline actually enforced. Initialization attempts, retry
        backoff, and request processing all spend from this same budget. If
        ``initialize_timeout`` exceeds the remaining request budget, the
        outer request deadline wins. The effective initialize wait is
        ``min(initialize_timeout, remaining request budget)``; raise
        ``request_timeout`` as well as ``initialize_timeout`` for cold starts.
        """

        async def _attempt_loop() -> _T:
            attempt = 0
            while True:
                try:
                    return await make_call()
                except Exception as exc:
                    if attempt >= self.max_retries or not _is_transient(exc):
                        raise
                    delay = self.retry_delay * (2**attempt) * (0.9 + 0.2 * random.random())
                    attempt += 1
                    await asyncio.sleep(delay)

        if self.request_timeout is None:
            return await _attempt_loop()
        started = tool_clock.now() if tool_clock is not None else time.monotonic()
        try:
            return await wait_with_tool_clock(_attempt_loop(), self.request_timeout, tool_clock)
        except TimeoutError as exc:
            if getattr(exc, "claude_stream_idle", False):
                raise
            now = tool_clock.now() if tool_clock is not None else time.monotonic()
            remaining = max(0.0, self.request_timeout - (now - started))
            raise self._request_timeout_error(remaining, stderr_lines) from exc

    def _request_timeout_error(self, remaining: float, stderr_lines: deque[str] | None) -> TimeoutError:
        """Build a buffered-run request-budget failure."""
        message = (
            "Claude Code timeout: phase=request budget (initialization or processing); "
            f"configured request_timeout={self.request_timeout}s; remaining budget={remaining:.3f}s"
        )
        if stderr_lines:
            stderr_tail = "\n".join(stderr_lines)
            message += f"; CLI stderr tail:\n{stderr_tail}"
        return TimeoutError(message)

    def _capture_stderr(self, options: ClaudeSdkOptions) -> tuple[ClaudeSdkOptions, deque[str]]:
        """Attach a bounded stderr tail for buffered request timeouts."""
        stderr_lines: deque[str] = deque(maxlen=20)

        def capture_stderr(line: str) -> None:
            stderr_lines.append(line.rstrip())

        return replace(options, stderr=capture_stderr), stderr_lines

    def _scoped_gate(self, session: Any, agent_name: str) -> ApprovalGate:
        """The configured gate, with ``allow_session`` scoped per agent+Session."""
        return remembering_gate(self.approval_gate, session_approvals(session, "claude-code", agent_name))

    async def usage(self, *, timeout: float | None = None) -> Any:
        """This engine's account usage, read from Claude Code's own ``/usage``.

        A convenience over :func:`~lazybridge.engines.claude_code.usage.fetch_claude_usage`
        that reuses this engine's ``model``/``cwd`` and — when this engine was
        built with an injected test client — that same client, so a
        ``ClaudeCodeEngine(client=FakeSdk())`` in a test never reaches the real
        SDK here either. Nothing else about the engine's configuration (tools,
        approval gate, policy) applies, since ``/usage`` is a CLI meta command,
        not a turn this agent's tools or approvals could touch. See that
        function for what can fail and why the SDK's own rate-limit event is
        not used instead.
        """
        from lazybridge.engines.claude_code.usage import fetch_claude_usage

        if current_policy_context() is not None:
            raise PolicyDenied("claude-code", "The usage command has no governed launch path.")
        kwargs: dict[str, Any] = {"model": self.model, "cwd": self.cwd, "client": self._client}
        if timeout is not None:
            kwargs["timeout"] = timeout
        return await fetch_claude_usage(**kwargs)

    def _options(
        self,
        tools: list[Any],
        observe: Any,
        *,
        output_type: type = str,
        partial: bool = False,
        resume: str | None = None,
        gate: ApprovalGate | None = None,
        tool_clock: ToolClock | None = None,
    ) -> ClaudeSdkOptions:
        approval_gate = gate if gate is not None else self.approval_gate
        claude = self.config.claude
        ask_tools = claude.ask_tools
        preapprove_application_tools = claude.preapprove_application_tools and not self._direct_approval_gate
        application_tool_rule = f"mcp__{MCP_SERVER_NAME}"
        if (
            tools
            and claude.permission_mode == "auto"
            and not preapprove_application_tools
            and application_tool_rule not in ask_tools
        ):
            # An explicit ask reaches the gate before the auto classifier.
            # Carry it into compiled settings too. Their tool allowlist still applies.
            ask_tools += (application_tool_rule,)
        context = current_policy_context()
        if context is not None and context.effective_policy is not None:
            policy = context.effective_policy
            if policy.placement != "local":
                raise PolicyDenied("claude-code", "The Claude SDK requires local placement.")
            if self.cwd is not None and Path(self.cwd).resolve() != policy.folder:
                raise PolicyDenied("claude-code", "Claude cwd differs from the assigned folder.")
            return ClaudeSdkOptions(
                cwd=str(policy.folder),
                model=self.model,
                fallback_model=self.fallback_model,
                reasoning_effort=self.reasoning_effort,
                thinking=self.thinking,
                system_prompt=self.system,
                max_turns=self.max_turns,
                resume=resume,
                file_roots=(str(policy.folder), str(policy.scratch_folder)),
                include_partial_messages=partial,
                stream_idle_timeout=self.stream_idle_timeout,
                initialize_timeout=self.initialize_timeout,
                tool_clock=tool_clock,
                tool_observer=observe,
                output_format=_output_format(output_type),
                effective_policy=policy,
                ask_tools=ask_tools,
                approval_gate=approval_gate if ask_tools else None,
            )
        builtin_tools = (("Read", "Glob", "Grep") if self.file_roots else ()) + (
            ("WebSearch", "WebFetch") if self.web else ()
        )
        # Policy-granted additions (e.g. Write/Edit/Bash for a gated writer
        # agent), deduplicated while preserving order.
        for name in self.config.claude.extra_tools:
            if name not in builtin_tools:
                builtin_tools += (name,)
        return ClaudeSdkOptions(
            cwd=self.cwd,
            model=self.model,
            fallback_model=self.fallback_model,
            reasoning_effort=self.reasoning_effort,
            thinking=self.thinking,
            system_prompt=self.system,
            max_turns=self.max_turns,
            resume=resume,
            allowed_tools=self.config.claude.allowed_tools,
            preapprove_application_tools=preapprove_application_tools,
            disallowed_tools=self.config.claude.disallowed_tools,
            setting_sources=self.config.claude.setting_sources,
            auto_compact_window=self.config.claude.auto_compact_window,
            permission_mode=self.config.claude.permission_mode,
            approval_gate=approval_gate,
            builtin_tools=builtin_tools,
            file_roots=self.file_roots,
            mcp_tools=to_mcp_tools(tools, observer=observe, tool_timeout=self.tool_timeout, tool_clock=tool_clock),
            tool_observer=observe,
            include_partial_messages=partial,
            stream_idle_timeout=self.stream_idle_timeout,
            initialize_timeout=self.initialize_timeout,
            tool_clock=tool_clock,
            output_format=_output_format(output_type),
            on_session_id=self._learn_session if self._alias is not None else None,
            ask_tools=ask_tools,
        )

    async def run(
        self,
        env: Envelope[Any],
        *,
        tools: list[Any],
        output_type: type,
        memory: Any | None,
        session: Any | None,
        store: Any | None = None,
        plan_state: Any | None = None,
    ) -> Envelope[Any]:
        run_id = str(uuid.uuid4())
        started = time.monotonic()
        agent_name = resolve_agent_name(self, "agent")
        if self._alias is not None:
            self._alias.begin_run()
        if session:
            session.emit(EventType.AGENT_START, {"agent_name": agent_name, "task": env.task}, run_id=run_id)
        try:

            def observe(kind: str, payload: dict[str, Any]) -> None:
                if not session:
                    return
                event_type = {
                    "call": EventType.TOOL_CALL,
                    "result": EventType.TOOL_RESULT,
                    "error": EventType.TOOL_ERROR,
                    "timeout": EventType.TOOL_TIMEOUT,
                }[kind]
                session.emit(event_type, payload, run_id=run_id)

            attachments = self._attachments(env)
            tool_clock = ToolClock()
            async with self._session_lock():
                self._refresh_alias()
                # Prompt and options are built INSIDE the lock: both read
                # ``session_id``, and reading it before waiting would let two
                # concurrent first runs each see "no session yet" and open one.
                carries_history = (self.session_mode == "runtime" and session) or self._resuming
                prompt = self._prompt(env, None if carries_history else memory)
                options = self._options(
                    tools,
                    observe if session else None,
                    output_type=output_type,
                    resume=self._resume_id(session, agent_name),
                    gate=self._scoped_gate(session, agent_name) if self.approval_gate is not None else None,
                    tool_clock=tool_clock,
                )
                options, stderr_lines = self._capture_stderr(options)
                result = await self._call_with_retries(
                    lambda: self._client.run(prompt, options=options, attachments=attachments),
                    tool_clock,
                    stderr_lines,
                )
                if self.persist_session and result.session_id:
                    # Inside the lock too: the next queued run must see it.
                    # The SDK can return a NEW id for a resumed session, so
                    # the engine follows the chain rather than pinning the
                    # original — pinning would replay an ever-older session.
                    if not self._resuming:
                        self._tag_new_session(result.session_id)
                    self.session_id = result.session_id
                    self._resuming = True
                    if self._alias is not None:
                        self._alias.bind(result.session_id, model=self.model, effort=self.reasoning_effort)
            self._remember_session(session, agent_name, result.session_id)
            if session:
                # Mirrors LLMEngine's MODEL_RESPONSE payload shape so
                # generic consumers (Session.usage_summary(), or any
                # external cost-report script that reads event_type=
                # "model_response" the way LLMEngine populates it) see
                # this engine's usage too, not just LLMEngine's.
                session.emit(
                    EventType.MODEL_RESPONSE,
                    {
                        "agent_name": agent_name,
                        "provider": "claude-code",
                        "model": result.model or self.requested_model,
                        "requested_model": self.requested_model,
                        "model_resolved": bool(result.model),
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                        "cache_read_input_tokens": result.cache_read_input_tokens,
                        "cache_creation_input_tokens": result.cache_creation_input_tokens,
                        "cost_usd": result.cost_usd,
                    },
                    run_id=run_id,
                )
            if memory is not None:
                memory.add(env.task or "", result.text)
            out = Envelope(
                task=env.task,
                payload=result.text,
                metadata=EnvelopeMetadata(
                    model=result.model or self.requested_model,
                    requested_model=self.requested_model,
                    model_resolved=bool(result.model),
                    provider="claude-code",
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    cache_read_input_tokens=result.cache_read_input_tokens,
                    cache_creation_input_tokens=result.cache_creation_input_tokens,
                    cost_usd=result.cost_usd,
                    latency_ms=(time.monotonic() - started) * 1000,
                    run_id=run_id,
                ),
            )
        except TimeoutError as exc:
            # asyncio.wait_for cancels the in-flight SDK call; a timeout is
            # a transient condition, unlike e.g. a schema/tool error, so
            # mark it retryable for callers that inspect ErrorInfo.
            self._learn_session(getattr(exc, "session_id", None))
            out = Envelope.error_envelope(exc, retryable=True)
        except Exception as exc:
            self._learn_session(getattr(exc, "session_id", None))
            # The envelope keeps only type and message; log the traceback so an
            # unexpected failure is diagnosable from the job log.
            _logger.warning("%s run failed", agent_name, exc_info=exc)
            out = Envelope.error_envelope(exc)
        if session:
            payload = {
                "agent_name": agent_name,
                "payload": out.text(),
                "latency_ms": (time.monotonic() - started) * 1000,
            }
            if not out.ok:
                payload["error"] = out.error.message if out.error else "unknown"
            session.emit(EventType.AGENT_FINISH, payload, run_id=run_id)
        return out

    async def stream(
        self,
        env: Envelope[Any],
        *,
        tools: list[Any],
        output_type: type,
        memory: Any | None,
        session: Any | None,
    ) -> AsyncIterator[str]:
        """Stream a turn, serialised against every other turn on its session.

        Holds the same lock as ``run()`` for the whole stream — including its
        teardown: closing or cancelling the consumer closes the turn (and with
        it the SDK query) BEFORE the lock is released, so a queued successor
        never overlaps a half-closed predecessor.
        """
        # One ``async with``: the turn is built only after the lock is held,
        # and is closed (``aclose``) before the lock is released.
        async with (
            self._session_lock(),
            contextlib.aclosing(
                self._stream_unlocked(env, tools=tools, output_type=output_type, memory=memory, session=session)
            ) as turn,
        ):
            async for chunk in turn:
                yield chunk

    async def _stream_unlocked(
        self,
        env: Envelope[Any],
        *,
        tools: list[Any],
        output_type: type,
        memory: Any | None,
        session: Any | None,
    ) -> AsyncGenerator[str, None]:
        # Caller (``stream``) holds the session lock. asyncio.Lock is not
        # reentrant: never take it again in here.
        run_id = str(uuid.uuid4())
        started = time.monotonic()
        agent_name = resolve_agent_name(self, "agent")
        if session:
            session.emit(EventType.AGENT_START, {"agent_name": agent_name, "task": env.task}, run_id=run_id)
        chunks: list[str] = []
        if self._alias is not None:
            self._alias.begin_run()
        try:
            self._refresh_alias()

            def observe(kind: str, payload: dict[str, Any]) -> None:
                if session:
                    session.emit(
                        {
                            "call": EventType.TOOL_CALL,
                            "result": EventType.TOOL_RESULT,
                            "error": EventType.TOOL_ERROR,
                            "timeout": EventType.TOOL_TIMEOUT,
                        }[kind],
                        payload,
                        run_id=run_id,
                    )

            input_tokens = output_tokens = 0
            cache_read = cache_creation = 0
            cost_usd = 0.0
            resolved_model = None
            tool_clock = ToolClock()
            options = self._options(
                tools,
                observe if session else None,
                output_type=output_type,
                partial=True,
                resume=self._resume_id(session, agent_name),
                gate=self._scoped_gate(session, agent_name) if self.approval_gate is not None else None,
                tool_clock=tool_clock,
            )
            async with closing_iter(
                self._idle_guarded_stream(
                    self._client.stream(
                        self._prompt(
                            env,
                            None if ((self.session_mode == "runtime" and session) or self._resuming) else memory,
                        ),
                        options=options,
                        attachments=self._attachments(env),
                    ),
                    tool_clock,
                ),
            ) as events:
                async for event in events:
                    if event.text:
                        chunks.append(event.text)
                        yield event.text
                    if event.final:
                        if self.persist_session and event.session_id:
                            if not self._resuming:
                                self._tag_new_session(event.session_id)
                            self.session_id = event.session_id
                            self._resuming = True
                            if self._alias is not None:
                                self._alias.bind(event.session_id, model=self.model, effort=self.reasoning_effort)
                        self._remember_session(session, agent_name, event.session_id)
                        input_tokens, output_tokens = event.input_tokens, event.output_tokens
                        cache_read = event.cache_read_input_tokens
                        cache_creation = event.cache_creation_input_tokens
                        cost_usd = event.cost_usd
                        resolved_model = event.model
            text = "".join(chunks)
            if session:
                session.emit(
                    EventType.MODEL_RESPONSE,
                    {
                        "agent_name": agent_name,
                        "provider": "claude-code",
                        "model": resolved_model or self.requested_model,
                        "requested_model": self.requested_model,
                        "model_resolved": bool(resolved_model),
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "cache_read_input_tokens": cache_read,
                        "cache_creation_input_tokens": cache_creation,
                        "cost_usd": cost_usd,
                    },
                    run_id=run_id,
                )
            if memory is not None:
                memory.add(env.task or "", text)
            if session:
                session.emit(
                    EventType.AGENT_FINISH,
                    {"agent_name": agent_name, "payload": text, "latency_ms": (time.monotonic() - started) * 1000},
                    run_id=run_id,
                )
        except Exception as exc:
            self._learn_session(getattr(exc, "session_id", None))
            if session:
                session.emit(EventType.AGENT_FINISH, {"agent_name": agent_name, "error": str(exc)}, run_id=run_id)
            raise
