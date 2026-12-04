"""``CodexEngine`` — a LazyBridge engine backed by a local Codex CLI."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import random
import time
import uuid
import warnings
from collections.abc import AsyncIterator, Awaitable, Callable
from types import EllipsisType
from typing import Any, TypeVar, cast, get_origin

from lazybridge.engines._tool_clock import ToolClock, wait_with_tool_clock
from lazybridge.engines.base import resolve_agent_name
from lazybridge.engines.coding import (
    ApprovalGate,
    ApprovalRequest,
    CodexPolicy,
    CodingAgentConfig,
    ask_approval,
    loop_scoped_lock,
    remembering_gate,
    serialised_gate,
    session_approvals,
)
from lazybridge.engines.sessions import AliasBinding, SessionRegistry
from lazybridge.envelope import Envelope, EnvelopeMetadata
from lazybridge.model_tiers import translate_model
from lazybridge.policy import current_policy_context
from lazybridge.session import EventType

from .app_server import (
    _PRE_THREAD_PHASES,
    CodexAppServerClient,
    CodexTransportError,
    CodexTurnUncertain,
    acquire_codex_slot,
    codex_concurrency_slot,
    enter_codex_slot,
    is_crash_returncode,
    release_codex_slot,
)
from .dynamic_tools import definitions, dispatcher

_logger = logging.getLogger(__name__)

_T = TypeVar("_T")

#: Exception types treated as transient and worth retrying — connection /
#: process-level failures, not logical errors. Mirrors ``LLMEngine``'s
#: "429/5xx/network/timeout" retry policy at the granularity available to a
#: subprocess-backed engine: pass/fail on the whole App Server call, not
#: individual JSON-RPC round-trips.
_TRANSIENT_ERROR_TYPES: tuple[type[BaseException], ...] = (TimeoutError, ConnectionError, OSError)
#: OSError subclasses that indicate a permanent configuration problem
#: (missing/unreadable ``codex`` executable) rather than a transient
#: connection blip — must not be retried.
_NON_TRANSIENT_OS_TYPES: tuple[type[OSError], ...] = (
    FileNotFoundError,
    PermissionError,
    NotADirectoryError,
    IsADirectoryError,
)


def _ran(progress: dict[str, Any]) -> bool:
    """Did a turn actually reach the model on this call?

    ``turn_sent`` alone is not that fact: a request can be transmitted and
    then *rejected*, which leaves the thread empty. Anything else after
    transmission may have run, so it counts as history.
    """
    return bool(progress.get("turn_sent")) and not progress.get("rejected")


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, _NON_TRANSIENT_OS_TYPES):
        return False
    if isinstance(exc, CodexTransportError) and (exc.turn_sent or exc.phase not in _PRE_THREAD_PHASES):
        return False  # a thread may exist / the turn may have run: replaying could repeat its writes
    return isinstance(exc, _TRANSIENT_ERROR_TYPES)


def _raw_output_schema(output_type: Any) -> dict[str, Any] | None:
    """The plain Pydantic-derived JSON schema for ``output_type``, or ``None``.

    ``None`` for the default ``str``/``Any`` output type (nothing to
    constrain), or when ``output_type`` isn't a Pydantic-representable shape.
    Shared by both structured-output paths below — one derives a prompt
    block from it, the other a native ``outputSchema``.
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


def _native_output_schema(output_type: Any) -> dict[str, Any] | None:
    """``output_type``'s schema rewritten for Codex's native ``outputSchema``.

    ``turn/start`` accepts only an object-shaped, OpenAI-strict schema —
    ``additionalProperties: false`` on every object **and** ``required``
    listing every property (verified live: a plain Pydantic schema fails the
    turn with ``invalid_json_schema``). :func:`~lazybridge.core.structured.
    to_openai_strict_schema` does that rewrite; ``None`` comes back both when
    it can't be done (an open ``dict[str, Any]`` somewhere in the tree) and
    when the top level isn't an object (e.g. ``output=list[str]`` — every
    structured-output API in this codebase requires an object at the root).
    Either way the caller falls back to :func:`_structured_output_instructions`
    instead of sending a schema the App Server will reject.
    """
    raw = _raw_output_schema(output_type)
    if raw is None or raw.get("type") != "object":
        return None
    from lazybridge.core.structured import to_openai_strict_schema

    return to_openai_strict_schema(raw)


def _structured_output_instructions(output_type: Any) -> str | None:
    """Build a prompt block asking for JSON matching ``output_type``.

    The fallback for when :func:`_native_output_schema` returns ``None``:
    asking in the prompt keeps arbitrary ``output=`` types working (any
    shape, not just object-rooted, strict-representable ones) and merely
    falls back further to ``Agent._validate_and_retry``'s post-hoc repair
    when the model strays.

    Returns ``None`` for the default ``str``/``Any`` output type, or when the
    schema can't be derived.
    """
    schema = _raw_output_schema(output_type)
    if schema is None:
        return None
    return (
        "Respond with valid JSON only — no prose, no markdown code fences — "
        "matching exactly this JSON schema:\n"
        f"{json.dumps(schema, indent=2)}"
    )


def _config_overrides(policy: CodexPolicy) -> tuple[str, ...]:
    """Per-agent ``-c key=value`` overrides for this agent's App Server.

    One entry per policy field that maps to a Codex configuration key, so a
    setting reaches only this agent's subprocess and never the shared
    ``~/.codex/config.toml``.
    """
    if current_policy_context() is not None:
        # The transport supplies the compiled file and matching thread config.
        return ()
    overrides: list[str] = []
    if policy.web_search is not None:
        overrides.append(f'web_search="{policy.web_search}"')
    if policy.auto_compact_token_limit is not None:
        overrides.append(f"model_auto_compact_token_limit={policy.auto_compact_token_limit}")
    overrides.extend(_transport_overrides(policy.transport))
    return tuple(overrides)


#: Provider id used for the HTTP transport override (never written to the
#: user's config.toml; it exists only on this App Server's command line).
HTTP_PROVIDER_ID = "lazybridge-openai-http"
DEFAULT_HTTP_BASE_URL = "https://chatgpt.com/backend-api/codex"
API_KEY_HTTP_BASE_URL = "https://api.openai.com/v1"


def resolve_transport(requested: str | None) -> str | None:
    """``requested``, else ``LAZYBRIDGE_CODEX_TRANSPORT``, else ``None`` (Codex default)."""
    value = requested or os.environ.get("LAZYBRIDGE_CODEX_TRANSPORT", "").strip().lower() or None
    if value not in (None, "websocket", "http"):
        raise ValueError(f"Codex transport must be 'websocket' or 'http', got {value!r}")
    return value


def _transport_overrides(requested: str | None) -> tuple[str, ...]:
    if resolve_transport(requested) != "http":
        return ()
    # The default targets ChatGPT-account auth (Codex' usual login). Codex
    # decides the auth mode from its persisted credentials, which LazyBridge
    # does not read, so API-key users set the URL explicitly
    # (LAZYBRIDGE_CODEX_HTTP_BASE_URL=https://api.openai.com/v1).
    base_url = os.environ.get("LAZYBRIDGE_CODEX_HTTP_BASE_URL", "").strip() or DEFAULT_HTTP_BASE_URL
    if any(ch in base_url for ch in ('"', "\\", "\n", "\r")):
        raise ValueError("LAZYBRIDGE_CODEX_HTTP_BASE_URL must not contain quotes, backslashes or newlines")
    prefix = f"model_providers.{HTTP_PROVIDER_ID}"
    # name="OpenAI": Codex derives OpenAI-backend behaviour (headers, codex
    # backend routes) from the provider name, so the override keeps it.
    return (
        f"model_provider={HTTP_PROVIDER_ID}",
        f'{prefix}.name="OpenAI"',
        f'{prefix}.base_url="{base_url}"',
        f'{prefix}.wire_api="responses"',
        f"{prefix}.requires_openai_auth=true",
        f"{prefix}.supports_websockets=false",
    )


class CodexEngine:
    """A standard LazyBridge ``Engine`` whose model loop is Codex.

    It talks to ``codex app-server`` over JSON-RPC, starting one ephemeral,
    read-only, approval-free thread per run, and reuses the local Codex
    login: no API key is read, copied, or stored. LazyBridge keeps owning
    memory and tools — the engine exposes the current tool list as App Server
    *dynamic tools* and dispatches every call back to ``Tool.run()``.

    Time spent inside your own application tools, e.g. sub-agents, does not
    count toward ``request_timeout`` or ``stream_idle_timeout``. Overlapping
    tool calls pause the request budget once; the idle window restarts after
    the last tool finishes. Native Codex tools still count as runtime time.

    **Durable threads.** Pass ``persist_thread=True`` and the thread survives
    the subprocess; :attr:`thread_id` then holds a handle that a *later
    process* can resume (``CodexEngine(thread_id=...)``), so Codex keeps its
    own transcript — the files it read, the reasoning it did — instead of
    being re-primed from scratch on every call. That is the mode that makes a
    follow-up question cheap.

    It also moves where the conversation lives, so the engine changes three
    things when resuming:

    * **one memory authority** — LazyBridge ``Memory`` is no longer prepended
      to the prompt (Codex has the history); Memory keeps recording for the
      application's own audit/recovery use;
    * **no blind retry** — a turn that fails *after* the server accepted it is
      raised as ``CodexTurnUncertain`` rather than replayed, because a durable
      turn may already be committed, tool side effects included;
    * **serialised per thread** — concurrent runs against one thread id are
      queued in-process. Nothing can stop a *different* process resuming the
      same thread concurrently; don't share a thread id across processes.

    **Session aliases.** ``session_alias="review"`` names the durable thread:
    the engine resumes whatever thread that alias is bound to (for this
    ``cwd``) in the :class:`~lazybridge.engines.sessions.SessionRegistry`,
    opens a fresh durable thread if the alias is new, and (re)binds the alias
    to the thread id after every turn — failed and timed-out turns included,
    since an interrupted thread is exactly what one wants to resume. An
    explicit ``thread_id`` wins over the registry and the alias is re-pointed
    at it. An alias implies ``persist_thread``. Without ``session_alias``
    nothing about the thread handling changes.

    **Crash retry.** ``retry_crashed_turns=N`` (default 0) replays a turn on a
    fresh App Server when the child *crashed* (Windows 0xC0000409 / 0xC0000005 /
    0xC00000FD, or death by signal; a clean error exit is never retried) after
    the turn was sent but before any agent output or tool call was observed.
    The prompt echo (``userMessage``) and reasoning do not count as output.
    Residual window: a crash between Codex starting a side effect and its
    notification reaching our reader is invisible to that check. Retry is
    therefore limited to ``sandbox="read-only"``, no application tools and
    ``approval_policy="never"``, where Codex has nothing to write or call.

    **Native review.** ``review_target={"type": "baseBranch", "branch": "main"}``
    (or ``{"type": "uncommittedChanges"}`` / ``{"type": "commit", "sha": ...}``)
    runs Codex' own review harness instead of a prompted turn: it returns
    severity-tagged findings with file:line, and the agent's prompt is **not
    sent** — the protocol has no slot for one, so the review cannot be steered.
    Combine it with ``persist_thread=True`` and the review lands in the thread,
    so an ordinary follow-up turn can then ask about it.

    See :doc:`/guides/full/codex-engine` for setup and the verified/unwired
    protocol surface.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        cwd: str | None = None,
        system: str | None = None,
        reasoning_effort: str | None = None,
        request_timeout: float | None = 120.0,
        stream_idle_timeout: float | None = 90.0,
        max_retries: int = 3,
        retry_crashed_turns: int = 0,
        retry_delay: float = 1.0,
        tool_timeout: float | None = None,
        config: CodingAgentConfig | None = None,
        approval_gate: ApprovalGate | None = None,
        client: CodexAppServerClient | None = None,
        thread_id: str | None = None,
        persist_thread: bool = False,
        review_target: dict[str, Any] | None = None,
        thread_source: str | None = "lazybridge",
        session_alias: str | None = None,
        session_registry: SessionRegistry | None = None,
        _expected_alias_thread: str | EllipsisType | None = Ellipsis,
    ) -> None:
        # A Claude alias/id ("sonnet", "claude-opus-5-5") is translated to the
        # tier-equivalent OpenAI model; Codex rejects the Claude namespace.
        self.requested_model = model
        self.model, self.cwd, self.system = translate_model(model, "codex"), cwd, system
        #: Caller-chosen durable name for this engine's thread — see the class
        #: docstring. ``None`` (the default) leaves thread handling untouched.
        self.session_alias = session_alias
        self._alias: AliasBinding | None = None
        self._expected_alias_thread = _expected_alias_thread
        if session_alias is not None:
            self._alias = AliasBinding("codex", session_alias, cwd, session_registry)
            # An explicit id wins; otherwise adopt whatever the alias is bound to.
            if thread_id is None:
                thread_id = self._alias.known_id()
            persist_thread = True
        #: Thread to resume, and after each run the thread the run used —
        #: durable only when ``persist_thread`` (resuming implies it).
        self.thread_id = thread_id
        self.persist_thread = persist_thread or thread_id is not None
        #: True while a run is resuming an existing thread, as opposed to
        #: creating the first one: only then does Codex already hold history.
        self._resuming = thread_id is not None
        #: When set, every run of this engine is a native ``review/start``
        #: against this target instead of a prompted turn — see ``run()``.
        self.review_target = review_target
        #: Sent as ``ThreadStartParams.threadSource`` on every NEW thread this
        #: engine creates (never on resume — see ``app_server.py``). Lands on
        #: disk as ``session_meta.payload.thread_source`` (verified live) —
        #: NOT the same field as ``session_meta.payload.source``, which is
        #: something else and unaffected by this. Every LazyBridge thread is
        #: already identifiable without this, via ``session_meta.payload
        #: .originator == "lazybridge"`` (unconditional, from the
        #: ``initialize`` call — see ``app_server.py``); this field adds a
        #: second, caller-chosen label on top, e.g. to tell two different
        #: LazyBridge-based applications' threads apart. Pass ``None`` to
        #: omit it.
        self.thread_source = thread_source
        #: Free-form per-model effort string (``"low"``/``"medium"``/``"high"``
        #: on current models); the App Server advertises each model's accepted
        #: values through ``model/list``, so it is passed through unvalidated.
        self.reasoning_effort = reasoning_effort
        if request_timeout is not None and request_timeout <= 0:
            raise ValueError(f"request_timeout must be > 0 or None, got {request_timeout!r}")
        self.request_timeout = request_timeout
        if stream_idle_timeout is not None and stream_idle_timeout <= 0:
            raise ValueError(f"stream_idle_timeout must be > 0 or None, got {stream_idle_timeout!r}")
        self.stream_idle_timeout = stream_idle_timeout
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries!r}")
        self.max_retries = max_retries
        if retry_crashed_turns < 0:
            raise ValueError(f"retry_crashed_turns must be >= 0, got {retry_crashed_turns!r}")
        self.retry_crashed_turns = retry_crashed_turns
        if retry_delay <= 0:
            raise ValueError(f"retry_delay must be > 0, got {retry_delay!r}")
        self.retry_delay = retry_delay
        if tool_timeout is not None and tool_timeout <= 0:
            raise ValueError(f"tool_timeout must be > 0 or None, got {tool_timeout!r}")
        self.tool_timeout = tool_timeout
        self.config = config or CodingAgentConfig()
        configured_gate = self.config.approval_gate
        if approval_gate is not None and configured_gate is not None and approval_gate is not configured_gate:
            raise ValueError("approval_gate conflicts with CodingAgentConfig.approval_gate")
        self._direct_approval_gate = approval_gate is not None
        self.approval_gate = approval_gate if approval_gate is not None else configured_gate
        self._client = client or CodexAppServerClient()

    async def _emit_prerelease_warning(self, session: Any, run_id: str) -> None:
        """Probe the selected binary and mirror its one-time warning to the event log."""
        if not isinstance(self._client, CodexAppServerClient):
            return
        warning = await asyncio.to_thread(self._client.prerelease_warning)
        if warning is not None and session:
            session.emit(EventType.CODEX_BINARY_WARNING, warning, run_id=run_id)

    async def _retry_crashed_turn(
        self,
        make_call: Callable[[], Awaitable[_T]],
        progress: dict[str, Any],
        tools: list[Any],
        session: Any,
        run_id: str,
    ) -> _T:
        """Replay only side-effect-free crashes whose turn produced nothing."""
        attempt = 0
        while True:
            try:
                return await make_call()
            except CodexTransportError as exc:
                safe = (
                    attempt < self.retry_crashed_turns
                    and current_policy_context() is None
                    and exc.turn_sent
                    and is_crash_returncode(exc.returncode)
                    and not progress.get("output_item_observed")
                    and not progress.get("tool_call_observed")
                    and self.config.codex.sandbox == "read-only"
                    and self.config.codex.approval_policy == "never"
                    and not tools
                )
                if not safe:
                    raise
                attempt += 1
                payload = {
                    "reason": "Codex App Server crashed before producing output",
                    "returncode": exc.returncode,
                    "attempt": attempt,
                }
                if session:
                    session.emit(EventType.CODEX_TURN_RETRY, payload, run_id=run_id)
                _logger.warning(
                    "retrying crashed Codex turn (attempt %s/%s, returncode=%s)",
                    attempt,
                    self.retry_crashed_turns,
                    exc.returncode,
                )
                # Do not let state from the dead subprocess make the fresh
                # attempt appear to have emitted an item before it starts.
                for key in (
                    "thread_id",
                    "turn_sent",
                    "turn_done",
                    "rejected",
                    "output_item_observed",
                    "tool_call_observed",
                    "client_waits",
                ):
                    progress.pop(key, None)

    def _client_kwargs(
        self,
        env: Envelope[Any],
        tools: list[Any],
        output_type: type,
        memory: Any | None,
        observe: Any,
        gate: ApprovalGate,
        attachments: list[dict[str, Any]],
        progress: dict[str, Any],
        on_text: Callable[[str], Awaitable[None]] | None = None,
        tool_clock: ToolClock | None = None,
    ) -> dict[str, Any]:
        """The one description of a client call, shared by ``run``/``stream``.

        They had a verbatim copy each, and that duplicate is exactly where the
        durable-thread handling drifted apart — the streaming path silently
        missed the handle write-back and the timeout classification.
        """
        output_schema = _native_output_schema(output_type)
        if current_policy_context() is not None:
            tools = [tool for tool in tools if tool.granted_by_active_policy()]
        progress["on_auto_approval_review"] = lambda payload: observe("auto_approval_review", payload)
        kwargs: dict[str, Any] = {
            "prompt": self._prompt(env, memory, output_type, output_schema),
            "model": self.model,
            "cwd": self.cwd,
            "dynamic_tools": definitions(tools),
            "on_tool_call": self._tool_dispatcher(tools, observe, gate, tool_clock),
            "attachments": attachments,
            "output_schema": output_schema,
            "effort": self.reasoning_effort,
            "developer_instructions": self.system,
            "sandbox": self.config.codex.sandbox,
            "writable_roots": (
                list(self.config.codex.writable_roots) if self.config.codex.writable_roots is not None else None
            ),
            "approval_policy": self.config.codex.approval_policy,
            "config_overrides": _config_overrides(self.config.codex),
            "approval_gate": gate,
            "thread_id": self.thread_id,
            "ephemeral": not self.persist_thread,
            "review_target": self.review_target,
            "progress": progress,
            "thread_source": self.thread_source,
        }
        if self.config.codex.approvals_reviewer == "auto_review":
            kwargs["approvals_reviewer"] = self.config.codex.approvals_reviewer
        if on_text is not None:
            kwargs["on_text"] = on_text
        return kwargs

    def _absorb(self, thread_id: str | None, *, has_history: bool = True) -> None:
        """Keep a durable thread's handle, whatever the run's outcome.

        Called on success *and* on every failure path, cancellation included:
        an interrupted turn is precisely the case where the id matters, since
        resuming and inspecting the thread is the documented recovery.

        ``has_history`` is separate because the two facts are separate. A
        thread whose first turn was *rejected* exists but is empty: keeping its
        id is right, while marking it as carrying history is not — the next
        call would then withhold Memory from a model that has never seen any.
        """
        if self.persist_thread and thread_id:
            self.thread_id = thread_id
            if has_history:
                self._resuming = True
            if self._alias is not None:
                self._alias.bind(thread_id, model=self.model, effort=self.reasoning_effort)

    def _refresh_alias(self) -> None:
        """Adopt an id another engine bound to our alias since construction.

        Only while this engine has no thread yet: an engine that already holds
        one (adopted, explicit or created) keeps it. Called inside the thread
        lock so a queued first run sees the id the run ahead of it created.
        """
        if self._alias is None:
            return
        if self._expected_alias_thread is not Ellipsis:
            expected = self._expected_alias_thread
            if self.thread_id != expected or self._alias.known_id() != expected:
                raise ValueError("The approved Codex session alias changed. Request approval for its current thread.")
        elif not self.thread_id:
            known = self._alias.known_id()
            if known:
                self.thread_id = known
                self._resuming = True

    def _durable_timeout(self, progress: dict[str, Any], exc: BaseException) -> BaseException:
        """Classify a timeout: retryable, or an accepted turn of unknown fate.

        ``asyncio.wait_for`` cancels the client with ``CancelledError``, a
        BaseException that unwinds past the client's own uncertainty handling —
        so this is the last place that can tell the two apart, and it does it
        from what the client managed to report before being cut off.
        """
        if not progress.get("turn_sent") or (not self.persist_thread and current_policy_context() is None):
            return exc  # nothing was sent, or nothing durable: a clean retry
        thread = progress.get("thread_id") or self.thread_id or ""
        recovery = (
            "Resume and inspect it before retrying."
            if self.persist_thread
            else "Inspect the workspace before retrying."
        )
        return CodexTurnUncertain(
            f"Turn timed out on thread {thread or '(unknown)'}. Its outcome is unknown. {recovery}",
            thread_id=thread,
            turn_id=None,
        )

    @contextlib.asynccontextmanager
    async def _thread_lock(self) -> Any:
        """Serialise runs that target the same durable thread.

        A thread is a single transcript: two turns appended to it at once
        interleave, and the App Server may reject the second outright. Fresh
        ephemeral threads share nothing, so they stay fully parallel.

        A persistent engine takes its locks in ONE fixed order: its own first
        (so its runs queue even before a thread id exists — two concurrent
        first runs would otherwise open two threads and race to store the id),
        then, for an aliased engine, the alias lock (so two *different*
        engines on a still-unknown alias queue behind whichever creates the
        thread instead of opening one each), then the id's lock (so a
        *different* engine resuming the same thread queues too). Taking only
        the last would leave a hole: a run that starts after the id is stored
        keys straight onto an uncontended shared lock while the run that
        created it is still going.

        All are scoped to the running event loop — see ``loop_scoped_lock``.
        """
        if not self.persist_thread:
            yield
            return
        async with loop_scoped_lock(f"codex-engine:{id(self)}"):
            if self._alias is None:
                async with self._id_lock():
                    yield
                return
            alias = self._alias
            async with loop_scoped_lock(f"codex-alias:{alias.kind}:{alias.scope}:{alias.alias}"):
                # Inside the alias lock a queued first run sees the id the run
                # ahead of it created, and keys the id lock on it.
                self._refresh_alias()
                async with self._id_lock():
                    yield

    @contextlib.asynccontextmanager
    async def _id_lock(self) -> Any:
        """The shared lock of this engine's thread id, once it has one."""
        if not self.thread_id:
            yield
            return
        async with loop_scoped_lock(f"codex-thread:{self.thread_id}"):
            yield

    def _scoped_gate(self, session: Any, agent_name: str) -> ApprovalGate:
        """The configured gate, with ``allow_session`` scoped per agent+Session."""
        # Serialised: server approvals and gated dynamic-tool approvals share
        # this one gate and may be asked concurrently.
        return serialised_gate(remembering_gate(self.approval_gate, session_approvals(session, "codex", agent_name)))

    def _tool_dispatcher(
        self, tools: list[Any], observe: Any, gate: ApprovalGate, tool_clock: ToolClock | None = None
    ) -> Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]:
        dispatch = dispatcher(tools, observe, tool_timeout=self.tool_timeout, tool_clock=tool_clock)
        if self.config.codex.preapprove_dynamic_tools and not self._direct_approval_gate:
            return dispatch

        async def gated(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
            # ``gate`` already answers from the agent's session cache when the
            # tool was approved with ``allow_session`` on an earlier run.
            decision = await ask_approval(
                gate,
                ApprovalRequest(
                    provider="codex",
                    kind="tool",
                    name=tool,
                    arguments=arguments,
                    cwd=self.cwd,
                ),
            )
            if decision.action not in {"allow", "allow_session"}:
                return {
                    "success": False,
                    "contentItems": [
                        {
                            "type": "inputText",
                            "text": decision.message or "Tool call denied by approval gate",
                        }
                    ],
                }
            return cast("dict[str, Any]", await dispatch(tool, arguments))

        return gated

    async def _call_with_retries(
        self, make_call: Callable[[], Awaitable[_T]], tool_clock: ToolClock | None = None
    ) -> _T:
        """Run ``make_call()`` under ``request_timeout``, retrying transient failures.

        ``make_call`` is a thunk, not a bare coroutine, because each retry
        needs a fresh coroutine (and, here, a fresh ``codex app-server``
        subprocess — ``CodexAppServerClient.run`` spawns/tears one down per
        call, so a retry is naturally a clean restart).

        ``request_timeout`` bounds the *entire* retry loop, not each
        individual attempt — resetting the deadline per attempt would let
        ``max_retries`` stalled attempts plus backoff block for a multiple of
        the advertised timeout (e.g. ~4x with the defaults) instead of the
        deadline actually enforced.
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
        return await wait_with_tool_clock(_attempt_loop(), self.request_timeout, tool_clock)

    async def _run_with_idle_timeout(
        self, call: Callable[[], Awaitable[_T]], progress: dict[str, Any], tool_clock: ToolClock | None = None
    ) -> _T:
        if self.stream_idle_timeout is None:
            return await self._call_with_retries(call, tool_clock)

        activity = asyncio.Event()
        progress["on_activity"] = activity.set

        async def watch() -> None:
            # The transport signals once the turn is sent; startup is governed
            # by request_timeout, not the per-turn idle clock.
            await activity.wait()
            while True:
                activity.clear()
                try:
                    await wait_with_tool_clock(activity.wait(), self.stream_idle_timeout, tool_clock, idle=True)
                except TimeoutError as exc:
                    # The server is waiting on us (tool call or approval gate),
                    # not stalled: those waits are bounded by tool_timeout and
                    # the gate, so the idle clock does not run during them.
                    if progress.get("client_waits", 0) > 0:
                        continue
                    # The turn already has its outcome and only teardown is
                    # left: report that outcome, not a spurious idle timeout.
                    if progress.get("turn_done"):
                        continue
                    raise TimeoutError(
                        f"Codex turn went idle for {self.stream_idle_timeout}s without an event "
                        "(set CodexEngine(stream_idle_timeout=...) to a higher value if needed)."
                    ) from exc

        task = asyncio.create_task(self._call_with_retries(call, tool_clock))
        watcher = asyncio.create_task(watch())
        try:
            done, _ = await asyncio.wait((task, watcher), return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                return await task
            error = watcher.exception()
            raise error if error is not None else RuntimeError("idle watcher returned unexpectedly")
        finally:
            for pending in (task, watcher):
                if not pending.done():
                    pending.cancel()
            await asyncio.gather(task, watcher, return_exceptions=True)
            progress.pop("on_activity", None)

    def _attachments(self, env: Envelope[Any]) -> list[dict[str, Any]]:
        """Convert ``Envelope.images`` into App Server ``UserInput`` items.

        ``ImageContent`` carries either a ``url`` or ``base64_data``; the App
        Server's ``image`` variant takes a URL, and a ``data:`` URL is
        accepted for inline bytes (both verified live).

        ``Envelope.audio`` is *not* forwarded: the protocol has ``audio`` /
        ``localAudio`` variants and accepts them without error, but the model
        then reports it cannot access the attachment (verified live with
        both), so sending it would cost tokens for nothing.
        """
        items: list[dict[str, Any]] = []
        for image in env.images or []:
            url = getattr(image, "url", None)
            data = getattr(image, "base64_data", None)
            if url:
                items.append({"type": "image", "url": url})
            elif data:
                media_type = getattr(image, "media_type", None) or "image/png"
                items.append({"type": "image", "url": f"data:{media_type};base64,{data}"})
            else:
                warnings.warn(
                    f"{type(self).__name__}: image attachment carries neither url nor "
                    "base64_data — dropped from this run.",
                    UserWarning,
                    stacklevel=4,
                )
        if env.audio is not None:
            warnings.warn(
                f"{type(self).__name__} does not forward Envelope.audio to Codex: the App "
                "Server accepts audio input but the model cannot access it (verified live) "
                "— attachment dropped from this run.",
                UserWarning,
                stacklevel=4,
            )
        return items

    def _prompt(
        self,
        env: Envelope[Any],
        memory: Any | None,
        output_type: type = str,
        native_output_schema: dict[str, Any] | None = None,
    ) -> str:
        # On a resumed thread Codex' own transcript already holds the history:
        # prepending LazyBridge's Memory would re-state past user and assistant
        # turns as if they were new, giving the model two chronologies of the
        # same conversation. One authority per thread — see the class docstring.
        history = str(memory.text()) if memory is not None and not self._resuming else ""
        # Only when there's no native schema for this turn: it already
        # constrains the answer server-side, so priming the prompt too would
        # just repeat the same shape as prose the model has to read twice.
        structured_instructions = (
            "" if native_output_schema is not None else (_structured_output_instructions(output_type) or "")
        )
        parts = [
            f"LazyBridge conversation context:\n{history}" if history else "",
            env.context,
            env.task or env.text(),
            structured_instructions,
        ]
        return "\n\n".join(part for part in parts if part)

    def _emit_model_response(self, session: Any, agent_name: str, result: Any, run_id: str) -> None:
        # Mirrors LLMEngine's MODEL_RESPONSE payload shape so generic
        # consumers (Session.usage_summary(), or any external cost-report
        # script reading event_type="model_response") see this engine's usage
        # too. ``cost_usd`` is structurally 0.0 here — see CodexRunResult.
        session.emit(
            EventType.MODEL_RESPONSE,
            {
                "agent_name": agent_name,
                "provider": "codex",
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

    def _observer(self, session: Any, run_id: str) -> Callable[[str, dict[str, Any]], None]:
        def observe(kind: str, payload: dict[str, Any]) -> None:
            if session:
                session.emit(
                    {
                        "call": EventType.TOOL_CALL,
                        "result": EventType.TOOL_RESULT,
                        "error": EventType.TOOL_ERROR,
                        "timeout": EventType.TOOL_TIMEOUT,
                        "auto_approval_review": EventType.CODEX_AUTO_APPROVAL_REVIEW,
                    }[kind],
                    payload,
                    run_id=run_id,
                )

        return observe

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
        run_id, started = str(uuid.uuid4()), time.monotonic()
        agent_name = resolve_agent_name(self, "agent")
        if self._alias is not None:
            self._alias.begin_run()
        if session:
            session.emit(EventType.AGENT_START, {"agent_name": agent_name, "task": env.task}, run_id=run_id)
        out: Envelope[Any]
        progress: dict[str, Any] = {}
        tool_clock = ToolClock()
        try:
            await self._emit_prerelease_warning(session, run_id)
            observe = self._observer(session, run_id)
            gate = self._scoped_gate(session, agent_name)
            attachments = self._attachments(env)
            async with self._thread_lock():
                self._refresh_alias()
                raw_call = lambda: self._client.run(  # noqa: E731 - a thunk, one per retry
                    **self._client_kwargs(
                        env, tools, output_type, memory, observe, gate, attachments, progress, tool_clock=tool_clock
                    )
                )
                call = lambda: self._retry_crashed_turn(  # noqa: E731
                    raw_call, progress, tools, session, run_id
                )
                # Take the Codex slot before the request/idle clocks start, so
                # queueing behind other Codex turns never consumes this turn's
                # timeout budget (the client re-enters the held slot for free).
                async with codex_concurrency_slot():
                    result = await self._run_with_idle_timeout(call, progress, tool_clock)
                self._absorb(result.thread_id)
            if session:
                self._emit_model_response(session, agent_name, result, run_id)
            if memory is not None:
                memory.add(env.task or "", result.text)
            out = Envelope(
                task=env.task,
                payload=result.text,
                metadata=EnvelopeMetadata(
                    model=result.model or self.requested_model,
                    requested_model=self.requested_model,
                    model_resolved=bool(result.model),
                    provider="codex",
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
            # asyncio.wait_for cancels the in-flight client.run() call, and
            # CodexAppServerClient's own finally block terminates the
            # subprocess. Whether that is a clean retry or an accepted turn of
            # unknown fate depends on how far the call got — which is what
            # ``progress`` records, since the cancellation unwinds past the
            # client's own handling.
            failure = self._durable_timeout(progress, exc)
            out = Envelope.error_envelope(failure, retryable=failure is exc)
        except CodexTurnUncertain as exc:
            # Keep the handle even though the run failed: inspecting the thread
            # IS the documented recovery path, and on a first durable run this
            # is the only place the id is ever seen.
            self._absorb(exc.thread_id or progress.get("thread_id"))
            out = Envelope.error_envelope(exc)
        except Exception as exc:
            # The envelope keeps only type and message; log the traceback so an
            # unexpected failure is diagnosable from the job log.
            _logger.warning("%s run failed", agent_name, exc_info=exc)
            out = Envelope.error_envelope(exc)
        finally:
            # Every exit, including an *external* cancellation — which is a
            # BaseException and reaches none of the handlers above, yet can
            # still leave a durable thread behind.
            self._absorb(progress.get("thread_id"), has_history=_ran(progress))
        if session:
            payload: dict[str, Any] = {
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
        """Stream text deltas from the Codex App Server run.

        Bridges the App Server's ``item/agentMessage/delta`` push events
        (synchronously awaited in ``CodexAppServerClient.run``) into a bounded
        ``asyncio.Queue`` so a slow consumer applies backpressure all the way
        to the reader, matching ``LLMEngine.stream`` / ``ClaudeCodeEngine.stream``.
        """
        run_id, started = str(uuid.uuid4()), time.monotonic()
        agent_name = resolve_agent_name(self, "agent")
        if self._alias is not None:
            self._alias.begin_run()
        if session:
            session.emit(EventType.AGENT_START, {"agent_name": agent_name, "task": env.task}, run_id=run_id)

        await self._emit_prerelease_warning(session, run_id)

        sink: asyncio.Queue[str | None] = asyncio.Queue(maxsize=64)
        streamed = False

        async def on_text(chunk: str) -> None:
            nonlocal streamed
            streamed = True
            await sink.put(chunk)

        progress: dict[str, Any] = {}
        tool_clock = ToolClock()

        async def _run_loop() -> None:
            # Bind the stream's slot to the producer task only: Codex work the
            # consumer starts between chunks must not ride on it.
            enter_codex_slot(slot)
            try:
                observe = self._observer(session, run_id)
                gate = self._scoped_gate(session, agent_name)
                # Same serialisation as run(): a streamed turn appends to the
                # same transcript, so it cannot be exempt from the per-thread
                # lock without letting two turns interleave.
                async with self._thread_lock():
                    self._refresh_alias()
                    try:
                        raw_call = lambda: self._client.run(  # noqa: E731
                            **self._client_kwargs(
                                env,
                                tools,
                                output_type,
                                memory,
                                observe,
                                gate,
                                self._attachments(env),
                                progress,
                                on_text=on_text,
                                tool_clock=tool_clock,
                            )
                        )
                        result = await self._retry_crashed_turn(raw_call, progress, tools, session, run_id)
                        self._absorb(result.thread_id)
                    finally:
                        # Still INSIDE the lock: this task is cancelled when the
                        # consumer walks away, and the stream's own bookkeeping
                        # below only runs after a further await — by then a
                        # queued turn on the same thread/alias may already have
                        # taken the lock, found no id and opened a second thread.
                        self._absorb(progress.get("thread_id"), has_history=_ran(progress))
                if not streamed and result.text:
                    # A native review streams no deltas at all (measured), so a
                    # streaming caller would otherwise get an empty result while
                    # the findings sat in ``result.text``. Deliver them as one
                    # chunk rather than nothing.
                    await sink.put(result.text)
                if session:
                    self._emit_model_response(session, agent_name, result, run_id)
                if memory is not None:
                    memory.add(env.task or "", result.text)
            except asyncio.CancelledError:
                raise
            except BaseException:
                # Deliberately broader than ``Exception``: whatever ends this
                # task — including KeyboardInterrupt/SystemExit — the consumer
                # is parked on ``sink.get()`` and would wait out the whole
                # stream_idle_timeout before noticing. The sentinel wakes it so
                # the error surfaces immediately, and the exception is
                # re-raised untouched on the next line.
                await sink.put(None)
                raise
            else:
                await sink.put(None)  # sentinel — loop done
            finally:
                # The producer owns the slot: free it as soon as the turn is over,
                # not when the consumer next resumes (it may be awaiting other
                # Codex work). release_codex_slot is idempotent.
                release_codex_slot(slot)

        # Take the Codex slot before the consumer's idle clock starts; the
        # producer task inherits it and the client reuses it.
        slot = await acquire_codex_slot()
        task = asyncio.create_task(_run_loop())
        cancelled_by_us = False
        error: BaseException | None = None
        try:
            while True:
                get_call = sink.get()
                token = (
                    await wait_with_tool_clock(get_call, self.stream_idle_timeout, tool_clock, idle=True)
                    if self.stream_idle_timeout is not None
                    else await get_call
                )
                if token is None:
                    break
                yield token
        except TimeoutError as exc:
            idle = TimeoutError(
                f"Codex stream went idle for {self.stream_idle_timeout}s without delivering a "
                "chunk (set CodexEngine(stream_idle_timeout=...) to a higher value if streams "
                "legitimately pause that long)."
            )
            idle.__cause__ = exc
            # Same classification as run(): cancelling the loop below cancels a
            # turn that may already have been accepted on a durable thread.
            error = self._durable_timeout(progress, idle)
        finally:
            if not task.done():
                task.cancel()
                cancelled_by_us = True
            try:
                await task
            except asyncio.CancelledError:
                if not cancelled_by_us:
                    raise
            except CodexTurnUncertain as exc:
                # The handle is the recovery path; a streamed run must not lose
                # it just because it failed on the other side of a queue.
                self._absorb(exc.thread_id or progress.get("thread_id"))
                if error is None:
                    error = exc
            except Exception as exc:
                if error is None:
                    error = exc
            finally:
                # The producer is done (or cancelled): give the Codex slot back.
                release_codex_slot(slot)
            # Also covers the consumer walking away mid-stream: the generator
            # is closed, the worker cancelled, and the turn it started may
            # already be committed to a durable thread.
            self._absorb(progress.get("thread_id"), has_history=_ran(progress))
            if session:
                finish_payload: dict[str, Any] = {
                    "agent_name": agent_name,
                    "cancelled": cancelled_by_us,
                    "latency_ms": (time.monotonic() - started) * 1000,
                }
                if error is not None:
                    finish_payload["error"] = str(error)
                session.emit(EventType.AGENT_FINISH, finish_payload, run_id=run_id)
            if error is not None:
                raise error
