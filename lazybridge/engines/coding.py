"""Shared permission and approval configuration for coding engines.

The provider runtimes keep enforcing their native sandbox and permission
models.  This module supplies one application-facing approval contract so a
CLI, web UI, queue, or chat integration can answer requests from either
Claude Code or Codex without provider-specific branching.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

ApprovalAction = Literal["allow", "allow_session", "deny", "cancel"]


@dataclass(frozen=True)
class ApprovalRequest:
    """A normalized request emitted before a coding agent performs an action."""

    provider: Literal["claude-code", "codex", "llm"]
    kind: Literal["tool", "command", "file_change", "permissions", "user_input"]
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    reason: str | None = None
    cwd: str | None = None
    thread_id: str | None = None
    turn_id: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)
    #: Additional prompt details. Approval rules use arguments and raw.
    display_arguments: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ApprovalDecision:
    """Provider-neutral approval result returned by an :class:`ApprovalGate`."""

    action: ApprovalAction
    message: str = ""
    # Used by Codex's request_permissions tool.  A gate may grant a subset of
    # the requested permissions instead of accepting the complete request.
    permissions: Mapping[str, Any] | None = None

    @classmethod
    def allow(cls) -> ApprovalDecision:
        return cls("allow")

    @classmethod
    def allow_for_session(cls) -> ApprovalDecision:
        return cls("allow_session")

    @classmethod
    def deny(cls, message: str = "Action denied by approval gate") -> ApprovalDecision:
        return cls("deny", message)

    @classmethod
    def cancel(cls, message: str = "Action cancelled by approval gate") -> ApprovalDecision:
        return cls("cancel", message)


class ApprovalGate(Protocol):
    """Interface implemented by approval UIs and policy services."""

    def __call__(self, request: ApprovalRequest) -> ApprovalDecision | Awaitable[ApprovalDecision]: ...


ApprovalCallback = Callable[[ApprovalRequest], ApprovalDecision | Awaitable[ApprovalDecision]]


async def ask_approval(gate: ApprovalGate | None, request: ApprovalRequest) -> ApprovalDecision:
    """Invoke ``gate`` and fail closed when no gate is configured."""

    if gate is None:
        return ApprovalDecision.deny("No approval gate is configured")
    result = gate(request)
    if inspect.isawaitable(result):
        result = await result
    if not isinstance(result, ApprovalDecision):
        raise TypeError(f"approval gate must return ApprovalDecision, got {type(result).__name__}")
    return result


def serialised_gate(gate: ApprovalGate | None) -> ApprovalGate:
    """Wrap ``gate`` so that prompts on it are decided one at a time.

    Concurrent requests (a server approval and a gated dynamic tool, two tools
    in flight) must not reach an interactive gate together, or one request's
    answer could be handed to the other. One lock per wrapper, created on the
    first call so it binds to the loop that actually uses it.
    """
    lock: asyncio.Lock | None = None

    async def serialised(request: ApprovalRequest) -> ApprovalDecision:
        nonlocal lock
        if lock is None:
            lock = asyncio.Lock()
        async with lock:
            return await ask_approval(gate, request)

    return serialised


#: Per-event-loop lock registries. An ``asyncio.Lock`` binds to the loop that
#: first waits on it and raises ``RuntimeError: bound to a different event
#: loop`` anywhere else — and every synchronous ``Agent.__call__`` runs on a
#: *fresh* loop, so a process-wide lock cache would break on the second such
#: call. A weak key cannot be used: the lock references its loop, so the key
#: would never die. Closed loops are pruned on each lookup instead.
_LOOP_LOCKS: dict[Any, dict[str, asyncio.Lock]] = {}


def loop_scoped_lock(key: str) -> asyncio.Lock:
    """A lock shared by everything using ``key`` **on the running loop**.

    Serialisation across loops (or processes) is not offered and cannot be:
    two event loops are two independent schedulers. Callers that need it must
    coordinate outside the process.
    """
    loop = asyncio.get_running_loop()
    for stale in [lp for lp in _LOOP_LOCKS if lp is not loop and lp.is_closed()]:
        del _LOOP_LOCKS[stale]
    return _LOOP_LOCKS.setdefault(loop, {}).setdefault(key, asyncio.Lock())


@contextlib.asynccontextmanager
async def closing_iter(iterator: AsyncIterator[Any]) -> AsyncIterator[AsyncIterator[Any]]:
    """Yield ``iterator`` and ``aclose()`` it on exit, when it can be closed.

    ``async for`` over an async generator does NOT close it when the loop is
    left early (``break``, an exception, the consumer being closed or
    cancelled): the generator is only finalised later, by the garbage
    collector. For a turn that holds a per-session lock that is too late — the
    lock would be released while the provider query is still being torn down.
    Closing explicitly makes teardown complete inside the locked region.
    Plain iterators without ``aclose`` are left alone.
    """
    try:
        yield iterator
    finally:
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            await aclose()


#: Attribute used to park approval caches on a LazyBridge ``Session``.
_APPROVALS_SLOT = "_lazybridge_tool_approvals"


def session_approvals(session: Any, provider: str, agent_name: str) -> set[tuple[str, str]]:
    """Return the ``allow_session`` cache for one agent inside one Session.

    ``allow_session`` has to mean *session*, not *turn*: the cache is keyed by
    ``(provider, agent_name)`` and parked on the ``Session`` object, so a
    grant survives across runs of that agent while a second agent sharing the
    same engine instance — engines are shared freely, which is why
    ``resolve_agent_name`` exists — still gets asked separately.

    Without a ``Session`` there is nowhere to persist the grant, so a fresh
    per-run set is returned and ``allow_session`` degrades to "for the rest of
    this run".
    """
    if session is None:
        return set()
    state = getattr(session, _APPROVALS_SLOT, None)
    if state is None:
        state = {}
        try:
            setattr(session, _APPROVALS_SLOT, state)
        except AttributeError:  # pragma: no cover - exotic Session stand-ins
            return set()
    cache: set[tuple[str, str]] = state.setdefault((provider, agent_name), set())
    return cache


def remembering_gate(gate: ApprovalGate | None, approved: set[tuple[str, str]]) -> ApprovalGate:
    """Wrap ``gate`` so ``allow_session`` grants are not asked again.

    Applies to every request kind — tool, command, file_change, permissions —
    so one wrapper covers both the LazyBridge-side dynamic tool gate and the
    provider-side approval requests arriving over the wire. Command grants
    additionally include a fingerprint of a usable ``arguments["command"]``
    string so stable provider display names cannot widen a grant to a
    different command. Commands without such a string are never cached.
    Permission requests go to the gate so it can grant the appropriate
    subset. The native runtime owns any session-scoped permission grant.

    A gate that manages a narrower session scope and its own audit trail may
    opt out with ``manages_session_grants = True``. Caching such a gate here
    would widen its scope to this generic cache and hide cache hits from its
    audit log.
    """
    if gate is not None and getattr(gate, "manages_session_grants", False):
        return gate

    async def ask(request: ApprovalRequest) -> ApprovalDecision:
        if request.kind == "permissions":
            return await ask_approval(gate, request)
        key = (request.kind, request.name)
        if request.kind == "command":
            command = request.arguments.get("command")
            # Some Codex command approvals omit command text and carry their
            # identity in other request-specific fields. Without a stable
            # command string, fail closed instead of widening a session grant
            # to every command-less request with the same display name.
            if not isinstance(command, str) or not command:
                return await ask_approval(gate, request)
            fingerprint = hashlib.sha256(repr(command).encode()).hexdigest()
            key = (request.kind, f"{request.name}:{fingerprint}")
        if key in approved:
            return ApprovalDecision.allow_for_session()
        decision = await ask_approval(gate, request)
        if decision.action == "allow_session":
            approved.add(key)
        return decision

    return ask


class TerminalApprovalGate:
    """Small interactive gate suitable for local development.

    ``input`` runs in a worker thread so it does not block the agent's asyncio
    loop. Production applications should normally pass their own callback
    backed by a web UI, message queue, or chat connector.
    """

    async def __call__(self, request: ApprovalRequest) -> ApprovalDecision:
        summary = request.reason or f"{request.kind}: {request.name}"
        if request.arguments:
            summary += f"\nArguments: {dict(request.arguments)!r}"
        if request.display_arguments:
            summary += f"\nItem: {dict(request.display_arguments)!r}"
        answer = (
            (
                await asyncio.to_thread(
                    input,
                    f"\n[{request.provider}] {summary}\nApprove? [y]es / [s]ession / [n]o / [c]ancel: ",
                )
            )
            .strip()
            .lower()
        )
        if answer in {"y", "yes"}:
            return ApprovalDecision.allow()
        if answer in {"s", "session"}:
            return ApprovalDecision.allow_for_session()
        if answer in {"c", "cancel"}:
            return ApprovalDecision.cancel()
        return ApprovalDecision.deny()


@dataclass(frozen=True)
class ClaudeCodePolicy:
    """Claude Agent SDK-specific controls."""

    #: ``None`` lets the engine pick per run: ``"default"`` when something
    #: actually needs gating (built-in tools, an approval gate, un-preapproved
    #: application tools) and ``"dontAsk"`` when nothing does. Pinning a value
    #: here overrides that choice — note that a hardcoded ``"default"`` would
    #: put a fully pre-approved, tool-only agent into prompting mode with no
    #: callback able to answer.
    permission_mode: Literal["default", "dontAsk", "acceptEdits", "bypassPermissions", "plan", "auto"] | None = None
    preapprove_application_tools: bool = True
    allowed_tools: tuple[str, ...] = ()
    disallowed_tools: tuple[str, ...] = ()
    setting_sources: tuple[Literal["user", "project", "local"], ...] = ()
    #: Extra built-in tool names ADDED to the engine's derived set (Read/Glob/
    #: Grep from ``file_roots``, WebSearch/WebFetch from ``web=``). This is
    #: what lets a gated agent be granted ``Write``/``Edit``/``Bash``: the
    #: SDK's ``tools=`` option controls which built-ins the model can call at
    #: all, and the engine used to hardcode the read-only set — so no approval
    #: gate could ever be *asked* about a write, because the model never had
    #: the tool. In default permission mode, calls outside ``allowed_tools``
    #: route through ``can_use_tool`` (the approval gate or fail-closed default).
    #: In auto mode, Claude can decide whether to run calls before that callback.
    #:
    #: Confinement caveat — ``file_roots`` is enforced by a hook that matches
    #: the FILE tools (Read/Glob/Grep/Edit/Write/NotebookEdit). ``Bash`` is
    #: NOT path-confinable that way: an approved command can touch any path
    #: its process can. The engine requires an ``approval_gate`` to grant
    #: ``Bash`` or other unconfined built-ins. Claude still applies configured
    #: deny rules in auto mode.
    extra_tools: tuple[str, ...] = ()
    #: How much context this agent may fill before Claude Code compacts it,
    #: in tokens. ``None`` leaves the CLI on its own tuned default.
    #:
    #: Two things to know before setting it. The number is a WINDOW, not a
    #: trigger: Claude Code compacts when usage approaches it, and the
    #: effective threshold is the minimum of this value and the model's real
    #: context window — so it can bring compaction forward, never push it
    #: past what the model allows. And an agent does not otherwise inherit
    #: this from your own ``settings.json`` at all, because
    #: ``setting_sources`` is empty by default; this is the per-agent way to
    #: say it, without borrowing the rest of a human's personal settings.
    auto_compact_window: int | None = None
    #: Claude permission rules that require a decision from the approval gate.
    ask_tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class CodexPolicy:
    """Codex App Server-specific controls."""

    sandbox: Literal["read-only", "workspace-write", "danger-full-access"] = "read-only"
    approval_policy: Literal["untrusted", "on-request", "never"] = "never"
    preapprove_dynamic_tools: bool = True
    #: Extra absolute paths writable under ``workspace-write``, beyond
    #: ``cwd`` itself. Sent as the App Server's per-thread
    #: ``config.sandbox_workspace_write.writable_roots`` override — the
    #: field is additive to ``cwd``, never a replacement for it. The prime
    #: use case is a ``cwd`` that is a git *worktree*: its index and refs
    #: live under the main repository's ``.git`` (``git rev-parse
    #: --git-common-dir``), which sits outside the worktree directory and
    #: is otherwise unwritable, so `git add`/`commit` there is rejected.
    #: Ignored (left ``None``/unsent) when the sandbox is not
    #: ``workspace-write``.
    #: Stored as a tuple so the frozen policy cannot change under a caller that keeps the list it passed.
    writable_roots: tuple[str, ...] | None = None
    #: Native Codex web search mode for this agent's subprocess. ``None``
    #: leaves the user's Codex configuration unchanged. Forwarded as a
    #: per-process ``-c web_search=\"<mode>\"`` override.
    web_search: Literal["disabled", "cached", "indexed", "live"] | None = None
    #: Model transport for this agent's App Server. ``None`` follows
    #: ``LAZYBRIDGE_CODEX_TRANSPORT`` (``websocket`` | ``http``) and otherwise
    #: leaves Codex' default (Responses WebSocket). ``"http"`` routes the
    #: turn over HTTP/SSE through a per-process provider override named
    #: "OpenAI" with ``supports_websockets=false`` (ChatGPT-account auth,
    #: ``https://chatgpt.com/backend-api/codex``; override the URL with
    #: ``LAZYBRIDGE_CODEX_HTTP_BASE_URL``). Measured on Windows, 2026-11-21:
    #: concurrent App Servers crashed with 0xC0000409 while opening the
    #: Responses WebSocket (openai/codex#36096); over HTTP the same load ran
    #: without crashes. Codex' WebSocket opt-out flag was removed upstream
    #: (openai/codex#38638), so a provider override is the supported route.
    #: Scope: it selects the provider for NEW threads. A resumed durable thread
    #: keeps the provider it was created with (Codex resume semantics), and a
    #: thread created over HTTP needs the same override to resume. Ephemeral
    #: threads (the LazyBridge default) are unaffected. API-key logins must set
    #: LAZYBRIDGE_CODEX_HTTP_BASE_URL=https://api.openai.com/v1 explicitly.
    transport: Literal["websocket", "http"] | None = None
    #: Token count at which Codex starts compacting this agent's history.
    #: ``None`` leaves the CLI's own default. Forwarded as the App Server's
    #: ``-c model_auto_compact_token_limit=<n>`` override, so it applies to
    #: this agent's subprocess and to nothing else.
    #:
    #: Its companion ``model_context_window`` is deliberately NOT exposed:
    #: setting it is reported upstream to break auto-compaction outright
    #: (openai/codex#16068), and it describes the budget rather than
    #: enlarging the model's real limit. Leave the window to Codex and move
    #: only the point at which it summarises.
    auto_compact_token_limit: int | None = None
    #: Who reviews native escalations. With ``approval_policy="never"`` nothing
    #: is ever escalated, so ``"auto_review"`` is inert and is normalised to
    #: ``"user"``. This keeps ``dataclasses.replace(policy,
    #: approval_policy="never")`` valid on an auto writer's policy.
    approvals_reviewer: Literal["user", "auto_review"] = "user"

    def __post_init__(self) -> None:
        if self.approval_policy == "never":
            object.__setattr__(self, "approvals_reviewer", "user")
        if self.writable_roots is not None and not isinstance(self.writable_roots, tuple):
            object.__setattr__(self, "writable_roots", tuple(self.writable_roots))


AUTO_ASK = (
    "Bash(git push:*)",
    "Bash(gh pr create:*)",
    "Bash(gh pr comment:*)",
    "Bash(gh pr edit:*)",
    "Bash(gh issue:*)",
)

AUTO_DENY = (
    "Bash(git push --force:*)",
    "Bash(git push -f:*)",
    "Bash(git push --force-with-lease:*)",
    "Bash(gh pr merge:*)",
    "Bash(gh repo delete:*)",
    "Bash(gh release:*)",
    "Bash(git remote set-url:*)",
    "Bash(git config:*)",
)


@dataclass(frozen=True)
class CodingAgentConfig:
    """Complete provider configuration plus a shared approval gate."""

    claude: ClaudeCodePolicy = field(default_factory=ClaudeCodePolicy)
    codex: CodexPolicy = field(default_factory=CodexPolicy)
    approval_gate: ApprovalGate | None = None

    @classmethod
    def reviewer(cls, *, web: bool = False) -> CodingAgentConfig:
        """Read-only, non-interactive review profile; web access is opt-in."""

        return cls(
            claude=ClaudeCodePolicy(
                preapprove_application_tools=False,
                disallowed_tools=() if web else ("WebSearch", "WebFetch"),
            ),
            codex=CodexPolicy(preapprove_dynamic_tools=False, web_search="live" if web else "disabled"),
        )

    @classmethod
    def writer(cls, approval_gate: ApprovalGate, *, web: bool = False, auto: bool = True) -> CodingAgentConfig:
        """Workspace writer with native auto approvals by default and opt-in web access."""

        web_denies = () if web else ("WebSearch", "WebFetch")
        return cls(
            claude=ClaudeCodePolicy(
                permission_mode="auto" if auto else "default",
                preapprove_application_tools=False,
                disallowed_tools=(web_denies + AUTO_DENY) if auto else web_denies,
                extra_tools=("Write", "Edit", "Bash") if auto else (),
                ask_tools=AUTO_ASK if auto else (),
            ),
            codex=CodexPolicy(
                sandbox="workspace-write",
                approval_policy="on-request",
                preapprove_dynamic_tools=False,
                web_search="live" if web else "disabled",
                approvals_reviewer="auto_review" if auto else "user",
            ),
            approval_gate=approval_gate,
        )


__all__ = [
    "AUTO_ASK",
    "AUTO_DENY",
    "ApprovalAction",
    "ApprovalCallback",
    "ApprovalDecision",
    "ApprovalGate",
    "ApprovalRequest",
    "ClaudeCodePolicy",
    "CodexPolicy",
    "CodingAgentConfig",
    "TerminalApprovalGate",
    "remembering_gate",
    "serialised_gate",
    "session_approvals",
]
