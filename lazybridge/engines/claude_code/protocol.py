"""Small SDK-facing protocol used by the prototype and its fake transport.

Keeping this boundary local makes all deterministic tests independent from a
Claude login and lets the future LazyBridge integration load the real Agent SDK
only when the optional extra is installed.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from lazybridge.engines._tool_clock import ToolClock
from lazybridge.engines.coding import ApprovalGate
from lazybridge.policy import EffectivePolicy

MCP_SERVER_NAME = "lazybridge"


@dataclass(frozen=True)
class McpTool:
    """A tool exposed to Claude through the in-process MCP boundary."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], Awaitable[Any]]


@dataclass(frozen=True)
class ClaudeSdkOptions:
    """Small, engine-relevant subset of the Agent SDK options."""

    cwd: str | None = None
    model: str | None = None
    fallback_model: str | None = None
    reasoning_effort: str | None = None
    thinking: dict[str, Any] | None = None
    system_prompt: str | None = None
    max_turns: int = 20
    resume: str | None = None
    allowed_tools: tuple[str, ...] = ()
    preapprove_application_tools: bool = True
    disallowed_tools: tuple[str, ...] = ()
    setting_sources: tuple[Literal["user", "project", "local"], ...] = ()
    permission_mode: Literal["default", "dontAsk", "acceptEdits", "bypassPermissions", "plan", "auto"] | None = None
    approval_gate: ApprovalGate | None = None
    builtin_tools: tuple[str, ...] = ()
    file_roots: tuple[str, ...] = ()
    mcp_server_name: str = MCP_SERVER_NAME
    mcp_tools: tuple[McpTool, ...] = ()
    include_partial_messages: bool = False
    stream_idle_timeout: float | None = None
    #: Maximum time allowed for the CLI control-protocol initialize request.
    initialize_timeout: float = 120.0
    #: Internal per-call stderr sink installed by ``AgentSdkClient``.
    stderr: Callable[[str], None] | None = None
    tool_clock: ToolClock | None = None
    #: Native structured output, in the Messages API shape the Agent SDK
    #: expects: ``{"type": "json_schema", "schema": {...}}``. The SDK turns
    #: this into the CLI's ``--json-schema`` flag and returns the parsed
    #: object on ``ResultMessage.structured_output``.
    output_format: dict[str, Any] | None = None

    #: See ``ClaudeCodePolicy.auto_compact_window``. Carried here as a plain
    #: int so this module still never imports the SDK.
    auto_compact_window: int | None = None

    #: Called for every native tool use via PreToolUse/PostToolUse hooks with
    #: kind ``"call"`` / ``"result"``. In-process MCP tools are skipped.
    tool_observer: Callable[[str, dict[str, Any]], None] | None = None

    #: Called (synchronously, from the event loop) with the native session id
    #: as soon as the SDK reports one -- on the init message, long before the
    #: turn ends -- and again on later messages carrying it. It exists so a
    #: session alias can be bound even when the turn then fails or times out;
    #: clients that cannot report early (fakes) may ignore it.
    on_session_id: Callable[[str], None] | None = None

    effective_policy: EffectivePolicy | None = None
    ask_tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClaudeSdkResult:
    """Final result returned by a Claude Agent SDK conversation."""

    text: str
    session_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    model: str | None = None
    #: Anthropic convention: ``input_tokens`` EXCLUDES these two counters;
    #: total prompt = input + cache_read + cache_creation.
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass(frozen=True)
class ClaudeSdkStreamEvent:
    """One text chunk or the final metadata event from an SDK stream."""

    text: str = ""
    session_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    final: bool = False
    model: str | None = None
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


class ClaudeSdkClient(Protocol):
    """Minimal boundary implemented by the real and fake SDK clients.

    ``attachments`` are Anthropic content blocks (e.g.
    ``{"type": "image", "source": {"type": "base64", ...}}``) appended after
    the prompt's text block; empty for a text-only run.
    """

    async def run(
        self, prompt: str, *, options: ClaudeSdkOptions, attachments: tuple[dict[str, Any], ...] = ()
    ) -> ClaudeSdkResult: ...

    # Deliberately not ``async def``: implementations are async *generator*
    # functions, so calling ``stream(...)`` returns the ``AsyncIterator``
    # directly rather than a coroutine that resolves to one. Declaring this
    # ``async`` would type it as ``Coroutine[Any, Any, AsyncIterator[...]]``,
    # which no async-generator implementation actually satisfies.
    def stream(
        self, prompt: str, *, options: ClaudeSdkOptions, attachments: tuple[dict[str, Any], ...] = ()
    ) -> AsyncIterator[ClaudeSdkStreamEvent]: ...


@runtime_checkable
class StreamIdleGuard(Protocol):
    """Optional capability for clients that enforce their own idle timeout."""

    guards_stream_idle: bool
