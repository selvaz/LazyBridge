"""TieredGate — a declarative, per-agent approval policy over tool calls.

The coding engines (:class:`~lazybridge.engines.claude_code.ClaudeCodeEngine`,
:class:`~lazybridge.engines.codex.CodexEngine`) consult one
:class:`~lazybridge.engines.coding.ApprovalGate` for every action that is not
pre-approved. This module turns that single callback into a **policy table**:
each agent declares, per tool (and optionally per argument pattern), which of
four tiers governs it:

- ``allow``   — runs without asking (the agent's job, e.g. reads, web);
- ``session`` — the FIRST call asks a human; approval sticks for the rest of
  the process, scoped to the exact tool + cwd + policy that was approved;
- ``ask``     — every call asks a human (irreversible/outward actions);
- ``deny``    — never runs, no human can approve it here (wrong tool for the
  agent; use a propose-only flow instead — see the LazyPortfolio advisor
  pattern for LLM output that must mutate state).

First matching rule wins; anything unmatched is denied — a gate that
fail-opens on the rule you forgot to write is not a gate.

Matching: ``name_pattern`` is an ``fnmatch`` pattern over the tool name
(``Write``, ``Bash``, ``web_search``, …). ``arg_pattern``, when given, is an
``fnmatch`` pattern applied to the *command-like* argument (``command`` for
Bash, else the JSON of all arguments) — this is what lets one rule say
"``git push`` asks, plain ``git diff`` runs".

Compound Bash commands (``a && b``, ``a; b``, pipes) are split on shell
separators and every segment is matched independently; the segment with the
MOST SEVERE tier decides the whole call. **This is a name/pattern heuristic
over command text, not a sandbox.** It closes the specific hole of
``git add x && git commit`` riding the blander tier of its first segment; it
does not fully parse shell syntax and cannot confine anything to a directory.
Unsupported command shapes, including substitutions and quoted separators,
are denied. Path confinement is
a *separate* concern owned by the engine's own ``file_roots`` hook (matches
Read/Glob/Grep/Edit/Write/NotebookEdit — see the ``extra_tools`` docstring on
``ClaudeCodePolicy`` in :mod:`lazybridge.engines.coding`): ``Bash`` in
particular is NOT path-confinable that way, because an approved command can
touch any path its process can. Do not present this splitter as a security
boundary for Bash — it only decides which tier's human-approval rule applies.

Promoted from the ``approval-lab`` prototype (live-verified against a real
Claude Code "Code Assistant" agent). Three gaps found during that prototype
phase are fixed here, not carried forward:

1. **Session-grant scoping.** The prototype indexed a ``session`` grant by
   ``(kind, name)`` alone, so approving ``Write`` once in one ``cwd`` under
   one policy silently reused that approval for a different ``cwd`` or a
   different (looser) policy sharing the same gate. Grants are now scoped to
   ``(provider, kind, name, canonical cwd, policy fingerprint)``.
2. **Structured audit log.** Every decision — including who answered a human
   prompt and how — is appended to :attr:`TieredGate.log` as an
   :class:`AuditRecord`, not just collected as a loose ``dict`` for prototype
   inspection.
3. **Default deny, confirmed not assumed.** Unmatched requests were already
   denied in the prototype; :mod:`tests.unit.ext.approval.test_tiered` pins
   that behaviour with a regression test rather than taking it on faith.

``TieredGate`` manages these grants itself and declares that fact to the
coding engines. Their generic ``remembering_gate`` consequently leaves it
unwrapped: every call returns to this policy table, so the narrower scope is
preserved and every decision reaches the structured audit log.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from fnmatch import fnmatch
from typing import Any, ClassVar, Literal, Protocol

from lazybridge._display import CWD_BUDGET, elide
from lazybridge.engines.coding import ApprovalDecision, ApprovalRequest
from lazybridge.ext.approval.command import split_command

Tier = Literal["allow", "session", "ask", "deny"]

_SEVERITY = {"allow": 0, "session": 1, "ask": 2, "deny": 3}


class Channel(Protocol):
    """A human-facing yes/no prompt. Implementations: terminal, chat, queue.

    Only the ``ask`` coroutine is part of the structural contract. A channel
    MAY additionally expose a ``name: str`` attribute identifying itself
    (e.g. ``"terminal"``, ``"telegram"``) — :class:`TieredGate` reads it via
    ``getattr`` for the audit trail and falls back to the class name when
    absent, so plain implementations need not declare it.
    """

    async def ask(self, prompt: str) -> bool: ...


class TerminalChannel:
    """Ask on stdin. ``y``/``yes``/``si``/``s``/``ok`` approve; anything else denies.

    Generic and dependency-free — useful for local development and for
    exercising :class:`TieredGate` in tests without a real chat backend.
    Production agents that run unattended (scheduled jobs, always-on
    processes) need a different channel; this one blocks on a human being at
    the terminal.
    """

    name = "terminal"

    async def ask(self, prompt: str) -> bool:
        answer = await asyncio.to_thread(input, f"{prompt}\n  approve? [y/N] ")
        return answer.strip().lower() in {"y", "yes", "si", "s", "ok"}


@dataclass(frozen=True)
class Rule:
    tier: Tier
    name_pattern: str
    arg_pattern: str | None = None
    #: Which KIND of request this rule speaks about — ``"tool"`` for a named
    #: tool call, ``"command"`` for a coding agent escalating a shell command
    #: it cannot run inside its sandbox. ``"*"`` means any, which is what
    #: every rule written before this field meant and still means.
    #:
    #: Needed because a table can otherwise say nothing about commands at
    #: all. A tool arrives as a bare identifier (``Bash``); a command used to
    #: arrive as the whole command line for Codex specifically, so patterns
    #: written for tool names matched none of them and every escalation fell
    #: into the default deny. Seen in production: seventeen refusals in six
    #: hours, all tier=unmatched, all of them Codex asking to run its own
    #: tests and delete its own scratch directories -- and 2.4 GB of
    #: undeleted scratch as the result.
    #:
    #: A command's ``name`` is now a stable, provider-defined identifier
    #: (e.g. Codex's ``codex-shell``), not the raw command line -- prefer
    #: matching its actual content with ``arg_pattern`` against
    #: ``arguments["command"]`` in anything written from here on. A rule
    #: written to match command TEXT via ``name_pattern`` (the old,
    #: accidental behavior for Codex, and still how other providers name a
    #: command) is NOT silently broken by this: ``matches`` falls back to
    #: the command's own text when the stable name does not match, so an
    #: existing policy keeps working exactly as it did rather than
    #: silently stop enforcing itself. Found by Codex review: an earlier
    #: version of this field let that happen.
    kind_pattern: str = "*"
    #: Which PROVIDER this rule speaks about -- ``"claude-code"`` for Claude
    #: Code, ``"codex"`` for Codex, or ``"llm"`` for the direct LLM engine.
    #: ``"*"`` means any, which is what every rule written before this field
    #: meant and still means.
    #:
    #: Needed because providers can expose the same stable tool name with
    #: different execution and sandbox semantics. For example, a policy may
    #: allow Codex's ``codex-shell`` command after review without silently
    #: granting the same-named request if another provider emits one later.
    provider_pattern: str = "*"

    def matches(self, request: ApprovalRequest) -> bool:
        if not fnmatch(str(request.provider), self.provider_pattern):
            return False
        if not fnmatch(str(request.kind), self.kind_pattern):
            return False
        if not fnmatch(request.name, self.name_pattern):
            # The stable name did not match -- try the command's own text as a fallback, for a rule written
            # before that stable name existed (or naming a provider whose "name" always was the command line).
            # Never for anything else: a tool call, or a command with no usable text, still falls through here.
            command = request.arguments.get("command") if request.kind == "command" else None
            if not (isinstance(command, str) and command and fnmatch(command, self.name_pattern)):
                return False
        if self.arg_pattern is None:
            return True
        command = request.arguments.get("command")
        haystack = command if isinstance(command, str) else json.dumps(dict(request.arguments), default=str)
        return fnmatch(haystack, self.arg_pattern)

    def fingerprint(self) -> str:
        """Short stable hash of this rule's shape, used to scope session grants.

        Two rules that look identical fingerprint identically even if they
        are different ``Rule`` instances (e.g. rebuilt on every process
        start) — the fingerprint is over content, not identity.
        """
        # kind_pattern and provider_pattern are part of the shape. Leaving
        # either out would be a security hole rather than an omission: two
        # rules differing only in which kind or provider they speak about
        # would fingerprint identically, so a session grant a human gave for
        # one request would silently satisfy the same-named request in the
        # other scope.
        payload = (
            f"{self.tier}|{self.provider_pattern}|{self.kind_pattern}|{self.name_pattern}|{self.arg_pattern or ''}"
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


# A command shape the splitter cannot cut safely (substitution, here-doc, quoted separator, file
# redirection, ...) always goes to a human, one call at a time: no allow or session rule may approve
# it from its whole text, and the shapes agents use daily (2>&1, here-doc commit messages) stay usable.
_UNSUPPORTED_COMMAND = Rule("ask", "*")


@dataclass(frozen=True)
class AuditRecord:
    """One structured audit entry — every decision the gate makes, allowed or not.

    ``arguments_hash``/``arguments_preview`` stand in for the raw arguments so
    the audit log stays safe to retain and to display even when a call
    carries large payloads or sensitive-looking values (file contents,
    tokens pasted into a command). The hash is over the exact JSON the rule
    matched against, so two records with equal hashes really did see equal
    arguments.
    """

    timestamp: float
    provider: str
    kind: str
    tool_name: str
    cwd: str | None
    tier: str
    action: str
    message: str
    arguments_hash: str
    arguments_preview: str
    #: Identity of the channel that answered a human prompt, if the decision
    #: went through one (``session``/``ask`` tiers only); ``None`` for
    #: ``allow``/``deny``/unmatched, which never consult a human.
    responder: str | None = None


def _canonical_cwd(cwd: str | None) -> str:
    """Normalize a cwd for grant scoping: resolve symlinks/relatives, fold case.

    Two different-looking paths that name the same directory (``.`` vs its
    absolute form, or Windows' case-insensitive filesystem) must scope to the
    same grant; two genuinely different directories must not. Falls back to
    ``abspath`` when the path doesn't exist yet (``realpath`` degrades to that
    anyway) so a not-yet-created directory still scopes consistently.
    """
    if not cwd:
        return ""
    try:
        normalized = os.path.normcase(os.path.realpath(cwd))
    except OSError:  # pragma: no cover - defensive; realpath rarely raises
        normalized = os.path.normcase(os.path.abspath(cwd))
    # CI can run on Linux while a policy legitimately names Windows working
    # directories. ``normcase`` only folds case on Windows, so honour the
    # semantics of a drive-qualified path independently of the host running
    # the gate.
    if re.match(r"^[A-Za-z]:[\\/]", cwd):
        return normalized.casefold()
    return normalized


def _hash_arguments(arguments: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(arguments), default=str, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


#: Best-effort masks for common secret shapes that show up in tool arguments
#: (an ``Authorization`` header, a bearer token, a ``key=value`` credential
#: pasted into a Bash command). This is a heuristic, not a guarantee — like
#: the compound-command splitter above, it closes the common, expensive case
#: (a token landing verbatim in a durable audit log) without claiming to
#: catch every way a secret can be shaped.
_SECRET_PATTERNS = (
    re.compile(r"(?i)(authorization\s*:\s*bearer)\s+\S+"),
    re.compile(r"(?i)\b(api[_-]?key|token|secret|password)\s*[:=]\s*\S+"),
)


def _redact(text: str) -> str:
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(lambda m: f"{m.group(1)} [redacted]", text)
    return text


def _preview_arguments(arguments: Mapping[str, Any], limit: int = 200) -> str:
    payload = _redact(json.dumps(dict(arguments), default=str, sort_keys=True))
    return payload if len(payload) <= limit else payload[: limit - 1] + "…"


def _channel_identity(channel: Channel) -> str:
    return getattr(channel, "name", None) or type(channel).__name__


@dataclass
class TieredGate:
    """ApprovalGate implementation driven by an ordered rule table.

    Implements :class:`~lazybridge.engines.coding.ApprovalGate` directly
    (structural typing — ``async def __call__(self, request) -> ApprovalDecision``
    is the whole contract): no bridge class re-declares the signature.
    """

    #: The generic coding-engine wrapper caches only ``(kind, name)``. This
    #: gate owns a narrower grant key and must see every request to preserve
    #: its scope and audit trail.
    manages_session_grants: ClassVar[bool] = True

    channel: Channel
    rules: tuple[Rule, ...]
    #: Callback invoked with every :class:`AuditRecord` as it is produced, in
    #: addition to appending it to :attr:`log`. Wire this to persist the
    #: audit trail somewhere durable (a file, a logger, a Store) — the
    #: in-memory list alone does not survive process restart.
    on_record: Any = None
    #: ``(provider, kind, name, canonical cwd, policy fingerprint)`` tuples a
    #: human already approved at the ``session`` tier. Kept here (not only in
    #: the engine's remembering wrapper) so the gate behaves the same with or
    #: without a LazyBridge ``Session`` attached.
    _session_grants: set[tuple[str, str, str, str, str]] = field(default_factory=set, repr=False)
    #: Structured audit trail of every decision this gate has made.
    log: list[AuditRecord] = field(default_factory=list, repr=False)

    async def __call__(self, request: ApprovalRequest) -> ApprovalDecision:
        rule = self._match(request)
        decision, responder = await self._decide(request, rule)
        record = AuditRecord(
            timestamp=time.time(),
            provider=request.provider,
            kind=request.kind,
            tool_name=request.name,
            cwd=request.cwd,
            tier=rule.tier if rule else "unmatched",
            action=decision.action,
            message=decision.message,
            arguments_hash=_hash_arguments(request.arguments),
            arguments_preview=_preview_arguments(request.arguments),
            responder=responder,
        )
        self.log.append(record)
        if self.on_record is not None:
            self.on_record(record)
        return decision

    def _match(self, request: ApprovalRequest) -> Rule | None:
        """First matching rule — with compound shell commands handled honestly.

        ``git add x && git commit`` must NOT ride the tier of its first
        segment: the command is split on shell separators and every segment
        is matched on its own; the segment with the MOST SEVERE tier decides
        the whole call (deny > ask > session > allow). A segment matching no
        rule makes the whole call unmatched (default deny). Found live: the
        first Code Assistant run slipped a `git commit` past the per-call
        tier inside an `&&` chain.

        This is a text-pattern heuristic, not a shell parser — see the module
        docstring for what it does and does not guard against.
        """
        command = request.arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            # No shell command to split (a non-shell tool, or an empty field): match the request as is.
            return next((r for r in self.rules if r.matches(request)), None)
        split = split_command(command)
        if split is None:
            return _UNSUPPORTED_COMMAND
        worst: Rule | None = None
        for segment in split.segments:
            probe = replace(request, arguments={**dict(request.arguments), "command": segment.command})
            rule = next((r for r in self.rules if r.matches(probe)), None)
            if rule is None:
                return None  # one unmatched segment sinks the whole call
            if worst is None or _SEVERITY[rule.tier] > _SEVERITY[worst.tier]:
                worst = rule
        return worst

    def _grant_key(self, request: ApprovalRequest, rule: Rule) -> tuple[str, str, str, str, str]:
        """Scope for a ``session`` grant: provider + kind + name + cwd + policy.

        Narrower than the prototype's ``(kind, name)`` on purpose: a grant
        earned for one tool in one working directory under one policy must
        not silently cover the same tool name in a different cwd (a
        different sandbox/repo) or under a different policy fingerprint (the
        rule that was actually shown to the human when they approved).
        """
        return (
            request.provider,
            request.kind,
            request.name,
            _canonical_cwd(request.cwd),
            rule.fingerprint(),
        )

    async def _decide(self, request: ApprovalRequest, rule: Rule | None) -> tuple[ApprovalDecision, str | None]:
        if rule is None:
            return (
                ApprovalDecision.deny(
                    f"'{request.name}' matches no rule in this agent's approval policy (default deny)"
                ),
                None,
            )
        if rule.tier == "allow":
            return ApprovalDecision.allow(), None
        if rule.tier == "deny":
            return ApprovalDecision.deny(f"'{request.name}' is barred for this agent by policy"), None
        key = self._grant_key(request, rule)
        if rule.tier == "session" and key in self._session_grants:
            return ApprovalDecision.allow(), None
        responder = _channel_identity(self.channel)
        approved = await self.channel.ask(_render(request, rule.tier))
        if not approved:
            return ApprovalDecision.deny(f"'{request.name}' denied by the human approver"), responder
        if rule.tier == "session":
            self._session_grants.add(key)
            return ApprovalDecision.allow_for_session(), responder
        return ApprovalDecision.allow(), responder


def _render(request: ApprovalRequest, tier: Tier) -> str:
    # Pending tickets read the command from this JSON.
    arguments = dict(request.display_arguments)
    item_cwd = arguments.pop("cwd", None)
    if item_cwd and item_cwd != request.cwd:
        arguments["item_cwd"] = item_cwd
    for key, value in request.arguments.items():
        if value is not None or key not in arguments:
            arguments[key] = value
    # Redact first, THEN elide: the other order would leave a secret in the
    # tail segment unredacted, because the patterns would have been applied
    # to a string that no longer contained it.
    args = elide(_redact(json.dumps(arguments, default=str)))
    # cwd goes through elide() too, on its own smaller budget -- found by
    # Codex review: a bare, unbounded cwd could push the whole rendered
    # message past the transport's hard cap on its own, regardless of how
    # tightly args is budgeted. Every field shown to a human through this
    # module must be bounded, none left bare.
    cwd = elide(request.cwd, CWD_BUDGET) if request.cwd else "-"
    once = " (approving grants it for this cwd/policy for the rest of the session)" if tier == "session" else ""
    return f"[TieredGate] agent asks to run {request.kind} '{request.name}'{once}\n  arguments: {args}\n  cwd: {cwd}"


def run_gate_sync(gate: TieredGate, request: ApprovalRequest) -> ApprovalDecision:
    """Convenience for tests/demos outside an event loop."""
    return asyncio.run(gate(request))


__all__ = [
    "AuditRecord",
    "Channel",
    "Rule",
    "TerminalChannel",
    "Tier",
    "TieredGate",
    "run_gate_sync",
]
