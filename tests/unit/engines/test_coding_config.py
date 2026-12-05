from __future__ import annotations

import asyncio
import dataclasses

import pytest

from lazybridge import Session
from lazybridge.engines import coding
from lazybridge.engines.claude_code import ClaudeCodeEngine
from lazybridge.engines.codex import CodexEngine
from lazybridge.engines.coding import (
    ApprovalDecision,
    ApprovalRequest,
    ClaudeCodePolicy,
    CodexPolicy,
    CodingAgentConfig,
    ask_approval,
    remembering_gate,
    session_approvals,
)


def test_reviewer_is_read_only_and_fails_closed_for_application_tools():
    config = CodingAgentConfig.reviewer()

    assert config.claude.preapprove_application_tools is False
    assert set(config.claude.disallowed_tools) == {"WebSearch", "WebFetch"}
    assert config.codex.sandbox == "read-only"
    assert config.codex.approval_policy == "never"
    assert config.codex.preapprove_dynamic_tools is False
    assert config.codex.web_search == "disabled"
    assert config.approval_gate is None


@pytest.mark.parametrize("web", [False, True])
def test_strict_writer_preserves_native_on_request_profiles_and_shared_gate(web):
    async def gate(request):
        return ApprovalDecision.allow()

    config = CodingAgentConfig.writer(gate, web=web, auto=False)

    assert config == CodingAgentConfig(
        claude=ClaudeCodePolicy(
            permission_mode="default",
            preapprove_application_tools=False,
            disallowed_tools=() if web else ("WebSearch", "WebFetch"),
        ),
        codex=CodexPolicy(
            sandbox="workspace-write",
            approval_policy="on-request",
            preapprove_dynamic_tools=False,
            web_search="live" if web else "disabled",
        ),
        approval_gate=gate,
    )
    assert config.claude.ask_tools == ()


@pytest.mark.parametrize("web", [False, True])
def test_writer_defaults_to_native_auto_modes_with_ask_and_deny_rules(web):
    def gate(_):
        return ApprovalDecision.allow()

    config = CodingAgentConfig.writer(gate, web=web)
    assert config == CodingAgentConfig.writer(gate, web=web, auto=True)

    assert coding.AUTO_ASK == (
        "Bash(git push:*)",
        "Bash(gh pr create:*)",
        "Bash(gh pr comment:*)",
        "Bash(gh pr edit:*)",
        "Bash(gh issue:*)",
    )
    assert coding.AUTO_DENY == (
        "Bash(git push --force:*)",
        "Bash(git push -f:*)",
        "Bash(git push --force-with-lease:*)",
        "Bash(gh pr merge:*)",
        "Bash(gh repo delete:*)",
        "Bash(gh release:*)",
        "Bash(git remote set-url:*)",
        "Bash(git config:*)",
    )
    assert config.claude.permission_mode == "auto"
    assert config.claude.extra_tools == ("Write", "Edit", "Bash")
    assert config.claude.ask_tools == coding.AUTO_ASK
    web_denies = () if web else ("WebSearch", "WebFetch")
    assert config.claude.disallowed_tools == web_denies + coding.AUTO_DENY
    assert not config.claude.preapprove_application_tools
    assert config.codex == CodexPolicy(
        sandbox="workspace-write",
        approval_policy="on-request",
        preapprove_dynamic_tools=False,
        web_search="live" if web else "disabled",
        approvals_reviewer="auto_review",
    )
    assert config.approval_gate is gate


def test_claude_ask_rules_require_a_gate_at_engine_construction():
    config = CodingAgentConfig(claude=ClaudeCodePolicy(ask_tools=("Read",)))

    with pytest.raises(ValueError, match="ask_tools requires an approval_gate"):
        ClaudeCodeEngine(config=config)

    def gate(_):
        return ApprovalDecision.allow()

    assert ClaudeCodeEngine(config=config, approval_gate=gate).approval_gate is gate


def test_codex_auto_reviewer_is_normalised_without_an_approval_policy():
    policy = CodexPolicy(approval_policy="never", approvals_reviewer="auto_review")

    assert policy.approvals_reviewer == "user"


def test_codex_writer_policy_can_be_replaced_with_never():
    def gate(_):
        return ApprovalDecision.allow()

    policy = dataclasses.replace(CodingAgentConfig.writer(gate).codex, approval_policy="never")

    assert policy.approval_policy == "never"
    assert policy.approvals_reviewer == "user"


@pytest.mark.parametrize("profile", ["reviewer", "writer"])
def test_profiles_allow_explicit_web_opt_in(profile):
    def gate(_):
        return ApprovalDecision.allow()

    config = CodingAgentConfig.reviewer(web=True) if profile == "reviewer" else CodingAgentConfig.writer(gate, web=True)

    assert config.claude.disallowed_tools == (coding.AUTO_DENY if profile == "writer" else ())
    assert config.codex.web_search == "live"


def test_compatibility_defaults_keep_web_access():
    config = CodingAgentConfig()

    assert config.claude.disallowed_tools == ()
    assert config.codex.web_search is None
    assert ClaudeCodeEngine().web is True


def test_ask_approval_accepts_sync_gate_and_fails_closed_without_one():
    request = ApprovalRequest(provider="codex", kind="command", name="git status")

    allowed = asyncio.run(ask_approval(lambda _: ApprovalDecision.allow(), request))
    denied = asyncio.run(ask_approval(None, request))

    assert allowed.action == "allow"
    assert denied.action == "deny"


def test_allow_session_is_remembered_per_agent_and_session_not_per_run():
    """``allow_session`` must survive across runs of the same agent.

    Scoping it to one run (the natural place to keep a cache, since the
    dispatcher is rebuilt per run) would re-prompt the user on every turn
    while still calling itself "session".
    """
    asked: list[str] = []

    async def gate(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(f"{request.provider}:{request.name}")
        return ApprovalDecision.allow_for_session()

    session = Session()
    request = ApprovalRequest(provider="codex", kind="tool", name="get_quote")

    async def two_runs() -> None:
        for _ in range(2):
            scoped = remembering_gate(gate, session_approvals(session, "codex", "analyst"))
            assert (await ask_approval(scoped, request)).action == "allow_session"

    asyncio.run(two_runs())

    assert asked == ["codex:get_quote"]  # asked once, not once per run


@pytest.mark.parametrize(
    ("provider", "name"),
    [("codex", "codex-shell"), ("claude-code", "Bash")],
)
def test_allow_session_for_command_does_not_approve_different_command(provider, name):
    asked: list[str] = []

    async def gate(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request.arguments["command"])
        return ApprovalDecision.allow_for_session()

    scoped = remembering_gate(gate, set())
    first = ApprovalRequest(provider=provider, kind="command", name=name, arguments={"command": "git status"})
    second = ApprovalRequest(
        provider=provider, kind="command", name=name, arguments={"command": "rm -rf important-dir"}
    )

    async def approve_both() -> None:
        assert (await scoped(first)).action == "allow_session"
        assert (await scoped(second)).action == "allow_session"

    asyncio.run(approve_both())

    assert asked == ["git status", "rm -rf important-dir"]


def test_allow_session_for_command_without_command_text_is_not_cached():
    asked: list[dict[str, object]] = []

    async def gate(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(dict(request.arguments))
        return ApprovalDecision.allow_for_session()

    approved: set[tuple[str, str]] = set()
    scoped = remembering_gate(gate, approved)
    first = ApprovalRequest(
        provider="codex",
        kind="command",
        name="codex-shell",
        arguments={"commandActions": [{"type": "read", "path": "safe.txt"}]},
    )
    second = ApprovalRequest(
        provider="codex",
        kind="command",
        name="codex-shell",
        arguments={"command": None, "commandActions": [{"type": "delete", "path": "important.txt"}]},
    )

    async def approve_both() -> None:
        assert (await scoped(first)).action == "allow_session"
        assert (await scoped(second)).action == "allow_session"

    asyncio.run(approve_both())

    assert asked == [dict(first.arguments), dict(second.arguments)]
    assert approved == set()


@pytest.mark.parametrize(
    ("provider", "name"),
    [("codex", "codex-shell"), ("claude-code", "Bash")],
)
def test_allow_session_for_command_is_reused_for_identical_command(provider, name):
    asked: list[str] = []

    async def gate(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request.arguments["command"])
        return ApprovalDecision.allow_for_session()

    scoped = remembering_gate(gate, set())
    request = ApprovalRequest(provider=provider, kind="command", name=name, arguments={"command": "git status"})

    async def approve_twice() -> None:
        assert (await scoped(request)).action == "allow_session"
        assert (await scoped(request)).action == "allow_session"

    asyncio.run(approve_twice())

    assert asked == ["git status"]


def test_each_agent_and_provider_keeps_its_own_approvals():
    """A shared engine instance must not leak one agent's grant to another."""

    async def gate(request: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision.allow_for_session()

    session = Session()
    request = ApprovalRequest(provider="codex", kind="tool", name="get_quote")

    async def grant_for(agent: str, provider: str) -> None:
        scoped = remembering_gate(gate, session_approvals(session, provider, agent))
        await ask_approval(scoped, request)

    asyncio.run(grant_for("analyst", "codex"))

    assert session_approvals(session, "codex", "analyst") == {("tool", "get_quote")}
    assert session_approvals(session, "codex", "auditor") == set()
    assert session_approvals(session, "claude-code", "analyst") == set()


def test_without_a_session_the_grant_degrades_to_the_current_run():
    """No Session means nowhere to persist — it must not crash or leak globally."""
    first = session_approvals(None, "codex", "analyst")
    first.add(("tool", "get_quote"))

    assert session_approvals(None, "codex", "analyst") == set()


async def test_permission_requests_always_use_the_gates_decision():
    request = ApprovalRequest(provider="codex", kind="permissions", name="sandbox permissions")
    grant = ApprovalDecision("allow_session", permissions={"network": {"enabled": False}})
    denial = ApprovalDecision.deny("Request declined")
    decisions = iter([grant, denial])
    approved: set[tuple[str, str]] = set()
    scoped = remembering_gate(lambda _: next(decisions), approved)

    assert await scoped(request) == grant
    assert await scoped(request) == denial
    assert not approved


@pytest.mark.parametrize("engine_type", [ClaudeCodeEngine, CodexEngine])
def test_engines_accept_approval_gate_as_a_direct_keyword(engine_type):
    async def gate(request):
        return ApprovalDecision.allow()

    engine = engine_type(approval_gate=gate)

    assert engine.approval_gate is gate


@pytest.mark.parametrize("engine_type", [ClaudeCodeEngine, CodexEngine])
def test_engines_preserve_a_falsy_direct_approval_gate(engine_type):
    class FalsyGate:
        def __len__(self):
            return 0

        async def __call__(self, request):
            return ApprovalDecision.deny()

    gate = FalsyGate()
    engine = engine_type(approval_gate=gate)

    assert engine.approval_gate is gate


@pytest.mark.parametrize("engine_type", [ClaudeCodeEngine, CodexEngine])
def test_engines_reject_conflicting_direct_and_configured_gates(engine_type):
    async def direct_gate(request):
        return ApprovalDecision.allow()

    async def configured_gate(request):
        return ApprovalDecision.allow()

    with pytest.raises(ValueError, match="approval_gate conflicts"):
        engine_type(
            approval_gate=direct_gate,
            config=CodingAgentConfig(approval_gate=configured_gate),
        )


def test_loop_scoped_lock_prunes_closed_loops() -> None:
    from lazybridge.engines import coding

    async def grab() -> asyncio.AbstractEventLoop:
        lock = coding.loop_scoped_lock("prune-test")
        assert coding.loop_scoped_lock("prune-test") is lock
        return asyncio.get_running_loop()

    loops = []
    for _ in range(3):
        loop = asyncio.new_event_loop()
        loops.append(loop)
        loop.run_until_complete(grab())
        loop.close()
    assert loops[-1] in coding._LOOP_LOCKS

    asyncio.run(grab())
    assert not any(lp in coding._LOOP_LOCKS for lp in loops)
