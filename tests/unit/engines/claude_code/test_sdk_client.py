from __future__ import annotations

import asyncio
import dataclasses
import json
import os

import pytest

from lazybridge import Agent
from lazybridge.engines.claude_code import ClaudeCodeEngine
from lazybridge.engines.claude_code.mcp_adapter import to_mcp_tools
from lazybridge.engines.claude_code.protocol import ClaudeSdkOptions
from lazybridge.engines.claude_code.sdk_client import AgentSdkClient
from lazybridge.engines.coding import ApprovalDecision, ClaudeCodePolicy, CodingAgentConfig
from lazybridge.ext.approval import Rule, TieredGate
from lazybridge.policy import PolicyDenied, TaskGrant, compile_claude, policy_scope, resolve
from lazybridge.tools import Tool

# These tests use real ClaudeAgentOptions and need lazybridge[claude-code].
# CI's standard test job does not install that optional extra.
pytest.importorskip("claude_agent_sdk", reason="needs lazybridge[claude-code]")


class _Definition:
    parameters = {"type": "object", "properties": {}, "additionalProperties": False}


class _Tool:
    name = "ping"
    description = "Return pong."

    def definition(self):
        return _Definition()

    async def run(self, **kwargs):
        return "pong"


def test_real_sdk_options_are_strict_and_mcp_only():
    options = ClaudeSdkOptions(model="sonnet", mcp_tools=to_mcp_tools([_Tool()]))
    sdk_options = AgentSdkClient._sdk_options(options)

    assert sdk_options.tools == []
    assert sdk_options.strict_mcp_config is True
    assert sdk_options.setting_sources == []
    assert sdk_options.allowed_tools == ["mcp__lazybridge__ping"]
    assert sdk_options.model == "sonnet"
    assert sdk_options.max_turns == 20
    assert set(sdk_options.mcp_servers) == {"lazybridge"}


def test_readonly_builtins_are_configured_separately_from_application_tools():
    options = ClaudeSdkOptions(
        cwd="C:\\workspace",
        builtin_tools=("Read", "Glob", "Grep", "WebSearch", "WebFetch"),
        file_roots=("C:\\workspace",),
    )
    sdk_options = AgentSdkClient._sdk_options(options)

    assert sdk_options.tools == ["Read", "Glob", "Grep", "WebSearch", "WebFetch"]
    assert sdk_options.permission_mode == "default"


@pytest.mark.parametrize("profile", ["reviewer", "writer"])
@pytest.mark.parametrize("web", [False, True])
def test_profile_web_policy_reaches_the_sdk(tmp_path, profile, web):
    def gate(_):
        return ApprovalDecision.allow()

    config = CodingAgentConfig.reviewer(web=web) if profile == "reviewer" else CodingAgentConfig.writer(gate, web=web)
    engine = ClaudeCodeEngine(cwd=str(tmp_path), config=config)
    sdk_options = AgentSdkClient._sdk_options(engine._options([], None))

    assert set(sdk_options.disallowed_tools) & {"WebSearch", "WebFetch"} == (
        set() if web else {"WebSearch", "WebFetch"}
    )
    if profile == "writer":
        assert {"Write", "Edit", "Bash"} <= set(sdk_options.tools)


@pytest.mark.parametrize("allow", [False, True])
async def test_auto_writer_routes_sdk_ask_rules_to_the_gate(tmp_path, allow):
    from claude_agent_sdk import ResultMessage

    requests = []

    def gate(request):
        requests.append(request)
        return ApprovalDecision.allow() if allow else ApprovalDecision.deny("Push declined")

    sent = []

    def transport_factory(*, prompt, options):
        assert not isinstance(prompt, str)
        sent.append(options)
        return object()

    async def query_factory(prompt, options, transport, initialize_timeout):
        assert options.can_use_tool is not None
        answer = await options.can_use_tool("Bash", {"command": "git push origin main"}, object())
        assert answer.behavior == ("allow" if allow else "deny")
        yield ResultMessage("success", 0, 0, False, 1, "fake-session", result="done")

    config = CodingAgentConfig.writer(gate)
    client = AgentSdkClient(transport_factory=transport_factory, query_factory=query_factory)
    engine = ClaudeCodeEngine(cwd=str(tmp_path), config=config, client=client)

    result = await Agent(engine).run("Push the branch")

    assert result.ok, result.error
    (sdk,) = sent
    assert sdk.permission_mode == "auto"
    assert sdk.permission_prompt_tool_name == "stdio"
    assert json.loads(sdk.settings) == {"permissions": {"ask": list(config.claude.ask_tools)}}
    assert sdk.disallowed_tools == list(config.claude.disallowed_tools)
    (request,) = requests
    assert request.provider == "claude-code"
    assert request.name == "Bash"
    assert request.arguments == {"command": "git push origin main"}
    assert request.cwd == str(tmp_path)


@pytest.mark.parametrize("compiled", [False, True], ids=["plain", "compiled"])
@pytest.mark.parametrize("preapprove", [False, True], ids=["gated", "preapproved"])
async def test_auto_writer_application_tool_ask_rule_reaches_transport(tmp_path, monkeypatch, compiled, preapprove):
    from claude_agent_sdk import ResultMessage

    sent = []

    def ping() -> str:
        """Return pong."""
        return "pong"

    def transport_factory(*, prompt, options):
        sent.append(options)
        return object()

    async def query_factory(prompt, options, transport, initialize_timeout):
        yield ResultMessage("success", 0, 0, False, 1, "fake-session", result="done")

    config = CodingAgentConfig.writer(lambda _: ApprovalDecision.deny())
    config = dataclasses.replace(
        config, claude=dataclasses.replace(config.claude, preapprove_application_tools=preapprove)
    )
    client = AgentSdkClient(transport_factory=transport_factory, query_factory=query_factory)
    policy = resolve("read", TaskGrant(tmp_path, {"tool_classes": ["read"]}, "off", "local")) if compiled else None
    if policy is not None:
        monkeypatch.setattr(client, "_require_policy_evidence", lambda _: None)
    agent = Agent(
        ClaudeCodeEngine(cwd=str(tmp_path), config=config, client=client),
        tools=[Tool(ping, policy_grant="read")],
        policy=policy,
    )

    result = await agent.run("Use the ping tool")

    assert result.ok, result.error
    (sdk,) = sent
    expected = compile_claude(policy)["settings"] if policy is not None else {"permissions": {}}
    ask_rules = list(config.claude.ask_tools)
    if not preapprove:
        ask_rules.append("mcp__lazybridge")
    expected["permissions"]["ask"] = ask_rules
    assert json.loads(sdk.settings) == expected
    assert sdk.permission_mode == ("default" if compiled else "auto")
    if compiled:
        assert "lazybridge" not in sdk.mcp_servers
        assert "mcp__lazybridge__ping" not in sdk.allowed_tools
    else:
        assert "lazybridge" in sdk.mcp_servers
        assert ("mcp__lazybridge__ping" in sdk.allowed_tools) is preapprove


def test_ask_rules_require_prompting_even_with_dontask():
    options = ClaudeSdkOptions(
        permission_mode="dontAsk",
        approval_gate=lambda _: ApprovalDecision.allow(),
        ask_tools=("Read",),
    )

    sdk = AgentSdkClient._sdk_options(options)

    assert sdk.permission_mode == "default"
    assert sdk.can_use_tool is not None
    assert AgentSdkClient._needs_streaming_input(options, ())


def test_output_format_reaches_the_sdk_options():
    schema = {"type": "object", "properties": {"symbol": {"type": "string"}}}
    options = ClaudeSdkOptions(output_format={"type": "json_schema", "schema": schema})

    sdk_options = AgentSdkClient._sdk_options(options)

    # The SDK turns this into the CLI's --json-schema flag; dropping it here
    # would silently downgrade structured output to "hope it answers JSON".
    assert sdk_options.output_format == {"type": "json_schema", "schema": schema}


def test_stream_options_preserve_structured_output_configuration():
    schema = {"type": "object", "properties": {"symbol": {"type": "string"}}}
    options = ClaudeSdkOptions(
        model="sonnet",
        output_format={"type": "json_schema", "schema": schema},
    )

    stream_options = AgentSdkClient._stream_options(options)

    assert stream_options.include_partial_messages is True
    assert stream_options.output_format == options.output_format
    assert stream_options.model == options.model


def test_gated_application_tool_is_not_shadowed_by_allowed_tools():
    seen = []

    async def gate(request):
        seen.append(request)
        return ApprovalDecision.allow()

    options = ClaudeSdkOptions(
        cwd="C:\\workspace",
        mcp_tools=to_mcp_tools([_Tool()]),
        preapprove_application_tools=False,
        approval_gate=gate,
        permission_mode="default",
    )
    sdk_options = AgentSdkClient._sdk_options(options)

    assert sdk_options.allowed_tools == []
    assert sdk_options.can_use_tool is not None
    result = asyncio.run(sdk_options.can_use_tool("mcp__lazybridge__ping", {}, object()))
    assert result.behavior == "allow"
    assert seen[0].provider == "claude-code"
    assert seen[0].name == "ping"
    assert seen[0].raw["provider_tool_name"] == "mcp__lazybridge__ping"


def test_bare_tiered_rule_matches_an_mcp_wrapped_application_tool():
    gate = TieredGate(channel=object(), rules=(Rule("allow", "get_plan"),))
    options = ClaudeSdkOptions(
        mcp_tools=to_mcp_tools([_Tool()]),
        preapprove_application_tools=False,
        approval_gate=gate,
        permission_mode="default",
    )
    callback = AgentSdkClient._sdk_options(options).can_use_tool

    assert callback is not None
    result = asyncio.run(callback("mcp__lazybridge__get_plan", {}, object()))

    assert result.behavior == "allow"
    assert gate.log[0].tool_name == "get_plan"


def test_native_tool_name_is_unchanged_by_mcp_normalization():
    seen = []

    async def gate(request):
        seen.append(request)
        return ApprovalDecision.allow()

    callback = AgentSdkClient._sdk_options(ClaudeSdkOptions(approval_gate=gate)).can_use_tool

    assert callback is not None
    result = asyncio.run(callback("Bash", {"command": "git status"}, object()))

    assert result.behavior == "allow"
    assert seen[0].name == "Bash"
    assert seen[0].raw["provider_tool_name"] == "Bash"


def test_unapproved_application_tool_without_gate_fails_closed():
    options = ClaudeSdkOptions(
        mcp_tools=to_mcp_tools([_Tool()]),
        preapprove_application_tools=False,
        permission_mode="default",
    )
    sdk_options = AgentSdkClient._sdk_options(options)

    assert sdk_options.can_use_tool is not None
    result = asyncio.run(sdk_options.can_use_tool("mcp__lazybridge__ping", {}, object()))
    assert result.behavior == "deny"


def test_permission_mode_is_chosen_per_run_when_the_policy_leaves_it_open():
    """A fully pre-approved, tool-only agent must not be put in prompting mode.

    ``permission_mode`` defaulting to a literal ``"default"`` in the policy
    would make the engine's own choice unreachable: nothing can answer a
    prompt when no ``can_use_tool`` callback is configured.
    """
    tool_only = ClaudeSdkOptions(mcp_tools=to_mcp_tools([_Tool()]))
    with_builtins = ClaudeSdkOptions(builtin_tools=("Read",), file_roots=(r"C:\workspace",))

    assert AgentSdkClient._sdk_options(tool_only).permission_mode == "dontAsk"
    assert AgentSdkClient._sdk_options(with_builtins).permission_mode == "default"


def test_an_explicit_permission_mode_still_wins():
    options = ClaudeSdkOptions(mcp_tools=to_mcp_tools([_Tool()]), permission_mode="acceptEdits")

    assert AgentSdkClient._sdk_options(options).permission_mode == "acceptEdits"


def _unmatched_hook(sdk_options, event: str):
    """The all-tools hook, whose matcher intentionally is omitted."""
    return next(entry.hooks[0] for entry in sdk_options.hooks[event] if entry.matcher is None)


def test_native_tool_observer_receives_calls_and_results_without_observing_mcp_tools():
    seen = []
    sdk_options = AgentSdkClient._sdk_options(
        ClaudeSdkOptions(tool_observer=lambda kind, payload: seen.append((kind, payload)))
    )

    assert set(sdk_options.hooks) >= {"PreToolUse", "PostToolUse", "PostToolUseFailure"}
    call_hook = _unmatched_hook(sdk_options, "PreToolUse")
    result_hook = _unmatched_hook(sdk_options, "PostToolUse")
    failure_hook = _unmatched_hook(sdk_options, "PostToolUseFailure")
    assert asyncio.run(call_hook({"tool_name": "Bash", "tool_input": {"command": "git status"}}, "t1", object())) == {}
    assert asyncio.run(result_hook({"tool_name": "Bash", "tool_response": {"stdout": "x"}}, "t1", object())) == {}
    assert asyncio.run(failure_hook({"tool_name": "Bash", "error": "interrupted"}, "t1", object())) == {}
    assert seen == [
        ("call", {"tool_name": "Bash", "arguments": {"command": "git status"}, "tool_use_id": "t1", "native": True}),
        ("result", {"tool_name": "Bash", "result": {"stdout": "x"}, "tool_use_id": "t1", "native": True}),
        ("error", {"tool_name": "Bash", "error": "interrupted", "tool_use_id": "t1", "native": True}),
    ]

    assert asyncio.run(call_hook({"tool_name": "mcp__lazybridge__foo", "tool_input": {}}, "t2", object())) == {}
    assert len(seen) == 3


def test_native_tool_observer_errors_cannot_break_a_tool_call():
    def broken(kind, payload):
        raise ValueError("observer unavailable")

    sdk_options = AgentSdkClient._sdk_options(ClaudeSdkOptions(tool_observer=broken))
    call_hook = _unmatched_hook(sdk_options, "PreToolUse")

    with pytest.warns(UserWarning, match="native tool observer raised ValueError"):
        assert asyncio.run(call_hook({"tool_name": "Bash", "tool_input": {}}, "t1", object())) == {}


def test_no_native_observer_leaves_post_tool_use_unregistered():
    sdk_options = AgentSdkClient._sdk_options(ClaudeSdkOptions())

    assert "PostToolUse" not in (sdk_options.hooks or {})


# --------------------------------------------------------------------------- #
# Streaming input follows the SDK hooks (release/1.4.0 regression)
#
# ``_sdk_options`` registers the native ``tool_observer`` hooks whenever
# ``options.tool_observer is not None`` — regardless of ``builtin_tools`` or
# ``attachments``. But the Agent SDK only delivers hook callbacks (and
# ``can_use_tool``) over STREAMING input; a plain string prompt is answered
# without ever consulting them. A ``ClaudeCodeEngine`` used as a pure LLM
# (no file_roots, no web, no extra_tools) but with a ``Session`` to observe
# used to register the hooks in ``_sdk_options`` while ``run``/``stream``
# still chose the plain-string prompt — hooks with nothing to invoke them,
# which fails the SDK call before the model is even queried.
# --------------------------------------------------------------------------- #
def test_an_observer_alone_requires_streaming_input():
    """No builtin tools, no attachments — only a tool_observer.

    This is exactly the case from the fix spec's reproduction: a bare
    ``ClaudeCodeEngine`` whose only reason to register hooks is the
    (session-backed) observer. Streaming input must still be selected, or
    the hooks ``_sdk_options`` just registered fire for nobody.
    """
    options = ClaudeSdkOptions(tool_observer=lambda kind, payload: None)

    assert AgentSdkClient._needs_streaming_input(options, ()) is True


def test_no_observer_no_builtins_no_attachments_stays_on_the_plain_prompt():
    """The baseline case: nothing here needs the richer message shape."""
    assert AgentSdkClient._needs_streaming_input(ClaudeSdkOptions(), ()) is False


def test_builtin_tools_alone_still_require_streaming_input():
    """Already-working case (e.g. ``file_roots`` or ``web``): unchanged."""
    options = ClaudeSdkOptions(builtin_tools=("Read", "Glob", "Grep"))

    assert AgentSdkClient._needs_streaming_input(options, ()) is True


def test_attachments_alone_still_require_streaming_input():
    """Already-working case: unaffected by the tool_observer addition."""
    assert AgentSdkClient._needs_streaming_input(ClaudeSdkOptions(), ({"type": "image"},)) is True


def test_builtin_tools_and_observer_together_still_require_streaming_input():
    """The combined case must not regress either: still exactly one decision."""
    options = ClaudeSdkOptions(
        builtin_tools=("WebSearch", "WebFetch"),
        tool_observer=lambda kind, payload: None,
    )

    assert AgentSdkClient._needs_streaming_input(options, ()) is True


def _pre_tool_use_hook(sdk_options, matcher_contains: str):
    """The PreToolUse callback whose matcher covers ``matcher_contains``."""
    for entry in sdk_options.hooks["PreToolUse"]:
        if entry.matcher and matcher_contains in entry.matcher:
            return entry.hooks[0]
    raise AssertionError(f"no PreToolUse matcher covering {matcher_contains!r}")


class TestFileConfinement:
    """``file_roots`` is enforced by a PreToolUse hook, not by can_use_tool.

    The SDK evaluates hooks first and the callback last, and a tool approved
    by an allow rule or a permissive mode never reaches the callback at all.
    Confinement that only lived there was bypassable by configuration.
    """

    @staticmethod
    def _options(tmp_path, **kwargs):
        return ClaudeSdkOptions(
            model="sonnet",
            cwd=str(tmp_path),
            file_roots=(str(tmp_path),),
            builtin_tools=("Read", "Glob", "Grep"),
            mcp_tools=to_mcp_tools([_Tool()]),
            **kwargs,
        )

    def test_a_hook_guards_the_file_tools(self, tmp_path):
        sdk_options = AgentSdkClient._sdk_options(self._options(tmp_path))

        hook = _pre_tool_use_hook(sdk_options, "Read")
        # Edit/Write are covered too although this profile does not grant
        # them: a settings-added writer must not slip past the check.
        matcher = next(e.matcher for e in sdk_options.hooks["PreToolUse"] if e.matcher)
        assert "Edit" in matcher and "Write" in matcher

        inside = asyncio.run(hook({"tool_input": {"file_path": str(tmp_path / "a.py")}}, None, object()))
        assert inside == {}

    def test_a_path_outside_the_roots_is_denied(self, tmp_path):
        outside = tmp_path.parent / "elsewhere.env"
        sdk_options = AgentSdkClient._sdk_options(self._options(tmp_path))

        hook = _pre_tool_use_hook(sdk_options, "Read")
        result = asyncio.run(hook({"tool_input": {"file_path": str(outside)}}, None, object()))

        assert result["hookSpecificOutput"]["permissionDecision"] == "deny"
        assert "file_roots" in result["hookSpecificOutput"]["permissionDecisionReason"]

    @pytest.mark.parametrize("permission_mode", ["default", "acceptEdits", "bypassPermissions"])
    @pytest.mark.parametrize("inside", [True, False])
    def test_notebook_edit_is_confined_by_notebook_path(self, tmp_path, permission_mode, inside):
        sdk_options = AgentSdkClient._sdk_options(
            self._options(tmp_path, permission_mode=permission_mode, allowed_tools=("NotebookEdit",))
        )
        hook = _pre_tool_use_hook(sdk_options, "NotebookEdit")
        notebook = (tmp_path if inside else tmp_path.parent) / "analysis.ipynb"
        result = asyncio.run(
            hook(
                {"tool_name": "NotebookEdit", "tool_input": {"notebook_path": str(notebook)}},
                None,
                object(),
            )
        )

        if inside:
            assert result == {}
        else:
            assert result["hookSpecificOutput"]["permissionDecision"] == "deny"
            assert "file_roots" in result["hookSpecificOutput"]["permissionDecisionReason"]

    @pytest.mark.parametrize(
        "arguments, allowed",
        [
            ({"file_path": "inside.py", "notebook_path": "../outside.ipynb"}, True),
            ({"file_path": "", "notebook_path": "../outside.ipynb", "path": "inside.py"}, False),
            ({"file_path": "", "notebook_path": "", "path": "inside.py"}, True),
        ],
    )
    def test_confinement_uses_the_first_nonempty_path(self, tmp_path, arguments, allowed):
        sdk_options = AgentSdkClient._sdk_options(self._options(tmp_path))
        hook = _pre_tool_use_hook(sdk_options, "NotebookEdit")
        result = asyncio.run(hook({"tool_input": arguments}, None, object()))

        if allowed:
            assert result == {}
        else:
            assert result["hookSpecificOutput"]["permissionDecision"] == "deny"

    @pytest.mark.parametrize(
        ("tool_name", "field"),
        [
            ("Read", "file_path"),
            ("Write", "file_path"),
            ("Edit", "file_path"),
            ("MultiEdit", "file_path"),
            ("NotebookEdit", "notebook_path"),
            ("Glob", "path"),
            ("Grep", "path"),
            ("Glob", "pattern"),
            ("Grep", "glob"),
        ],
    )
    @pytest.mark.parametrize("entry_point", ["hook", "callback"])
    @pytest.mark.parametrize(
        ("value", "allowed"),
        [
            pytest.param("~", False, id="home"),
            pytest.param("~/fixture.py", False, id="home-slash"),
            pytest.param(r"~\fixture.py", False, id="home-backslash"),
            pytest.param(r"%USERPROFILE%\fixture.py", False, id="percent-variable"),
            pytest.param("src/%HOMEPATH%/fixture.py", False, id="embedded-percent-variable"),
            pytest.param("$HOME/fixture.py", False, id="dollar-variable"),
            pytest.param("src/${HOME}/fixture.py", False, id="embedded-braced-variable"),
            pytest.param("src/fixture.py", True, id="relative-path"),
            pytest.param("src/a~b-100%$.py", True, id="literal-punctuation"),
        ],
    )
    async def test_path_expansion_forms_are_confined(self, tmp_path, tool_name, field, entry_point, value, allowed):
        sdk_options = AgentSdkClient._sdk_options(
            self._options(tmp_path, approval_gate=lambda _: ApprovalDecision.allow())
        )
        arguments = {field: value}
        if tool_name == "Grep":
            arguments["pattern"] = r"\$HOME$"

        if entry_point == "hook":
            hook = _pre_tool_use_hook(sdk_options, tool_name)
            result = await hook({"tool_name": tool_name, "tool_input": arguments}, None, object())
            if allowed:
                assert result == {}
            else:
                assert result["hookSpecificOutput"]["permissionDecision"] == "deny"
        else:
            result = await sdk_options.can_use_tool(tool_name, arguments, object())
            assert result.behavior == ("allow" if allowed else "deny")

    @pytest.mark.parametrize(("tool_name", "selector"), [("Glob", "pattern"), ("Grep", "glob")])
    @pytest.mark.parametrize("entry_point", ["hook", "callback"])
    @pytest.mark.parametrize(
        ("pattern", "path", "allowed"),
        [
            pytest.param("{outside}/**/*.py", None, False, id="absolute-outside"),
            pytest.param("../**", None, False, id="parent-escape"),
            pytest.param(r"..\**", None, False, id="windows-parent-escape"),
            pytest.param("C:/outside/**/*.py", None, False, id="drive-absolute"),
            pytest.param("C:outside/**/*.py", None, False, id="drive-relative"),
            pytest.param(r"\\server\share\**", None, False, id="unc"),
            pytest.param(r"\\?\C:\outside\**", None, False, id="extended-path"),
            pytest.param("**/*.py", "{outside}", False, id="outside-search-base"),
            pytest.param("**/*.py", None, True, id="recursive"),
            pytest.param("src/*.py", None, True, id="relative"),
            pytest.param("*.py", "{inside}/src", True, id="explicit-search-base"),
            pytest.param("*.py", "src/..", True, id="parent-in-search-base"),
            pytest.param("../*.py", "src", False, id="parent-in-selector"),
        ],
    )
    async def test_search_selectors_are_confined(
        self, tmp_path, tool_name, selector, entry_point, pattern, path, allowed
    ):
        substitutions = {"inside": tmp_path, "outside": tmp_path.parent}
        (tmp_path / "src").mkdir()
        arguments = {selector: pattern.format_map(substitutions)}
        if path is not None:
            arguments["path"] = path.format_map(substitutions)
        if tool_name == "Grep":
            arguments["pattern"] = r"^def\s+"
        sdk_options = AgentSdkClient._sdk_options(self._options(tmp_path))

        if entry_point == "hook":
            hook = _pre_tool_use_hook(sdk_options, tool_name)
            result = await hook({"tool_name": tool_name, "tool_input": arguments}, None, object())
            if allowed:
                assert result == {}
            else:
                assert result["hookSpecificOutput"]["permissionDecision"] == "deny"
        else:
            result = await sdk_options.can_use_tool(tool_name, arguments, object())
            assert result.behavior == ("allow" if allowed else "deny")

    @pytest.mark.parametrize(("tool_name", "selector"), [("Glob", "pattern"), ("Grep", "glob")])
    async def test_search_selector_checks_link_target(self, tmp_path, tool_name, selector):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        link = workspace / "linked"
        if os.name == "nt":
            from _winapi import CreateJunction

            CreateJunction(str(outside), str(link))
        else:
            link.symlink_to(outside, target_is_directory=True)
        sdk_options = AgentSdkClient._sdk_options(self._options(workspace))
        hook = _pre_tool_use_hook(sdk_options, tool_name)
        arguments = {selector: "linked/**/*.py"}
        if tool_name == "Grep":
            arguments["pattern"] = "^def"

        result = await hook({"tool_name": tool_name, "tool_input": arguments}, None, object())
        assert result["hookSpecificOutput"]["permissionDecision"] == "deny"
        assert (await sdk_options.can_use_tool(tool_name, arguments, object())).behavior == "deny"

    def test_confinement_survives_a_permissive_mode(self, tmp_path):
        # bypassPermissions auto-approves everything that reaches the mode
        # step, so can_use_tool is never consulted — the hook is the only
        # layer left, and a hook deny holds even there.
        sdk_options = AgentSdkClient._sdk_options(self._options(tmp_path, permission_mode="bypassPermissions"))

        hook = _pre_tool_use_hook(sdk_options, "Read")
        result = asyncio.run(hook({"tool_input": {"file_path": str(tmp_path.parent / "x")}}, None, object()))

        assert result["hookSpecificOutput"]["permissionDecision"] == "deny"

    def test_confinement_survives_an_allow_rule(self, tmp_path):
        # allowed_tools=["Read"] auto-approves Read before the callback.
        sdk_options = AgentSdkClient._sdk_options(self._options(tmp_path, allowed_tools=("Read",)))

        hook = _pre_tool_use_hook(sdk_options, "Read")
        result = asyncio.run(hook({"tool_input": {"file_path": str(tmp_path.parent / "x")}}, None, object()))

        assert result["hookSpecificOutput"]["permissionDecision"] == "deny"

    def test_no_roots_means_no_confinement_hook(self, tmp_path):
        sdk_options = AgentSdkClient._sdk_options(ClaudeSdkOptions(model="sonnet", mcp_tools=to_mcp_tools([_Tool()])))

        matchers = (sdk_options.hooks or {}).get("PreToolUse", [])
        assert not [e for e in matchers if e.matcher]


# --------------------------------------------------------------------------- #
# Per-agent auto-compaction window
# --------------------------------------------------------------------------- #
def test_the_compaction_window_travels_as_an_env_var_not_a_settings_file():
    """The env var is what an agent can actually be given privately.

    Settings files are shared and, worse, an agent reads none of them by
    default (``setting_sources`` is empty), so a value written there would
    reach this agent only if it were also told to inherit a human's personal
    settings wholesale.
    """
    sdk_options = AgentSdkClient._sdk_options(ClaudeSdkOptions(auto_compact_window=140_000))

    assert sdk_options.env == {"CLAUDE_CODE_AUTO_COMPACT_WINDOW": "140000"}
    assert sdk_options.setting_sources == []


def test_no_window_means_no_environment_of_our_own():
    """An empty dict, not a stray variable: the CLI keeps its tuned default."""
    assert AgentSdkClient._sdk_options(ClaudeSdkOptions()).env == {}


def test_initialize_timeout_reaches_real_sdk_query_without_parent_environment(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_STREAM_CLOSE_TIMEOUT", "parent-value")
    from lazybridge.engines.claude_code.sdk_client import _build_explicit_timeout_query

    sdk_options = AgentSdkClient._sdk_options(ClaudeSdkOptions(initialize_timeout=2.5))
    query = _build_explicit_timeout_query(object(), sdk_options, 2.5)

    assert query._initialize_timeout == 2.5
    assert "CLAUDE_CODE_STREAM_CLOSE_TIMEOUT" not in sdk_options.env
    assert os.environ["CLAUDE_CODE_STREAM_CLOSE_TIMEOUT"] == "parent-value"


@pytest.mark.asyncio
async def test_stream_initialize_timeout_includes_stderr_tail():
    class SilentTransport:
        def __init__(self, *, prompt, options):
            self.options = options
            self.requests = []
            self.closed = False

        async def connect(self):
            self.options.stderr("initialize subprocess diagnostic")

        async def write(self, data):
            self.requests.append(json.loads(data))

        async def read_messages(self):
            await asyncio.Event().wait()
            yield  # pragma: no cover

        async def close(self):
            self.closed = True

    transports = []

    def transport_factory(**kwargs):
        transport = SilentTransport(**kwargs)
        transports.append(transport)
        return transport

    agent = Agent(
        ClaudeCodeEngine(
            client=AgentSdkClient(transport_factory=transport_factory),
            request_timeout=0.01,
            initialize_timeout=0.03,
            stream_idle_timeout=1,
            max_retries=0,
        )
    )

    with pytest.raises(Exception, match="Control request timeout: initialize") as exc_info:
        _ = [chunk async for chunk in agent.stream("initialize")]

    message = str(exc_info.value)
    assert "Control request timeout: initialize" in message
    assert "Claude CLI stderr" in message
    assert "initialize subprocess diagnostic" in message
    assert transports[0].requests[0]["request"]["subtype"] == "initialize"
    assert transports[0].closed


def test_the_policy_reaches_the_options_the_engine_builds():
    """The field is useless if the engine does not carry it across."""
    from lazybridge.engines.claude_code import ClaudeCodeEngine
    from lazybridge.engines.coding import ClaudeCodePolicy, CodingAgentConfig

    engine = ClaudeCodeEngine(config=CodingAgentConfig(claude=ClaudeCodePolicy(auto_compact_window=90_000)))
    assert engine._options([], None).auto_compact_window == 90_000


def test_a_new_policy_field_never_displaces_an_existing_positional_argument():
    """These dataclasses accept positional construction, so field ORDER is API.

    The first version of the compaction field was inserted in the middle:
    `ClaudeCodePolicy(None, True, (), (), (), ("Write",))` then bound
    `("Write",)` to the window and left `extra_tools` empty, which would have
    shipped `CLAUDE_CODE_AUTO_COMPACT_WINDOW="('Write',)"` into a subprocess
    without a word. Nothing raised. This pins the arrangement that made that
    impossible: additions go last.
    """
    from lazybridge.engines.coding import ClaudeCodePolicy

    policy = ClaudeCodePolicy(None, True, (), (), (), ("Write",))
    assert policy.extra_tools == ("Write",)
    assert policy.auto_compact_window is None

    from lazybridge.engines.claude_code.protocol import ClaudeSdkOptions

    assert [f.name for f in dataclasses.fields(ClaudeSdkOptions)][-5:] == [
        "auto_compact_window",
        "tool_observer",
        "on_session_id",
        "effective_policy",
        "ask_tools",
    ]


@pytest.mark.parametrize("profile", ["read", "edit", "edit-and-run"])
@pytest.mark.parametrize("network", ["off", "on"])
def test_core_policy_is_the_native_sdk_configuration(tmp_path, profile, network):
    from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

    policy = resolve(
        profile,
        TaskGrant(
            tmp_path,
            {
                "tool_classes": ["read", "edit", "shell"],
                "tools": ["mcp", "web"],
                "mcp_servers": {"fixture": {"tools": ["allowed"]}},
                "mcp_inventory": {
                    "fixture": {"command": "fixture-command", "tools": ["allowed", "hidden"]},
                    "ambient": {"command": "ambient-command", "tools": ["rogue"]},
                },
            },
            network,
            "local",
        ),
    )
    config = CodingAgentConfig(
        claude=dataclasses.replace(
            CodingAgentConfig().claude,
            permission_mode="bypassPermissions",
            setting_sources=("user", "project", "local"),
            allowed_tools=("Bash", "mcp__ambient__rogue"),
        ),
    )
    engine = ClaudeCodeEngine(config=config, file_roots=[str(tmp_path.parent)])
    compiled = compile_claude(policy)
    for resume in (None, "12345678-1234-1234-1234-123456789012"):
        with policy_scope(policy):
            options = engine._options([_Tool()], None, resume=resume)
        sdk = AgentSdkClient._sdk_options(options)
        assert options.file_roots == (str(policy.folder), str(policy.scratch_folder))
        assert sdk.cwd == str(tmp_path.resolve())
        assert sdk.permission_mode == "dontAsk"
        assert sdk.setting_sources == []
        assert sdk.strict_mcp_config
        assert json.loads(sdk.settings) == compiled["settings"]
        assert sdk.mcp_servers == compiled["mcp_config"]["mcpServers"]
        assert sdk.allowed_tools == compiled["settings"]["permissions"]["allow"]
        assert sdk.disallowed_tools == compiled["settings"]["permissions"]["deny"]
        assert "Bash" in sdk.disallowed_tools
        assert "mcp__ambient__rogue" not in sdk.allowed_tools
        assert "mcp__lazybridge__ping" not in sdk.allowed_tools
        command = SubprocessCLITransport("", dataclasses.replace(sdk, cli_path="claude"))._build_command()
        assert "--setting-sources=" in command
        assert "--strict-mcp-config" in command
        resume_flags = [arg for arg in command if arg == "--resume" or arg.startswith("--resume=")]
        if "--resume" in resume_flags:
            assert command[command.index("--resume") + 1] == resume
        else:
            assert resume_flags == ([f"--resume={resume}"] if resume is not None else [])


async def test_ask_rules_and_gate_survive_a_compiled_policy(tmp_path):
    policy = resolve("read", TaskGrant(tmp_path, {"tool_classes": ["read"]}, "off", "local"))
    rules = ("Read", "Bash(git push:*)")
    requests = []

    def gate(request):
        requests.append(request)
        return ApprovalDecision.allow()

    config = CodingAgentConfig(claude=ClaudeCodePolicy(permission_mode="auto", ask_tools=rules), approval_gate=gate)
    engine = ClaudeCodeEngine(config=config)
    with policy_scope(policy):
        sdk = AgentSdkClient._sdk_options(engine._options([], None))

    expected = compile_claude(policy)["settings"]
    expected["permissions"]["ask"] = list(rules)
    assert json.loads(sdk.settings) == expected
    assert sdk.permission_mode == "default"
    assert sdk.allowed_tools == expected["permissions"]["allow"]
    assert sdk.disallowed_tools == expected["permissions"]["deny"]
    assert "Bash" in sdk.disallowed_tools
    assert sdk.can_use_tool is not None
    assert (await sdk.can_use_tool("Read", {"file_path": str(tmp_path / "file.txt")}, object())).behavior == "allow"
    (request,) = requests
    assert request.name == "Read"


@pytest.mark.parametrize("tool_name", ["Read", "Write"])
async def test_narrowed_child_confines_file_tools_to_its_folder_and_scratch(tmp_path, tool_name):
    grants = {"tool_classes": ["read", "edit"]}
    parent = resolve("edit", TaskGrant(tmp_path, grants, "off", "local"))
    engine = ClaudeCodeEngine(file_roots=[parent.folder])
    with policy_scope(parent), policy_scope(TaskGrant(parent.folder / "sub", grants, "off", "local")) as context:
        child = context.effective_policy
        options = engine._options([], None)

    assert child.scratch_folder == parent.scratch_folder / "sub"
    assert options.file_roots == (str(child.folder), str(child.scratch_folder))

    # Verify that the SDK derives the same roots from the policy even if the caller provides wider options.
    sdk = AgentSdkClient._sdk_options(dataclasses.replace(options, file_roots=(str(parent.folder),)))
    assert tool_name in sdk.tools
    assert tool_name in sdk.allowed_tools
    hook = _pre_tool_use_hook(sdk, tool_name)
    for path in (child.folder / "source.txt", child.scratch_folder / "notes.txt"):
        assert await hook({"tool_name": tool_name, "tool_input": {"file_path": str(path)}}, None, object()) == {}

    for path in (parent.scratch_folder / "sub-other" / "notes.txt", parent.folder / "sibling" / "source.txt"):
        result = await hook({"tool_name": tool_name, "tool_input": {"file_path": str(path)}}, None, object())
        assert result["hookSpecificOutput"]["permissionDecision"] == "deny"


async def test_unverified_policy_and_mismatched_resume_stop_before_transport(tmp_path):
    policy = resolve("read", TaskGrant(tmp_path, {"tool_classes": ["read"]}, "off", "local"))

    def unexpected_transport(**kwargs):
        pytest.fail("an unverified governed launch reached the SDK transport")

    client = AgentSdkClient(transport_factory=unexpected_transport)
    with policy_scope(policy):
        options = ClaudeCodeEngine()._options([], None)
        with pytest.raises(PolicyDenied, match="restrictions have not been verified"):
            await client.run("probe", options=options)
        with pytest.raises(PolicyDenied, match="restrictions have not been verified"):
            async for _ in client.stream("probe", options=options):
                pytest.fail("a denied launch streamed a result")
        with pytest.raises(PolicyDenied, match="active policy did not reach"):
            await client.run("probe", options=ClaudeSdkOptions())

    session_id = "12345678-1234-1234-1234-123456789012"
    client._bind_policy_session(options, session_id)
    changed = dataclasses.replace(policy, revision="changed")
    with pytest.raises(PolicyDenied, match="current policy revision and grant"):
        await client.run("probe", options=dataclasses.replace(options, resume=session_id, effective_policy=changed))
    with pytest.raises(PolicyDenied, match="requires its active policy"):
        await client.run("probe", options=ClaudeSdkOptions(resume=session_id))


async def test_unavailable_canary_makes_the_whole_release_matrix_red(tmp_path, monkeypatch):
    from lazybridge.policy import load_profiles, release_check

    binary = tmp_path / "fixture-cli"
    binary.write_bytes(b"fake-cli")
    monkeypatch.setattr(release_check.subprocess, "check_output", lambda *args, **kwargs: "fixture")

    def unavailable_endpoint():
        raise OSError("fixture endpoint unavailable")

    monkeypatch.setattr(release_check, "_endpoint", unavailable_endpoint)
    report = await release_check.run_claude_check(load_profiles(), tmp_path, binary)
    assert len(report["matrix"]) == 6
    for row in report["matrix"]:
        assert row["status"] == "red"
        assert "fixture endpoint unavailable" in row["probes"]["tool_host_egress"]["detail"]


# ---------------------------------------------------------------------------
# Early session-id reporting (alias binding)
# ---------------------------------------------------------------------------


def test_report_session_id_reads_the_attribute_then_the_init_payload():
    from types import SimpleNamespace

    from lazybridge.engines.claude_code.protocol import ClaudeSdkOptions
    from lazybridge.engines.claude_code.sdk_client import AgentSdkClient

    seen: list[str] = []
    opts = ClaudeSdkOptions(on_session_id=seen.append)

    AgentSdkClient._report_session_id(opts, SimpleNamespace(session_id="from-attr"))
    AgentSdkClient._report_session_id(opts, SimpleNamespace(data={"session_id": "from-data"}))
    AgentSdkClient._report_session_id(opts, SimpleNamespace(data={}))
    AgentSdkClient._report_session_id(opts, SimpleNamespace())

    assert seen == ["from-attr", "from-data"]


def test_report_session_id_without_a_callback_is_a_no_op():
    from types import SimpleNamespace

    from lazybridge.engines.claude_code.protocol import ClaudeSdkOptions
    from lazybridge.engines.claude_code.sdk_client import AgentSdkClient

    AgentSdkClient._report_session_id(ClaudeSdkOptions(), SimpleNamespace(session_id="x"))


def test_report_session_id_swallows_a_failing_callback():
    from types import SimpleNamespace

    from lazybridge.engines.claude_code.protocol import ClaudeSdkOptions
    from lazybridge.engines.claude_code.sdk_client import AgentSdkClient

    def boom(_sid: str) -> None:
        raise RuntimeError("callback exploded")

    AgentSdkClient._report_session_id(ClaudeSdkOptions(on_session_id=boom), SimpleNamespace(session_id="x"))


def test_request_error_carries_the_session_id_when_given():
    from lazybridge.engines.claude_code.sdk_client import ClaudeSdkRequestError

    assert ClaudeSdkRequestError("x").session_id is None
    assert ClaudeSdkRequestError("x", status=500, session_id="sess-1").session_id == "sess-1"


def test_an_early_aclose_of_stream_closes_the_sdk_query_before_returning(monkeypatch):
    # ``async for`` does not close the iterator it leaves early; the engine
    # holds a per-session lock around this stream, so the SDK query must be
    # torn down *inside* aclose(), not whenever the garbage collector gets to it.
    import sys
    import types

    class StreamEvent:
        def __init__(self, event):
            self.event = event

    class ResultMessage:  # never produced here; only needed for the import
        pass

    closed = asyncio.Event()

    async def query(prompt, options, transport, initialize_timeout):
        try:
            yield StreamEvent({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}})
            await asyncio.Event().wait()  # parked, as a live query would be
        finally:
            closed.set()

    module = types.ModuleType("claude_agent_sdk")
    from claude_agent_sdk import AssistantMessage, SystemMessage

    module.AssistantMessage = AssistantMessage
    module.SystemMessage = SystemMessage
    module.ResultMessage = ResultMessage
    module.StreamEvent = StreamEvent
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", module)
    monkeypatch.setattr(AgentSdkClient, "_sdk_options", staticmethod(lambda options: options))

    class Transport:
        _process = None

        def __init__(self, **kwargs):
            pass

        async def connect(self):
            pass

        async def read_messages(self):
            if False:
                yield {}

        async def write(self, data):
            pass

        async def close(self):
            pass

    async def scenario() -> None:
        turn = AgentSdkClient(transport_factory=Transport, query_factory=query).stream("go", options=ClaudeSdkOptions())
        event = await turn.__anext__()
        assert event.text == "hi"
        assert not closed.is_set()
        await turn.aclose()
        assert closed.is_set()

    asyncio.run(scenario())


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "messages, expected",
    [
        ([("init", "sonnet")], "sonnet"),
        ([("init", "sonnet"), ("assistant", "claude-sonnet-5")], "claude-sonnet-5"),
        ([("assistant", "")], None),
        ([], None),
    ],
)
def test_sdk_captures_model_from_messages(monkeypatch, stream, messages, expected):
    from claude_agent_sdk import AssistantMessage, ResultMessage, SystemMessage

    async def fake_query(*args):
        for kind, model in messages:
            if kind == "init":
                yield SystemMessage(subtype="init", data={"model": model})
            else:
                yield AssistantMessage(content=[], model=model)
        yield ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=False,
            num_turns=1,
            session_id="s",
            result="ok",
        )

    monkeypatch.setattr("lazybridge.engines.claude_code.sdk_client._bounded_query", fake_query)
    monkeypatch.setattr(AgentSdkClient, "_sdk_options", staticmethod(lambda options: options))

    async def run():
        client = AgentSdkClient()
        if stream:
            events = [event async for event in client.stream("hi", options=ClaudeSdkOptions())]
            return events[-1].model
        return (await client.run("hi", options=ClaudeSdkOptions())).model

    assert asyncio.run(run()) == expected


@pytest.mark.parametrize("stream", [False, True])
def test_sdk_reads_cache_counters_from_result_usage(monkeypatch, stream):
    from claude_agent_sdk import ResultMessage

    # Shape captured from a Claude Code CLI ``result`` message.
    usage = {
        "input_tokens": 10,
        "cache_creation_input_tokens": 9120,
        "cache_read_input_tokens": 48213,
        "output_tokens": 250,
        "service_tier": "standard",
    }

    async def fake_query(*args):
        yield ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=False,
            num_turns=3,
            session_id="s",
            result="ok",
            total_cost_usd=0.0421,
            usage=usage,
        )

    monkeypatch.setattr("lazybridge.engines.claude_code.sdk_client._bounded_query", fake_query)
    monkeypatch.setattr(AgentSdkClient, "_sdk_options", staticmethod(lambda options: options))

    async def run():
        client = AgentSdkClient()
        if stream:
            return [event async for event in client.stream("hi", options=ClaudeSdkOptions())][-1]
        return await client.run("hi", options=ClaudeSdkOptions())

    out = asyncio.run(run())
    assert out.input_tokens == 10
    assert out.cache_read_input_tokens == 48213
    assert out.cache_creation_input_tokens == 9120
    assert out.cost_usd == 0.0421


def test_subagent_model_does_not_replace_the_main_model():
    from claude_agent_sdk import AssistantMessage

    message = AssistantMessage(content=[], model="claude-haiku", parent_tool_use_id="tool-1")
    assert AgentSdkClient._message_model(message, "claude-sonnet-5") == "claude-sonnet-5"


class TestLongSystemPrompt:
    """A system prompt over the threshold travels as a file, never on the command line.

    Windows caps a command line at 32,767 characters; past that the CLI cannot
    even start and the SDK reports a misleading "Claude Code not found".
    """

    def test_a_short_prompt_stays_a_string(self):
        from lazybridge.engines.claude_code.sdk_client import _system_prompt_via_file

        options = ClaudeSdkOptions(model="sonnet", system_prompt="short")
        with _system_prompt_via_file(options) as cli_options:
            assert cli_options.system_prompt == "short"

    def test_a_long_prompt_is_written_to_a_file_that_is_removed_afterwards(self):
        import os

        from lazybridge.engines.claude_code.sdk_client import (
            SYSTEM_PROMPT_FILE_THRESHOLD,
            _system_prompt_via_file,
        )

        prompt = "Àccènti e regole. " * (SYSTEM_PROMPT_FILE_THRESHOLD // 10)
        options = ClaudeSdkOptions(model="sonnet", system_prompt=prompt)
        with _system_prompt_via_file(options) as cli_options:
            spec = cli_options.system_prompt
            assert spec["type"] == "file"
            with open(spec["path"], encoding="utf-8", newline="") as handle:
                assert handle.read() == prompt
            sdk_options = AgentSdkClient._sdk_options(cli_options)
            assert sdk_options.system_prompt == spec
        assert not os.path.exists(spec["path"])
        assert options.system_prompt == prompt

    def test_run_passes_the_file_and_cleans_up_even_when_the_query_fails(self, monkeypatch):
        import os

        from lazybridge.engines.claude_code.sdk_client import SYSTEM_PROMPT_FILE_THRESHOLD

        seen: dict[str, object] = {}

        async def failing_query(prompt, options, transport, initialize_timeout):
            seen["system_prompt"] = options.system_prompt
            seen["existed"] = os.path.exists(options.system_prompt["path"])
            raise RuntimeError("boom")
            yield  # pragma: no cover - makes this an async generator

        class Transport:
            _process = None

            def __init__(self, **kwargs):
                pass

            async def connect(self):
                pass

            async def read_messages(self):
                if False:
                    yield {}

            async def write(self, data):
                pass

            async def close(self):
                pass

        options = ClaudeSdkOptions(model="sonnet", system_prompt="x" * (SYSTEM_PROMPT_FILE_THRESHOLD + 1))
        with pytest.raises(RuntimeError, match="boom"):
            client = AgentSdkClient(transport_factory=Transport, query_factory=failing_query)
            asyncio.run(client.run("hi", options=options))
        assert seen["existed"] is True
        assert seen["system_prompt"]["type"] == "file"
        assert not os.path.exists(seen["system_prompt"]["path"])


def test_dontask_preapproves_granted_builtin_tools():
    # dontAsk never consults can_use_tool, so granted built-ins need allow rules.
    options = ClaudeSdkOptions(
        permission_mode="dontAsk", builtin_tools=("Read", "WebSearch", "WebFetch"), file_roots=(r"C:\workspace",)
    )
    sdk_options = AgentSdkClient._sdk_options(options)

    assert {"Read", "WebSearch", "WebFetch"} <= set(sdk_options.allowed_tools)
    assert sdk_options.permission_mode == "dontAsk"


def test_dontask_with_gate_does_not_preapprove_write_tools():
    options = ClaudeSdkOptions(
        permission_mode="dontAsk",
        builtin_tools=("WebSearch", "Bash", "Write"),
        approval_gate=lambda _: ApprovalDecision.allow(),
    )
    allowed = AgentSdkClient._sdk_options(options).allowed_tools

    assert "WebSearch" in allowed
    assert "Bash" not in allowed and "Write" not in allowed


def test_default_mode_does_not_add_builtin_allow_rules():
    options = ClaudeSdkOptions(builtin_tools=("WebSearch",))
    assert AgentSdkClient._sdk_options(options).allowed_tools == []


def test_permission_denials_reach_the_tool_observer():
    from types import SimpleNamespace

    from lazybridge.engines.claude_code.sdk_client import _report_permission_denials

    seen = []
    options = ClaudeSdkOptions(permission_mode="dontAsk", tool_observer=lambda k, p: seen.append((k, p)))
    message = SimpleNamespace(
        permission_denials=[{"tool_name": "WebSearch", "tool_input": {"query": "x"}, "tool_use_id": "t1"}]
    )
    _report_permission_denials(options, message)

    assert seen[0][0] == "error"
    assert seen[0][1]["permission_denied"] is True and seen[0][1]["tool_name"] == "WebSearch"


def test_dontask_does_not_broaden_a_narrower_caller_rule():
    options = ClaudeSdkOptions(
        permission_mode="dontAsk",
        builtin_tools=("WebFetch", "WebSearch"),
        allowed_tools=("WebFetch(domain:example.com)",),
    )
    allowed = AgentSdkClient._sdk_options(options).allowed_tools

    assert "WebFetch" not in allowed and "WebFetch(domain:example.com)" in allowed
    assert "WebSearch" in allowed


def test_dontask_with_gate_keeps_non_readonly_extra_tools_behind_the_gate():
    options = ClaudeSdkOptions(
        permission_mode="dontAsk",
        builtin_tools=("Read", "Agent", "Bash"),
        approval_gate=lambda _: ApprovalDecision.deny(),
    )
    allowed = AgentSdkClient._sdk_options(options).allowed_tools

    assert "Read" in allowed and "Agent" not in allowed and "Bash" not in allowed
