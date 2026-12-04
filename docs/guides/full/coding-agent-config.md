# Coding-agent permissions and approvals

`CodingAgentConfig` combines the LazyBridge approval gate with each runtime's
native controls. Final workflow acceptance is a separate step.

## Profiles and a working writer

```python
from pathlib import Path
from lazybridge import Agent, ClaudeCodeEngine, CodexEngine, CodingAgentConfig, TerminalApprovalGate

repo = str(Path.cwd().resolve())
gate = TerminalApprovalGate()
config = CodingAgentConfig.writer(gate)
writer = Agent(name="writer", engine=ClaudeCodeEngine(
    cwd=repo, file_roots=[repo], config=config, request_timeout=600,
))
reviewer = Agent(name="reviewer", engine=CodexEngine(
    cwd=repo, config=CodingAgentConfig.reviewer(),
))
# Disable push in the checkout before running a Codex auto writer.
codex_writer = Agent(name="codex-writer", engine=CodexEngine(
    cwd=repo, config=config, request_timeout=600,
))
```

| Profile | Claude | Codex | Application tools |
| --- | --- | --- | --- |
| Default config | Derived read/web built-ins, `default` or `dontAsk` selected per run | read-only, never | Preapproved |
| `reviewer()` | Read tools with web disabled | read-only, never | Fail closed without a gate |
| `writer(gate)` | `auto` with `Write`, `Edit`, `Bash`, and explicit ask and deny rules | workspace-write, on-request, `auto_review` | Sent to the gate |
| `writer(gate, auto=False)` | `default`; add `extra_tools` explicitly for writes | workspace-write, on-request, native requests sent to the gate | Sent to the gate |

The default preapproval trusts your Python tools. Native read-only permissions
do not remove side effects from a tool you supplied. Use a profile explicitly
when that distinction matters.

## Automatic writer approvals

`CodingAgentConfig.writer(gate)` defaults to `auto=True`. Claude Code uses
three layers of approval:

1. **Routine actions.** Claude's auto mode can approve file edits, `git add`
   and `git commit` without calling the LazyBridge gate.
2. **Sensitive actions.** `AUTO_ASK` routes `git push`, `gh pr create`,
   `gh pr comment`, `gh pr edit` and `gh issue` to the gate. When Python
   application tools are supplied and preapproval is disabled, an ask rule
   for `mcp__lazybridge` sends their calls to the same gate. With `TieredGate`,
   matching rules and approval cards decide the request. Uncovered requests
   become human tickets.
3. **Best-effort denials.** Claude applies `AUTO_DENY` before `AUTO_ASK`. The deny
   patterns cover `git push --force`, `git push -f`, `git push --force-with-lease`,
   `gh pr merge`, `gh repo delete`, `gh release`, `git remote set-url` and
   `git config`. `web=False` also denies `WebSearch` and `WebFetch`. These are
   command-prefix rules, not a security boundary: reordered flags
   (`git push origin main --force`) do not match them, but every `git push`
   still reaches the gate through `AUTO_ASK`.

Codex uses `workspace-write` and `on-request` with
`approvals_reviewer="auto_review"`. The App Server sends native escalations
to its own reviewer, where LazyBridge approval cards do not apply. Python
tool calls still go to the supplied gate. Disable push in the checkout
before running a Codex auto writer.

When an agent has a `Session`, read completed Codex reviews with
`session.events.query(event_type=EventType.CODEX_AUTO_APPROVAL_REVIEW)`.
Entries include the review and target item IDs, action, status, risk level
and rationale. Oversized actions and rationales are truncated. Unknown or
malformed reviews carry a `malformed` marker.

## Custom policy

```python
from lazybridge import ApprovalDecision, ClaudeCodePolicy, CodexPolicy, CodingAgentConfig

async def approve(request):
    if request.kind == "tool" and request.name in {"project_status", "read_ticket"}:
        return ApprovalDecision.allow()
    return ApprovalDecision.deny(f"Blocked {request.kind}: {request.name}")

config = CodingAgentConfig(
    claude=ClaudeCodePolicy(
        preapprove_application_tools=False,
        extra_tools=("Write", "Edit"),
        setting_sources=(),
    ),
    codex=CodexPolicy(
        sandbox="workspace-write", approval_policy="on-request",
        preapprove_dynamic_tools=False,
    ),
    approval_gate=approve,
)
```

ApprovalRequest carries provider, kind, name, arguments, cwd, reason,
thread_id, turn_id and raw runtime data. Kinds are tool, command, file_change,
permissions and user_input. A sync or async gate returns ApprovalDecision:
allow, allow_for_session, deny or cancel. A direct engine approval_gate conflicts
with a different config gate. No gate means deny when approval is required.

TerminalApprovalGate provides a terminal UI. For durable approvals use the
[core approval extension](../../reference/extensions.md#tiered-approval-gate)
or [LazyTools code bridge](https://tools.lazybridge.com/code-bridge/).
Final diff/release approval is a separate workflow step.

## Native policy fields

| ClaudeCodePolicy | Default | Meaning |
| --- | --- | --- |
| permission_mode | None | Auto-select dontAsk if nothing needs gating, default otherwise. Explicit modes: default, dontAsk, acceptEdits, bypassPermissions, plan, auto. |
| preapprove_application_tools | True | Trust in-process MCP/Python tools without calling the gate. |
| allowed_tools / disallowed_tools | () / () | Preapproval and denial rules; do not expose a missing built-in. |
| ask_tools | () | Rules merged into Claude's `permissions.ask`. The engine requires an approval gate and uses `default` when the selected mode would be `dontAsk`. |
| extra_tools | () | Adds names to the derived built-in set. |
| setting_sources | () | No ambient user/project/local settings by default. |
| auto_compact_window | None | Per-agent context window used to bring compaction forward. |

File roots belong to ClaudeCodeEngine and constrain file hooks, including
Read/Glob/Grep/Write/Edit/NotebookEdit. Bash is outside that confinement, so
granting Bash or another unconfined built-in requires an approval gate.
Permissive permission modes do not bypass the engine's file-root hook.

| CodexPolicy | Default | Meaning |
| --- | --- | --- |
| sandbox | read-only | read-only, workspace-write or danger-full-access. |
| approval_policy | never | never, on-request or untrusted. |
| approvals_reviewer | user | auto_review routes native approvals to Codex's reviewer and requires an approval policy that permits escalation. |
| preapprove_dynamic_tools | True | Trust Python tools independently of native sandbox. |
| writable_roots | None | Extra absolute paths additive to cwd under workspace-write; ignored by other sandbox modes. |
| web_search | None | Runtime default, or disabled/cached/indexed/live per subprocess. |
| auto_compact_token_limit | None | Per-process token count that triggers compaction. |

Git worktrees may need explicit access to their shared Git metadata outside
cwd for add/commit. The caller resolves those paths; LazyBridge does not infer
Git topology or authorize unrelated workspaces.

## Provider mapping

| Shared concern | Claude Code | Codex |
| --- | --- | --- |
| Native filesystem boundary | Engine file_roots hooks and built-in selection | Runtime sandbox and optional writable_roots |
| Approval mode | permission_mode | approval_policy |
| Expose more native tools | extra_tools | Native tools governed by sandbox/runtime |
| Trust application tools | preapprove_application_tools; native allowed_tools rules | preapprove_dynamic_tools |
| Best-effort denial | disallowed_tools and gate | Sandbox restrictions and gate |
| Human callback | SDK `can_use_tool`, including `ask_tools` matches | App Server native approval requests with the `user` reviewer, and dynamic tool callbacks |
| Ambient configuration | Explicit setting_sources | Runtime config plus thread/per-process overrides |
| Compaction | auto_compact_window | auto_compact_token_limit |

Claude permission_mode=None selects dontAsk when nothing needs gating and
default when built-ins or an approval policy need callbacks. Pin a mode only
when you intend to override that choice. Granting a built-in is distinct from
preapproving it; an allowed_tools rule cannot expose a tool absent from the set.

Production UIs can implement a sync or async ApprovalGate backed by a web form,
bot, policy service or durable queue. Preserve native request identifiers and
the normalized arguments in the decision record. A grant for a runtime action
does not approve the complete diff, a merge or a publish operation.

## Native web search per agent

```python
from lazybridge import CodexEngine, CodexPolicy, CodingAgentConfig

research_config = CodingAgentConfig(codex=CodexPolicy(
    web_search="live", preapprove_dynamic_tools=True,
))
research_engine = CodexEngine(config=research_config)
```

None keeps the runtime default. disabled/cached/indexed/live are accepted
policy values; actual support is runtime-dependent. The adapter forwards
web_search as a per-process -c override instead of editing the user's global
config. Preapproving Python tools is independent of native web access.

## Grant scope and compaction

Generic allow_for_session grants live on the LazyBridge Session, scoped by
(provider, agent_name) and action kind/name. Command grants also fingerprint
a usable arguments.command string; commands without one are not cached.
Native permission requests go to the gate, and the runtime scopes each grant
to the subset the gate returns.
Without a Session, grants last only for that run. allow is single-use.
This cache does not persist through a process restart or native transcript.
Gates that manage their own narrower scope can set manages_session_grants=True.
TieredGate uses its own cwd/policy-fingerprint scope and audit trail.

```python
from lazybridge import ClaudeCodePolicy, CodexPolicy, CodingAgentConfig

claude_config = CodingAgentConfig(claude=ClaudeCodePolicy(auto_compact_window=140_000))
codex_config = CodingAgentConfig(codex=CodexPolicy(
    web_search="live", auto_compact_token_limit=140_000,
))
```

Claude's window becomes CLAUDE_CODE_AUTO_COMPACT_WINDOW. The effective threshold
cannot exceed the model's actual context window. Codex's trigger becomes
model_auto_compact_token_limit in per-process -c overrides, alongside web_search.
These numbers have different semantics: Claude's value is a context window
that can bring compaction forward; Codex's value is a token trigger for
summarization. Copying a number from one field to the other does not establish
equivalent behavior. Runtime defaults may be preferable for a short-lived run.
Claude's per-process environment override avoids inheriting personal settings
merely to supply a compaction window. Codex's -c override affects only its
App Server subprocess. Neither changes the user's global configuration. Codex model_context_window
is not exposed. LLMEngine uses its own turns/tools/deadlines, with no native
history-compaction knob.

## Granting write tools without implying confinement

The auto writer exposes Claude `Write`, `Edit` and `Bash`. Add those tools
through `extra_tools` for a strict writer that needs them. File-tool hooks enforce
file_roots even in permissive modes; they cannot confine arbitrary shell code.
The constructor requires a gate for unconfined built-ins rather than claiming
that a path allowlist makes Bash safe.

Generic session grants separate providers and agent names even if they share
an engine instance or Session. They are not persisted native permissions.
For a file-specific or argument-specific approval, prefer a gate that owns
narrower scope rather than a broad tool-name session grant.

See [coding agents](coding-agents.md#privileges-a-four-tier-policy) and
[Claude Code writes, Codex reviews](claude-writes-codex-reviews.md).
