# Coding engines: ClaudeCodeEngine and CodexEngine

Read when an Agent must run through the locally authenticated Claude Code or
Codex runtime: reviewers, writers, durable conversations, approvals, quota.
Source of truth: `lazybridge/engines/claude_code/`, `lazybridge/engines/codex/`,
`lazybridge/engines/coding.py`, `lazybridge/engines/sessions.py`; docs
`docs/guides/full/{coding-agents,coding-agent-config,claude-code-engine,codex-engine,session-registry,claude-writes-codex-reviews}.md`.
For background writers and job records see `extensions.md` (delegation).

## Same Agent contract, different runtime

```python
from lazybridge import Agent, ClaudeCodeEngine, CodexEngine, LLMEngine, Memory, Session, Store

state = dict(tools=[project_status], memory=Memory(), store=Store(), session=Session())
claude = Agent(name="claude", engine=ClaudeCodeEngine(), **state)
codex = Agent(name="codex", engine=CodexEngine(), **state)
api = Agent(name="api", engine=LLMEngine("gpt-6.2-sol"), **state)
```

| | `ClaudeCodeEngine` | `CodexEngine` |
|---|---|---|
| Transport | Claude Agent SDK (`pip install "lazybridge[claude-code]"`) | `codex app-server` JSON-RPC over stdio (no Python extra; CLI found via `CODEX_BIN`, `PATH`, Windows desktop-app dirs, newest stable wins) |
| Python tools | in-process MCP adapter | App Server dynamic tools |
| Default native access | `WebSearch`/`WebFetch` (`web=True`), `Read`/`Glob`/`Grep` under `cwd`/`file_roots` | read-only sandbox |
| Writes | only via `ClaudeCodePolicy(extra_tools=("Write","Edit","Bash"))` + policy | `sandbox="workspace-write"` (+ `writable_roots`) |
| Model default | `"sonnet"` (aliases `opus`/`haiku` or full ids) | runtime-configured (`model=None`), passed through unvalidated |
| Effort | `reasoning_effort` validated (low/medium/high/xhigh/max), `thinking` (adaptive/disabled/int budget), `fallback_model` | `reasoning_effort` passed through; no `thinking` |
| Durable history | `persist_session=True` / `session_id=` | `persist_thread=True` / `thread_id=` |
| Named continuity | `session_alias=` / `session_registry=` | same |
| Structured output | native SDK `output_format` | native `outputSchema` when the schema is OpenAI-strict representable, else prompt priming + Agent repair |
| Cost | SDK-reported | `cost_usd` is always 0.0 (no price in RPC) — not "free" |
| Quota | `await engine.usage()` parses `/usage` prose (spends a small turn) | `lazybridge.engines.codex.usage.fetch_codex_usage()` (no turn) |
| Labels on disk | `tag="lazybridge"` on new durable sessions | `thread_source="lazybridge"` + `originator=lazybridge` |

Shared knobs: `cwd`, `system`, `config`, `approval_gate`, `request_timeout`
(120 s, whole run incl. retries), `stream_idle_timeout` (90 s), `max_retries`,
`retry_delay`, `tool_timeout`, `client` (inject a fake transport in tests).
Claude only: `max_turns` (20), `initialize_timeout` (120 s, SDK start), `file_roots`, `web`, `session_mode`
(`"memory"`/`"runtime"`), `session_name` (runtime-mode slot label, not an
alias). Codex only: `review_target`, `thread_source`.

## Permission profiles (`CodingAgentConfig`)

| Profile | Claude | Codex | Python application tools |
|---|---|---|---|
| default `CodingAgentConfig()` | read/web built-ins, `default` or `dontAsk` selected per run | read-only, approval `never` | preapproved |
| `CodingAgentConfig.reviewer()` | read, web disabled, no write extras | read-only, `never`, web search disabled | fail closed without a gate |
| `CodingAgentConfig.writer(gate)` | `auto` with `Write`/`Edit`/`Bash` and explicit ask and deny rules | `workspace-write`, `on-request`, `auto_review` | sent to the gate |
| `CodingAgentConfig.writer(gate, auto=False)` | `default`; add `extra_tools` explicitly for writes | `workspace-write`, `on-request`, native requests sent to the gate | sent to the gate |

Both profiles default to `web=False`. Opt in explicitly with
`CodingAgentConfig.reviewer(web=True)` or `CodingAgentConfig.writer(gate, web=True)`:
Claude removes the `WebSearch`/`WebFetch` deny rules and Codex selects live web
search. Claude's profile deny rules apply even with `ClaudeCodeEngine(web=True)`;
the engine's `web=False` still omits those tools when the profile opts in.
The compatibility profile `CodingAgentConfig()` and the bare
`ClaudeCodeEngine` constructor retain their existing web defaults.

### Automatic writer approvals

`CodingAgentConfig.writer(gate)` defaults to `auto=True`. Claude Code uses
three layers of approval:

1. **Routine.** Claude auto mode can approve file edits, `git add` and
   `git commit` without calling the gate.
2. **Sensitive.** The `AUTO_ASK` rules send `git push`, PR creation, comments
   and edits, and `gh issue` to the gate. With preapproval disabled, an ask
   rule for `mcp__lazybridge` sends Python application tool calls to the same
   gate. `TieredGate` applies rules and approval cards. Uncovered requests
   become human tickets.
3. **Best-effort denial.** Claude evaluates `AUTO_DENY` before `AUTO_ASK`. Deny rules
   cover the configured force-push patterns, PR merges, repository deletion,
   releases, remote URL changes and Git configuration. `web=False` also
   denies `WebSearch` and `WebFetch`. Prefix rules are not a security
   boundary (reordered flags slip past them); every `git push` still reaches
   the gate through `AUTO_ASK`.

The Codex App Server sends native escalations to its own `auto_review`
reviewer, where LazyBridge approval cards do not apply. Python tool calls
still go to the gate. Disable push in the checkout before running a Codex
auto writer. With an attached `Session`, query completed reviews through
`session.events.query(event_type=EventType.CODEX_AUTO_APPROVAL_REVIEW)`.

### Explicit policies

```python
from lazybridge import Agent, ClaudeCodeEngine, ClaudeCodePolicy, CodexEngine, CodingAgentConfig, TerminalApprovalGate

gate = TerminalApprovalGate()  # dev only; production: TieredGate
claude_writer = Agent(
    name="writer",
    engine=ClaudeCodeEngine(
        cwd=repo,
        file_roots=[repo],
        web=False,
        request_timeout=None,
        config=CodingAgentConfig(
            claude=ClaudeCodePolicy(
                permission_mode="default", preapprove_application_tools=False, extra_tools=("Write", "Edit", "Bash")
            ),
            approval_gate=gate,
        ),
    ),
)
codex_reviewer = Agent(
    name="reviewer",
    engine=CodexEngine(
        cwd=repo,
        config=CodingAgentConfig.reviewer(),
        request_timeout=None,
    ),
)
```

Policy fields. `ClaudeCodePolicy`: `permission_mode` (None = auto `dontAsk` /
`default`), `preapprove_application_tools=True`, `allowed_tools`,
`disallowed_tools`, `ask_tools`, `extra_tools`, `setting_sources=()` (no ambient
settings), `auto_compact_window`. `CodexPolicy`: `sandbox` (`read-only` /
`workspace-write` / `danger-full-access`, kebab-case), `approval_policy`
(`never` / `on-request` / `untrusted`), `approvals_reviewer` (`user` /
`auto_review`; normalised to `user` when the policy is `never`), `preapprove_dynamic_tools=True`,
`writable_roots` (needed when `cwd` is a git worktree: the index lives under
the main repo's `.git/worktrees/<name>`), `web_search`
(`disabled`/`cached`/`indexed`/`live`, per-process `-c`), `auto_compact_token_limit`.

Rules that bite:

- Use `extra_tools` to expose write tools in a custom or strict Claude writer.
  `allowed_tools` can preapprove tools the model already has.
- `ask_tools` merges into Claude's `permissions.ask` and requires an approval
  gate at engine construction. Explicit asks use `default` when the selected
  permission mode would be `dontAsk`.
- `file_roots` confine file hooks only. `Bash` (or any unconfinable built-in)
  without an approval gate is refused at construction (`ValueError`).
- The `PreToolUse` confinement hook covers `Read`/`Glob`/`Grep`/`Edit`/`Write`/
  `NotebookEdit`, including notebook edits passed via `notebook_path`. It checks
  the first non-empty `file_path`, `notebook_path`, or `path` (otherwise `cwd`)
  against `file_roots`, even under allow rules or permissive permission modes.
  Since 1.11.2 it also checks `Glob` patterns and `Grep` `glob` filters, and
  refuses arguments that start with `~` or contain environment-variable forms.
- Codex inherits the user's `CODEX_HOME` config: every MCP server it lists and
  keys such as `notify` or hooks. For a confined reviewer, disable each listed
  MCP server with a complete table (`enabled=false` plus its transport) or use
  a dedicated `CODEX_HOME`; a partial table fails with `invalid transport`.
  Check with `codex mcp list --json`.
- Native read-only sandboxes do not sandbox your Python tools.
- `ApprovalRequest` (provider, kind = tool/command/file_change/permissions/
  user_input, name, arguments, cwd, reason, thread_id, turn_id, raw) →
  `ApprovalDecision.allow()` / `allow_for_session()` / `deny(reason)` /
  `cancel()`. Sync or async `ApprovalGate`. No gate when approval is needed
  means deny. A direct `approval_gate=` that differs from `config`'s conflicts.
- `ApprovalRequest.display_arguments` (1.11.2) carries what a human needs to
  decide: for Codex, the announced item's command and directory, or each file
  path with change type and SHA-256 (never the patch text); an unknown item
  shows an explicit marker. Show it in prompts; write rules against
  `arguments` / `raw`, never against the display copy.
- Compound shell commands: `lazybridge.ext.approval.split_command` (1.11.0)
  splits a command into segments for policy checks. `TieredGate` sends
  unsupported shapes (substitutions, here-docs, quoted separators, file
  redirections) to a human every time; no rule matches them by whole text.
  Claude's stream idle timer pauses while a decision is pending.
- `allow_for_session` grants live on the LazyBridge `Session`, keyed by
  (provider, agent name, kind, name[, command]); not persisted. Use
  `lazybridge.ext.approval.TieredGate` for scoped, audited four-tier policy.
- Since 1.5.0 `LLMEngine(approval_gate=...)` exists too, so swapping a coding
  engine for an API engine keeps the safety layer.
- Approving runtime actions never approves the final diff, merge or publish.

## Durable conversations and aliases

```python
from lazybridge import Agent, CodexEngine, SessionRegistry

registry = SessionRegistry()  # ~/.lazybridge/sessions.json or $LAZYBRIDGE_SESSIONS_FILE
engine = CodexEngine(cwd=repo, session_alias="reviewer", session_registry=registry)
Agent(name="reviewer", engine=engine)("Remember the word PINEAPPLE.")
print(engine.thread_id)  # native id, bound to the alias
```

- Default runs are ephemeral and **cannot** be resumed later; choose
  persistence before the first turn.
- Registry key is `(kind, scope, name)`: kind `codex`/`claude`, scope the
  resolved cwd. Same alias in two repos or two engines = two conversations.
  Names: ASCII letter first, then letters/digits/`_.-`, max 64 chars.
- Explicit `thread_id=` / `session_id=` wins and rebinds the alias. API:
  `resolve`, `bind`, `rename`, `forget`, `entries`;
  `default_session_registry()` / `set_default_session_registry()` in
  `lazybridge.engines`.
- On resume the engine stops prepending `Memory`; explicit `context=` and
  `sources=` still flow. Runs/streams serialize per engine, alias and id on
  the running event loop; there is **no cross-loop or cross-process transcript lock**.
- Claude `session_mode="runtime"` parks the id on one LazyBridge `Session`
  (process-local); it is not a substitute for the registry.

## Native review (Codex)

`CodexEngine(review_target={"type": "uncommittedChanges"})` (or
`{"type": "baseBranch", "branch": "main"}`, `{"type": "commit", "sha": ...}`)
runs the App Server `review/start` harness: severity-tagged findings with
file:line. The Agent's prompt is **not** sent. Pair with
`persist_thread=True` and follow up with a new engine on that `thread_id`
without `review_target`. For a `verify=` judge use an ordinary prompted agent.

## Collaboration patterns

- Writer/reviewer across runtimes: `Agent(engine=ClaudeCodeEngine(...),
  verify=codex_reviewer, max_verify=3)`; exhaustion returns the last draft
  without approval.
- Second opinion panel: `Agent.parallel(claude_reviewer, codex_reviewer)`
  (labelled join, not consensus).
- Coding agents nest anywhere: `tools=[...]`, `Agent.chain`, `Plan` steps.

## Failures and retries

- Both Codex errors live in `lazybridge.engines.codex.app_server`.
- `CodexTransportError` (a `ConnectionError`) carries phase, PID, return
  code and a 16 KiB stderr tail. Startup and pre-turn `thread/start` /
  `thread/resume` failures are retried once; nothing after a turn was sent
  is replayed.
- `CodexTurnUncertain`: a durable turn may already have run tools. Resume and
  inspect before deciding; never blindly replay side effects.
- Missing CLI/executable is permanent, not transient.

### Defaults to change in real runs

Consumers of coding engines should set `request_timeout=None` (or at least
`1800` seconds) for real repository work. The default `120` seconds covers the
whole run including retries and backoff, rather than each attempt separately.
Align any MCP host timeout with that budget too. This is consumer guidance;
the engine timeout defaults are unchanged.

## Coding model translation

`lazybridge.model_tiers.MODEL_TIERS` maps small Haiku/Luna, mid
Sonnet/Terra, high Opus/Sol and top Fable/Astra. `translate_model(model,
to)` translates recognized opposite-family names to the target ladder:
`translate_model("sonnet", "codex")` returns `gpt-6.1-terra`, and
`translate_model("gpt-6.2-sol", "claude_code")` returns
`claude-opus-5-5`. CodexEngine and ClaudeCodeEngine apply this at construction.
Recognition uses Claude aliases or `claude-*` IDs containing a tier marker,
and `gpt-*` IDs ending in a tier marker, so even an older recognized ID can
translate. Names outside the recognized ladder and `None` pass through;
same-family names also pass through. Validate explicit pins when exact model
identity matters. This is separate from provider catalogue and bridge routing tiers.

## Async repository jobs with LazyTools

Use `ClaudeCodeEngine` or `CodexEngine` inside a Python program. For long or
background repository work from an assistant, especially work needing human
approvals, use the detached LazyTools code bridge. Install MCP support with:

```sh
pip install "lazytoolkit[mcp] @ git+https://github.com/selvaz/LazyTools@v0.17.2"
```

The distribution is `lazytoolkit`, imported as `lazytools`; never install the
PyPI placeholder. For `--engine claude` or `--tier`, also install the `engines`
extra from the same tag (use `lazytoolkit[mcp,engines]`).

```sh
lazytools-code-bridge run --detach --tier writing --cwd REPO --task @brief.md --session writer --json
lazytools-code-bridge pending --json
lazytools-code-bridge approve APPROVAL_ID
lazytools-code-bridge wait JOB_ID --timeout 180
lazytools-code-bridge result JOB_ID --json
```

Retain the returned job ID; poll `pending` while waiting and approve only
authorized tickets, or use `reject APPROVAL_ID --reason "..."`. A waiter timeout
does not cancel the worker. `--session` names durable native history scoped to
the repository and engine; native histories do not migrate between engines.
Tiers `basic`, `writing`, `thinking`, `critical` route by quota; alternatively
choose `--engine codex` or `--engine claude`. Inspect results and verify the
repo independently. See the [bridge guide](https://tools.lazybridge.com/code-bridge/)
for setup, routing and lifecycle details.

Practice that held on real jobs: give a writer a full clone, not a linked git
worktree; write the brief with the headings Goal / Context / Constraints /
Done when / Report and ask for a first commit within minutes (a timed-out turn
continues only after committed progress); after a native crash
(`0xC0000409`) check `git status` and relaunch with a new `--session`; watch
`pending` and job state with one monitor from the moment you launch.

## Outside LazyBridge

Detached repository jobs, approval tickets in chat, quota-aware model routing
and named code sessions for an assistant are LazyTools features
(`lazytools-code-bridge`, `lazytools.routing`, the MCP `code_*` tools); see
<https://tools.lazybridge.com/code-bridge/>.
