"""Standalone stand-in for ``codex app-server``'s JSON-RPC stdio protocol.

Spawned as a real subprocess by ``test_app_server.py`` so
``CodexAppServerClient``'s actual pipe/JSON-RPC read loop is exercised end
to end, without requiring a real, authenticated Codex installation.

The message shapes here were captured from a live ``codex app-server``
(codex-cli 0.148.0): usage arrives only via ``thread/tokenUsage/updated``
notifications, ``turn/completed`` carries no usage and no cost, and the
server numbers its own ``item/tool/call`` requests from 0 with a counter
independent of the client's.

Usage: ``python fake_app_server.py <scenario>`` where scenario is one of
"happy", "turn_failed", "error_notification", "id_collision",
"developer_instructions", "huge_message" or "exit_immediately" (see
``test_app_server.py``), plus the transport-failure scenarios "flaky_startup",
"always_fail_startup", "die_after_thread_start", "flaky_thread_start", "die_after_turn", "stderr_flood_ok" and "stderr_flood_die"
(which take a shared file path as ``argv[2]``).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def read_message() -> dict:
    line = sys.stdin.readline()
    if not line:
        raise SystemExit("fake_app_server: stdin closed unexpectedly")
    return json.loads(line)


def write_message(message: object) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def malformed_approval_item(turn_id: str, item: dict) -> None:
    scope = {"threadId": "thread-1", "turnId": turn_id}
    item_id = "exec-malformed"
    original = {"id": item_id, "type": "commandExecution", "command": "git status", "cwd": "D:/job"}
    write_message({"method": "item/started", "params": {**scope, "item": original}})
    write_message({"method": "item/completed", "params": {**scope, "item": {"id": item_id, **item}}})
    kind = "fileChange" if item.get("type") == "fileChange" else "commandExecution"
    write_message(
        {
            "id": 0,
            "method": f"item/{kind}/requestApproval",
            "params": {**scope, "itemId": item_id, "startedAtMs": 123},
        }
    )
    reply = read_message()
    assert reply == {"id": 0, "result": {"decision": "accept"}}, reply
    write_message(
        {
            "method": "turn/completed",
            "params": {
                "turn": {"id": turn_id, "status": "completed", "items": [{"type": "agentMessage", "text": "done"}]}
            },
        }
    )


def approval_item_context(turn_id: str, *, resume: bool, legacy: bool) -> None:
    scope = {"threadId": "thread-1", "turnId": turn_id}
    command = {
        "id": "exec-command",
        "type": "CommandExecution" if legacy else "commandExecution",
        "cwd": "file:///D:/work/repo",
        "command": ["powershell.exe", "-Command", "git add tests/x.py"]
        if legacy
        else 'powershell.exe -Command "git add tests/x.py"',
    }
    path = r"D:\work\repo\tests\x.py"
    patch = {
        "path": path,
        "kind": {"type": "update", "move_path": r"D:\work\repo\tests\moved.py"},
        "diff": "patch body\n",
    }
    patch_update = {**scope, "itemId": "exec-patch", "changes": [patch]}
    if not resume:
        # A retry approval can arrive after the initial sandboxed attempt ends.
        write_message({"method": "item/started", "params": {**scope, "item": {**command, "command": "git status"}}})
        write_message({"method": "item/completed", "params": {**scope, "item": command}})
        file_item = {
            "id": "exec-patch",
            "type": "FileChange" if legacy else "fileChange",
            "changes": {path: {"type": "add", "content": "patch body\n"}} if legacy else [],
        }
        write_message({"method": "item/started", "params": {**scope, "item": file_item}})
        if not legacy:
            write_message({"method": "item/fileChange/patchUpdated", "params": patch_update})

    requests = [("commandExecution", "exec-command")]
    if not resume:
        requests += [("fileChange", "exec-patch"), ("commandExecution", "unknown")]
    for request_id, (kind, item_id) in enumerate(requests):
        write_message(
            {
                "id": request_id,
                "method": f"item/{kind}/requestApproval",
                "params": {**scope, "itemId": item_id, "startedAtMs": 123, "reason": "Needs approval"},
            }
        )
        if item_id == "exec-patch" and not legacy:
            later_patch = {**patch_update, "changes": [{**patch, "diff": "later patch body\n"}]}
            write_message({"method": "item/fileChange/patchUpdated", "params": later_patch})
        reply = read_message()
        assert reply == {"id": request_id, "result": {"decision": "accept"}}, reply
    write_message({"method": "turn/completed", "params": {"turn": {"id": turn_id, "status": "completed"}}})


def token_usage(input_tokens: int, output_tokens: int, turn_id: str = "turn-1", cached: int = 0) -> dict:
    # ``total`` is cumulative over the THREAD, not the turn (verified live:
    # 15137 after turn 1, 30292 after turn 2), which is why it is tagged with
    # a turn id and why the client subtracts a baseline on a resumed thread.
    return {
        "method": "thread/tokenUsage/updated",
        "params": {
            "threadId": "thread-1",
            "turnId": turn_id,
            "tokenUsage": {
                "total": {
                    "totalTokens": input_tokens + output_tokens,
                    "inputTokens": input_tokens,
                    "cachedInputTokens": cached,
                    "outputTokens": output_tokens,
                    "reasoningOutputTokens": 0,
                },
                "last": {
                    "totalTokens": input_tokens + output_tokens,
                    "inputTokens": input_tokens,
                    "cachedInputTokens": cached,
                    "outputTokens": output_tokens,
                    "reasoningOutputTokens": 0,
                },
                "modelContextWindow": 258400,
            },
        },
    }


def native_review_main() -> None:
    """``review/start``: the typed-target review path.

    Captured from codex-cli 0.148.0: the response carries a ``turn`` exactly
    like ``turn/start``, the findings arrive as ONE ``agentMessage`` in
    ``turn/completed`` (severity-tagged text, not a structured findings array),
    and an inline review streams no ``item/agentMessage/delta`` at all.
    """
    init = read_message()
    assert init["method"] == "initialize", init
    write_message({"id": init["id"], "result": {"userAgent": "fake", "platformOs": "test"}})
    assert read_message()["method"] == "initialized"

    start = read_message()
    assert start["method"] == "thread/start", start
    write_message({"id": start["id"], "result": {"thread": {"id": "thread-1"}}})

    review = read_message()
    assert review["method"] == "review/start", review
    params = review["params"]
    assert params["threadId"] == "thread-1", params
    assert params["target"] == {"type": "baseBranch", "branch": "main"}, params
    # inline only: a detached review completes on ANOTHER thread and raises an
    # approval request the parent never sees (measured — it hung).
    assert params["delivery"] == "inline", params
    write_message(
        {"id": review["id"], "result": {"reviewThreadId": "thread-1", "turn": {"id": "turn-1", "status": "inProgress"}}}
    )
    write_message(token_usage(70, 9))
    write_message(
        {
            "method": "turn/completed",
            "params": {
                "turn": {
                    "id": "turn-1",
                    "status": "completed",
                    "items": [{"type": "agentMessage", "text": "- [P1] Preserve the empty-input result — stats.py:3"}],
                }
            },
        }
    )


def resume_main(scenario: str) -> None:
    """The ``thread/resume`` path: a durable thread being picked up again.

    Mirrors what the live App Server does (captured from codex-cli 0.148.0):
    on resume it replays a ``thread/tokenUsage/updated`` carrying the
    *previous* turn's id and the thread-cumulative total, so this turn's cost
    is only the delta on top of it.
    """
    init = read_message()
    assert init["method"] == "initialize", init
    write_message({"id": init["id"], "result": {"userAgent": "fake", "platformOs": "test"}})
    assert read_message()["method"] == "initialized"

    resume = read_message()
    assert resume["method"] == "thread/resume", resume
    if scenario == "flaky_resume":
        # Dies on the first resume, before any turn; a resume is idempotent.
        marker = Path(sys.argv[2])
        if not marker.exists():
            marker.write_text("spawned")
            sys.exit(4)
        scenario = "resume"
    params = resume["params"]
    assert params["threadId"] == "thread-1", params
    # Everything is re-supplied on resume — the tool callbacks in particular
    # live in this process and cannot be inherited from the one that started
    # the thread.
    assert params["cwd"] is not None, params
    assert params["sandbox"] == "read-only", params
    assert "ephemeral" not in params, params
    # Creation-time only: even if the caller passed thread_source, a RESUME
    # must never resend it — the resumed thread already carries whatever the
    # creating call set, and there is no endpoint to change it after the fact.
    assert "threadSource" not in params, params
    dynamic_tools = params.get("dynamicTools", [])
    assert dynamic_tools, "resume must re-register dynamic tools"
    write_message({"id": resume["id"], "result": {"thread": {"id": "thread-1"}, "model": "gpt-resumed"}})
    # History: 100 in / 20 out already spent on turn-1, before this turn.
    write_message(token_usage(100, 20, turn_id="turn-1"))

    turn_start = read_message()
    assert turn_start["method"] == "turn/start", turn_start

    if scenario == "resume_dies_before_ack":
        # Accepted the request, died before answering it: from outside, "was
        # this turn committed?" is unanswerable — so it must not be retried.
        return

    if scenario == "rejects_the_turn":
        write_message({"id": turn_start["id"], "error": {"code": -32602, "message": "invalid review target"}})
        return

    if scenario == "malformed_error_response":
        write_message({"id": turn_start["id"], "error": json.loads(sys.argv[2])})
        return

    if scenario == "resume_completed_before_ack":
        # OUR completion outrunning its own acknowledgement. Dropping it hangs
        # the call until timeout and then reports a turn that demonstrably
        # finished as "outcome unknown" (reproduced by the Claude reviewer).
        write_message(token_usage(155, 27, turn_id="turn-2"))
        write_message(
            {
                "method": "turn/completed",
                "params": {
                    "turn": {
                        "id": "turn-2",
                        "status": "completed",
                        "items": [{"type": "agentMessage", "text": "resumed answer"}],
                    }
                },
            }
        )
        write_message({"id": turn_start["id"], "result": {"turn": {"id": "turn-2", "status": "inProgress"}}})
        return

    if scenario == "resume_replay_before_ack":
        # The window the ack normally closes: a completion for an OLD turn,
        # replayed before we learn our own turn id.
        write_message(
            {
                "method": "turn/completed",
                "params": {
                    "turn": {
                        "id": "turn-1",
                        "status": "completed",
                        "items": [{"type": "agentMessage", "text": "STALE"}],
                    }
                },
            }
        )

    if scenario == "resume_usage_before_ack":
        # ...and the mirror image: OUR turn's first usage report, arriving
        # before the ack. Counting it as history would undercount the turn.
        write_message(token_usage(140, 24, turn_id="turn-2"))

    write_message({"id": turn_start["id"], "result": {"turn": {"id": "turn-2", "status": "inProgress"}}})

    if scenario == "resume_dies_mid_turn":
        # Accepted the turn, then died: outcome unknown, not retryable.
        return

    if scenario == "resume_stale_turn":
        # A completion for the turn that ran *before* this one. Taking it
        # would hand the caller a previous answer as this call's result.
        write_message(
            {
                "method": "turn/completed",
                "params": {
                    "turn": {
                        "id": "turn-1",
                        "status": "completed",
                        "items": [{"type": "agentMessage", "text": "STALE"}],
                    }
                },
            }
        )

    write_message(token_usage(155, 27, turn_id="turn-2"))
    write_message(
        {
            "method": "turn/completed",
            "params": {
                "turn": {
                    "id": "turn-2",
                    "status": "completed",
                    "items": [{"type": "agentMessage", "text": "resumed answer"}],
                }
            },
        }
    )


def main() -> None:
    scenario = sys.argv[1] if len(sys.argv) > 1 else "happy"
    if scenario == "native_review":
        native_review_main()
        return
    if scenario in (
        "resume",
        "flaky_resume",
        "resume_stale_turn",
        "resume_dies_mid_turn",
        "resume_replay_before_ack",
        "resume_dies_before_ack",
        "resume_usage_before_ack",
        "resume_completed_before_ack",
        "rejects_the_turn",
        "malformed_error_response",
    ):
        resume_main(scenario)
        return

    if scenario == "exit_immediately":
        return

    # Transport-failure scenarios. ``argv[2]`` is a file shared by every spawn
    # of one test run, so a test can count how many children reached a stage.
    if scenario == "flaky_startup":
        marker = Path(sys.argv[2])
        if not marker.exists():
            marker.write_text("spawned")
            sys.stderr.write("startup-boom\n")
            sys.stderr.flush()
            sys.exit(3)
        scenario = "happy"
    if scenario == "always_fail_startup":
        with open(sys.argv[2], "a") as spawns:
            spawns.write("spawn\n")
        sys.stderr.write("startup-boom\n")
        sys.stderr.flush()
        sys.exit(7)
    if scenario == "stderr_flood_ok":
        # Far more than a pipe buffer: blocks here unless the parent drains.
        sys.stderr.write("x" * (600 * 1024) + "\n")
        sys.stderr.flush()
        scenario = "happy"

    init = read_message()
    assert init["method"] == "initialize", init
    write_message({"id": init["id"], "result": {"userAgent": "fake", "platformOs": "test"}})

    initialized = read_message()
    assert initialized["method"] == "initialized", initialized

    thread_start = read_message()
    resume_approval = scenario == "approval_item_context" and thread_start["method"] == "thread/resume"
    reviewer_probe = scenario == "approvals_reviewer"
    expected_method = sys.argv[2] if reviewer_probe else ("thread/resume" if resume_approval else "thread/start")
    assert thread_start["method"] == expected_method, thread_start
    if scenario == "die_after_thread_start":
        # Dies before answering: the client never learns the thread id, so the
        # (possibly persisted, still empty) thread is orphaned either way.
        with open(sys.argv[2], "a") as spawns:
            spawns.write("spawn\n")
        sys.exit(4)
    if scenario == "flaky_thread_start":
        marker = Path(sys.argv[2])
        if not marker.exists():
            marker.write_text("spawned")
            sys.exit(4)
        scenario = "happy"
    params = thread_start["params"]
    # Lock in the enum spelling the real CLI accepts — "readOnly" is
    # rejected live with "unknown variant `readOnly`".
    expected_sandbox = (
        "workspace-write"
        if reviewer_probe
        or scenario in ("command_approval", "approval_item_context", "writable_roots", "two_approvals")
        else "read-only"
    )
    expected_approval = (
        "on-request"
        if reviewer_probe or scenario in ("command_approval", "approval_item_context", "two_approvals")
        else "never"
    )
    assert params["sandbox"] == expected_sandbox, params
    assert params["approvalPolicy"] == expected_approval, params
    if reviewer_probe and sys.argv[3] == "auto_review":
        assert params["approvalsReviewer"] == "auto_review", params
    else:
        assert "approvalsReviewer" not in params, params
    if expected_method == "thread/start":
        assert params["ephemeral"] is True, params
    if scenario == "developer_instructions":
        assert params["developerInstructions"] == "Be concise.", params
    if scenario == "writable_roots":
        assert params["config"] == {
            "sandbox_workspace_write": {"writable_roots": ["C:/repo/.git/worktrees/feature"]}
        }, params
    else:
        assert "config" not in params, params
    dynamic_tools = params.get("dynamicTools", [])
    # threadSource is opt-in: present only when the caller passed one. When
    # present it must carry through unchanged (creation-time analytics tag).
    if "threadSource" in params:
        assert params["threadSource"] == "lazybridge", params
    write_message({"id": thread_start["id"], "result": {"thread": {"id": "thread-1"}, "model": "gpt-effective"}})

    turn_start = read_message()
    assert turn_start["method"] == "turn/start", turn_start
    if scenario == "die_after_turn":
        # The turn reached the child and did its side effect, then it died.
        with open(sys.argv[2], "a") as side_effects:
            side_effects.write("side-effect\n")
        sys.stderr.write("post-submit-boom\n")
        sys.stderr.flush()
        sys.exit(9)
    if scenario == "stderr_flood_die":
        sys.stderr.write("HEAD-MARK" + "x" * (600 * 1024) + "TAIL-MARK\n")
        sys.stderr.flush()
        sys.exit(5)
    turn_id = "turn-2" if resume_approval else "turn-1"
    turn_started_result = {"id": turn_start["id"], "result": {"turn": {"id": turn_id, "status": "inProgress"}}}
    if scenario == "turn_result":
        turn_started_result["result"] = json.loads(sys.argv[2])
    before_ack = sys.argv[3:4] == ["before_ack"]
    if scenario == "extra_message" and before_ack:
        write_message(json.loads(sys.argv[2]))
    if scenario != "id_collision" and not (scenario == "terminal_message" and before_ack):
        # Real ordering: turn/start is acknowledged immediately, long before
        # the turn finishes.
        write_message(turn_started_result)

    if scenario == "terminal_message":
        write_message(json.loads(sys.argv[2]))
        sys.stdin.readline()  # Stay silent until the client tears down.
    elif scenario in ("extra_message", "turn_result", "approvals_reviewer"):
        if scenario == "extra_message" and not before_ack:
            message = json.loads(sys.argv[2])
            write_message(message)
            if sys.argv[3:4] == ["probe"]:
                # Require a later reply to give any incorrectly dispatched
                # callbacks time to run before the turn completes.
                message = {"id": 0, "method": "item/fileChange/requestApproval", "params": {"reason": "probe"}}
                write_message(message)
            if isinstance(message, dict) and isinstance(message.get("id"), (str, int)):
                reply = read_message()
                assert reply == {"id": message["id"], "result": {"decision": "decline"}}, reply
        write_message(
            {
                "method": "turn/completed",
                "params": {
                    "turn": {"id": turn_id, "status": "completed", "items": [{"type": "agentMessage", "text": "done"}]}
                },
            }
        )
    elif scenario == "approval_item_context" and sys.argv[2] == "malformed":
        malformed_approval_item(turn_id, json.loads(sys.argv[3]))
    elif scenario == "approval_item_context":
        approval_item_context(turn_id, resume=resume_approval, legacy=sys.argv[2] == "legacy")
    elif scenario == "command_approval":
        write_message(
            {
                "id": 0,
                "method": "item/commandExecution/requestApproval",
                "params": {
                    "threadId": "thread-1",
                    "turnId": "turn-1",
                    "itemId": "item-1",
                    "command": "C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
                    "cwd": "C:/work/project",
                    "reason": "Inspect the worktree",
                },
            }
        )
        approval = read_message()
        assert approval == {"id": 0, "result": {"decision": "acceptForSession"}}, approval
        write_message(
            {
                "method": "turn/completed",
                "params": {
                    "turn": {
                        "status": "completed",
                        "items": [{"type": "agentMessage", "text": "approved"}],
                    }
                },
            }
        )
    elif scenario in ("happy", "id_collision", "developer_instructions", "writable_roots"):
        if dynamic_tools:
            # Server-side request ids start at 0 and are independent of the
            # client's counter; under "id_collision" this id is deliberately
            # one the client still has in flight (its turn/start).
            call_id = turn_start["id"] if scenario == "id_collision" else 0
            write_message(
                {
                    "id": call_id,
                    "method": "item/tool/call",
                    "params": {
                        "threadId": "thread-1",
                        "turnId": "turn-1",
                        "callId": "exec-1",
                        "namespace": None,
                        "tool": dynamic_tools[0]["name"],
                        "arguments": {"symbol": "AMZN"},
                    },
                }
            )
            tool_response = read_message()
            assert tool_response["id"] == call_id, tool_response
            assert tool_response["result"]["success"] is True, tool_response

        if scenario == "id_collision":
            write_message(turn_started_result)

        write_message(token_usage(42, 3))
        write_message({"method": "item/agentMessage/delta", "params": {"delta": "AMZN is "}})
        write_message({"method": "item/agentMessage/delta", "params": {"delta": "123.45"}})
        write_message(token_usage(55, 7, cached=40))

        write_message(
            {
                "method": "turn/completed",
                "params": {
                    "threadId": "thread-1",
                    "turn": {
                        "id": "turn-1",
                        "status": "completed",
                        "error": None,
                        "items": [{"type": "agentMessage", "text": "AMZN is 123.45", "phase": "final_answer"}],
                    },
                },
            }
        )
    elif scenario == "huge_message":
        # One notification far past StreamReader's 64 KiB default limit —
        # what a real turn sends the moment it reads a large file or a real
        # `git diff`. Without an explicit limit= on the subprocess, readline()
        # raises "Separator is found, but chunk is longer than limit" and the
        # whole turn dies.
        write_message(
            {
                "method": "item/agentMessage/delta",
                "params": {"delta": "x" * (256 * 1024)},
            }
        )
        write_message(
            {
                "method": "turn/completed",
                "params": {
                    "turn": {
                        "status": "completed",
                        "items": [{"type": "agentMessage", "text": "big", "phase": "final_answer"}],
                    }
                },
            }
        )
    elif scenario in {"idle_silence", "idle_steady", "idle_disabled"}:
        count = 5 if scenario == "idle_steady" else 1
        for _ in range(count):
            write_message({"method": "item/started", "params": {"threadId": "thread-1", "turnId": "turn-1"}})
            time.sleep(0.12 if scenario == "idle_steady" else 0.5)
        write_message(
            {"method": "turn/completed", "params": {"turn": {"id": "turn-1", "status": "completed", "items": []}}}
        )
    elif scenario in {"tool_with_chatter", "tool_then_complete", "tool_then_exit"}:
        # A tool call the client takes a long time to answer. The server keeps
        # emitting notifications (chatter), completes the turn, or dies while
        # the call is still unanswered.
        tool_call = {
            "id": 0,
            "method": "item/tool/call",
            "params": {
                "threadId": "thread-1",
                "turnId": "turn-1",
                "callId": "exec-1",
                "namespace": None,
                "tool": dynamic_tools[0]["name"],
                "arguments": {"symbol": "AMZN"},
            },
        }
        final = {
            "method": "turn/completed",
            "params": {
                "threadId": "thread-1",
                "turn": {
                    "id": "turn-1",
                    "status": "completed",
                    "items": [{"type": "agentMessage", "text": "done", "phase": "final_answer"}],
                },
            },
        }
        write_message(tool_call)
        if scenario == "tool_with_chatter":
            # More than any pipe buffer holds: only a drained stdout lets the
            # fake reach the read below.
            for _ in range(4000):
                write_message({"method": "item/agentMessage/delta", "params": {"delta": "x" * 1024}})
            tool_response = read_message()
            assert tool_response["id"] == 0 and tool_response["result"]["success"] is True, tool_response
            write_message(final)
        elif scenario == "tool_then_complete":
            time.sleep(0.2)
            write_message(final)
            time.sleep(30)  # the answer to the tool call never matters
        else:
            time.sleep(0.2)
            sys.stderr.write("child-died-mid-tool\n")
            sys.stderr.flush()
            sys.exit(7)
    elif scenario == "two_approvals":
        # Two overlapping approval requests; each answer must be its own.
        for request_id, reason in ((0, "first"), (1, "second")):
            write_message(
                {
                    "id": request_id,
                    "method": "item/commandExecution/requestApproval",
                    "params": {
                        "threadId": "thread-1",
                        "turnId": "turn-1",
                        "itemId": f"i{request_id}",
                        "reason": reason,
                    },
                }
            )
        answers = {}
        for _ in range(2):
            reply = read_message()
            answers[reply["id"]] = reply["result"]["decision"]
        assert answers == {0: "accept", 1: "decline"}, answers
        write_message(
            {
                "method": "turn/completed",
                "params": {
                    "turn": {"id": "turn-1", "status": "completed", "items": [{"type": "agentMessage", "text": "ok"}]}
                },
            }
        )
    elif scenario == "tool_late_response":
        # Tool call, then the turn completes while it is unanswered. Anything
        # the client writes afterwards is recorded in argv[2].
        write_message(
            {
                "id": 0,
                "method": "item/tool/call",
                "params": {
                    "threadId": "thread-1",
                    "turnId": "turn-1",
                    "callId": "exec-1",
                    "namespace": None,
                    "tool": dynamic_tools[0]["name"],
                    "arguments": {"symbol": "AMZN"},
                },
            }
        )
        time.sleep(0.2)
        write_message(
            {
                "method": "turn/completed",
                "params": {
                    "turn": {"id": "turn-1", "status": "completed", "items": [{"type": "agentMessage", "text": "done"}]}
                },
            }
        )
        with open(sys.argv[2], "a") as late:
            while line := sys.stdin.readline():
                late.write(line)
                late.flush()
    elif scenario == "exit_mid_turn":
        # Acknowledged turn/start, then died without ever sending
        # turn/completed — the path that hangs forever when the client has no
        # request_timeout, unless the reader resolves the completion waiter.
        return
    elif scenario == "turn_failed":
        write_message(
            {
                "method": "turn/completed",
                "params": {"turn": {"status": "failed", "error": {"message": "rate limited"}}},
            }
        )
    elif scenario == "error_notification":
        # A retryable error must not end the run...
        write_message(
            {
                "method": "error",
                "params": {
                    "threadId": "thread-1",
                    "turnId": "turn-1",
                    "willRetry": True,
                    "error": {"message": "transient blip"},
                },
            }
        )
        # ...a terminal one must.
        write_message(
            {
                "method": "error",
                "params": {
                    "threadId": "thread-1",
                    "turnId": "turn-1",
                    "willRetry": False,
                    "error": {"message": "stream disconnected"},
                },
            }
        )
    else:
        raise SystemExit(f"fake_app_server: unknown scenario {scenario!r}")


if __name__ == "__main__":
    main()
