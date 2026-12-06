"""Exercise ticket creation, source fidelity, and the boundary with rebirth."""

import io
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import matthewcode
from src import commands, connections, history, rebirth, session_file_generation as generation, tools
from src.loop_detection import LoopDetector
from src.session_file import SESSION_FILE_MESSAGE_NAME, WORK_HEADING, session_file_message


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for module in (matthewcode, history):
        monkeypatch.setattr(module, "HISTORY_DIR", str(tmp_path / "history"))
    monkeypatch.setattr(history, "SESSION_DIR_KEY", str(tmp_path))
    monkeypatch.setattr(connections, "_providers_help_text", lambda: "")
    monkeypatch.setattr(connections, "load_providers", lambda name: None)
    command = next(c for c in commands.COMMANDS if c.run is commands.cmd_session_generate_file)
    ctx = matthewcode.create_context(SimpleNamespace(resume_name="1234", verbose=False, yes=True))
    return ctx, f"/{command.flag_command[0]}", tmp_path / "1234.md"


def model_reply(monkeypatch, data):
    generate = Mock(return_value=SimpleNamespace(text=json.dumps(data)))
    monkeypatch.setattr(generation, "generate_completion", generate)
    return generate


@pytest.mark.parametrize("pieces", [[[3, 7]], [[3], [4], [6], [7]]])
def test_pasted_ticket_from_stdin_is_copied_verbatim(session, monkeypatch, pieces):
    ctx, command, path = session
    body = "Preserve `{{session_name}}` and !`echo literal`.  \r\n\r\n- Detail\r\n  - More  "
    paste = "# GH-42 Keep spacing!\r\n\r\nDescription:\r\n" + body
    monkeypatch.setattr(sys, "stdin", io.StringIO(command + "\r\n" + paste))
    monkeypatch.setattr(connections.LLMConnection, "get", lambda name: object())
    model = model_reply(monkeypatch, {"tag": "GH-42", "title": {"source": 1, "lines": [1, 1]},
                                      "description": [{"source": 1, "lines": span} for span in pieces]})
    session_flag = next(c.flag_command[0] for c in commands.COMMANDS if c.run is commands.cmd_session
                        and not c.one_shot)
    prompt_flag = next(c.flag_command[0] for c in commands.COMMANDS if not c.is_command)
    assert matthewcode.main([f"--{session_flag}", ctx.session_name, f"--{prompt_flag}", "-"]) == 0
    expected = f"# GH-42 Keep spacing!\n\n## Description\n\n{body}\n\n{WORK_HEADING}\n"
    assert path.read_bytes() == expected.encode()
    snapshot, = [m for m in history.load_history(ctx.history_file) if m.get("name") == SESSION_FILE_MESSAGE_NAME]
    assert snapshot["content"].endswith(expected)
    assert model.call_count == 1
    assert json.loads(model.call_args.args[1][1]["content"])["sources"][0]["lines"]["7"] == "  - More  "


def test_from_previous_conversation_preserves_pre_expansion_input(session, monkeypatch):
    ctx, command, path = session
    class Response:
        text, tool_calls, prompt_tokens = "Acknowledged.", [], 1
        def __iter__(self):
            return iter([])
    chat = Mock(return_value=Response())
    ctx.client = SimpleNamespace(chat=chat)
    raw = "Keep {{session_name}} literal"
    commands.handle_input(raw, ctx, interactive=False)
    sent = chat.call_args.args[0][-1]
    assert sent["content"].strip() == "Keep 1234 literal"
    assert history.RAW_USER_INPUT not in sent
    ctx = matthewcode.create_context(ctx.args)
    ctx.messages.append({"role": "user", "name": "project_file", "content": "Project context only."})
    model = model_reply(monkeypatch, {"title": "Keep template placeholders",
                                      "description": [{"source": 1, "lines": [1]}]})
    commands.handle_input(command, ctx, interactive=False)
    assert ctx.exit_code == 0 and raw in path.read_text()
    sources = json.loads(model.call_args.args[1][1]["content"])["sources"]
    assert sources == [{"source": 1, "lines": {"1": raw}}]
    assert ctx.messages[1]["name"] == SESSION_FILE_MESSAGE_NAME


def test_previous_ticket_with_separate_tag_and_inline_fields(session, monkeypatch):
    ctx, command, path = session
    ctx.messages.extend([{"role": "user", "content": "ISSUE-77\nTitle: Preserve  case?\nDescription: Keep cAsE."},
                         {"role": "assistant", "content": "I already changed the importer."}])
    model_reply(monkeypatch, {"tag": "ISSUE-77", "title": {"source": 1, "lines": [2]},
                              "description": {"source": 1, "lines": [3]}})
    commands.handle_input(command, ctx, interactive=False)
    assert ctx.exit_code == 0
    assert path.read_text() == f"# ISSUE-77 Preserve  case?\n\n## Description\n\nKeep cAsE.\n\n{WORK_HEADING}\n"


def test_repeated_quotations_keep_the_original_gap(session, monkeypatch):
    ctx, command, path = session
    item = {"source": 1, "quote": "- A repeated item."}
    model_reply(monkeypatch, {"title": "Keep both items", "description": [item, item]})
    body = "- A repeated item.\n- A repeated item."
    commands.handle_input(command + "\n" + body, ctx, interactive=False)
    assert ctx.exit_code == 0 and body in path.read_text()


def test_repeat_revision_and_rebirth_preserve_each_others_sections(session, monkeypatch, rebirth_timestamp):
    ctx, command, path = session
    previous = b"# GH-42 Old title\r\n\r\n## Description\r\n\r\nOriginal.  \r\n\r\n## Criteria\r\n\r\n- A\r\n\r\n"
    progress = WORK_HEADING.encode() + b"\r\n\r\n> First update.\r\n\r\n## Notes\r\n\r\nPrivate notes.\r\n"
    path.write_bytes(previous + progress)
    model = model_reply(monkeypatch, {"title": "New title"})
    commands.handle_input(command, ctx, interactive=False)
    model.assert_not_called()
    assert path.read_bytes() == previous + progress

    def revise(client, messages):
        assert "First update" not in messages[-1]["content"]
        assert "## Criteria" in json.loads(messages[-1]["content"])["current_goal"]["description"]
        with session_file_message(ctx.session_name, summary="Concurrent update."):
            pass
        return SimpleNamespace(text=json.dumps({"title": "New title"}))
    model.side_effect = revise
    commands.handle_input(command + " --revise Change the title", ctx, interactive=False)
    revised = path.read_bytes()
    assert ctx.exit_code == 0
    stamp = f"### {rebirth_timestamp}\r\n\r\n".encode()
    assert revised == (previous + progress).replace(b"Old title", b"New title").replace(
        b"## Notes", stamp + b"> Concurrent update.\r\n\r\n## Notes")
    assert ctx.messages[1]["content"].endswith(revised.decode())

    ctx.messages.extend([{"role": "user", "content": "Check the note."},
                         {"role": "assistant", "content": "Checked."}])
    monkeypatch.setattr(rebirth, "generate_completion", lambda *a: SimpleNamespace(text="Checked the note."))
    commands.cmd_rebirth(ctx, "")
    assert path.read_bytes() == revised.replace(b"## Notes", stamp + b"> Checked the note.\r\n\r\n## Notes")


@pytest.mark.parametrize("case", ["unnamed", "no input", "missing for revision", "no change supplied",
                                 "unknown format", "invalid quote", "invalid range", "unclear", "empty reply"])
def test_unsuccessful_generation_preserves_files(session, monkeypatch, case):
    ctx, command, path = session
    argument = " Ticket text"
    model = model_reply(monkeypatch, {"title": "Ticket", "description": {"source": 1, "quote": "absent"}})
    if case == "unnamed":
        ctx.session_name = None
    elif case == "no input":
        argument = ""
    elif case == "missing for revision":
        argument = " --revise New goal"
    elif case in ("no change supplied", "unknown format"):
        path.write_text("A hand-written ticket.\n")
        argument = " --revise" if case == "no change supplied" else " --revise New goal"
    elif case == "invalid range":
        model.return_value.text = '{"title":"Title","description":{"source":1,"lines":[1,9]}}'
    elif case == "unclear":
        model.return_value.text = '{"question":"What is the goal?"}'
    elif case == "empty reply":
        model.return_value.text = ""
    before = path.read_bytes() if path.exists() else None
    commands.handle_input(command + argument, ctx, interactive=False)
    assert ctx.exit_code == 1
    assert (path.read_bytes() if path.exists() else None) == before
    assert model.call_count == int(case in ("invalid quote", "invalid range", "unclear", "empty reply"))


@pytest.mark.parametrize("revision", [False, True])
def test_history_failure_rolls_back_ticket(session, monkeypatch, revision):
    ctx, command, path = session
    before = f"# Ticket\n\n## Description\n\nOriginal.\n\n{WORK_HEADING}\n\n> Saved.\n"
    if revision:
        path.write_text(before)
    model_reply(monkeypatch, {"title": "Changed", "description": "Updated requirement."})
    monkeypatch.setattr(generation, "save_history", Mock(side_effect=OSError("disk full")))
    commands.handle_input(command + (" --revise" if revision else "") + " New goal", ctx, interactive=False)
    assert ctx.exit_code == 1
    assert (path.read_text() if path.exists() else None) == (before if revision else None)
    assert all(m.get("name") != SESSION_FILE_MESSAGE_NAME for m in ctx.messages)


def test_file_created_during_generation_wins(session, monkeypatch):
    ctx, command, path = session
    def racing_writer(*args):
        path.write_text("Human ticket")
        return SimpleNamespace(text='{"title":"Title","description":"Description."}')
    monkeypatch.setattr(generation, "generate_completion", racing_writer)
    commands.handle_input(command + " Generate this ticket", ctx, interactive=False)
    assert ctx.exit_code == 1 and path.read_text() == "Human ticket"


def test_revise_description_copies_inline_quotation_and_preserves_progress(session, monkeypatch):
    ctx, command, path = session
    goal = b"# Old heading\r\n\r\n## Description\r\n\r\n"
    progress = f"{WORK_HEADING}\r\n\r\n> Résumé  \r\n".encode()
    path.write_bytes(goal + b"Original.\r\n\r\n" + progress)
    model_reply(monkeypatch, {"description": {"source": 1, "quote": "Keep the original  spacing!"}})
    commands.handle_input(command + " --revise Description: Keep the original  spacing!", ctx, interactive=False)
    assert ctx.exit_code == 0
    assert path.read_bytes() == goal + b"Keep the original  spacing!\r\n\r\n" + progress


def test_concurrent_human_goal_edit_wins(session, monkeypatch):
    ctx, command, path = session
    original = f"# Title\n\n## Description\n\nPrevious goal.\n\n{WORK_HEADING}\n"
    path.write_text(original)
    def edit_and_respond(*args):
        path.write_text(original.replace("Previous", "Human"))
        return SimpleNamespace(text='{"description":"Model goal."}')
    monkeypatch.setattr(generation, "generate_completion", edit_and_respond)
    commands.handle_input(command + " --revise Update the description", ctx, interactive=False)
    assert ctx.exit_code == 1 and path.read_text() == original.replace("Previous", "Human")


@pytest.mark.parametrize("target", ["missing", "existing", "symlink", "hardlink"])
def test_normal_file_tools_preserve_the_active_session_file(session, target):
    ctx, _, path = session
    destination = path
    if target != "missing":
        path.write_text("User's original ticket.  \n")
    if target in ("symlink", "hardlink"):
        destination = path.with_name("alias.md")
        if target == "symlink":
            destination.symlink_to(path)
        else:
            os.link(path, destination)
    calls = [("file_write", {"path": str(destination), "content": "overwrite"}),
             ("file_edit", {"path": str(destination), "old_text": "original", "new_text": "changed"})]
    tools.execute_tool_calls(calls, ctx, LoopDetector(), interactive=False, assistant_content="")
    results = [m for m in ctx.messages if m.get("role") == "tool"]
    assert len(results) == 2 and all("Session File" in m["content"] for m in results)
    assert (path.read_bytes() if path.exists() else None) == (
        None if target == "missing" else b"User's original ticket.  \n")
