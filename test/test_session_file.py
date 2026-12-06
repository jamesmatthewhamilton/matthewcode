"""Check how named sessions read, reference, and update their Markdown files."""

from concurrent.futures import ThreadPoolExecutor
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import matthewcode
from src import commands, config, history, pipeline, prompt, rebirth
from src.completion import Completion
from src.session_file import SESSION_FILE_MESSAGE_NAME, WORK_HEADING, session_file_message


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(history, "SESSION_DIR_KEY", str(tmp_path))
    for module in (history, matthewcode):
        monkeypatch.setattr(module, "HISTORY_DIR", str(tmp_path / "histories"))
    return tmp_path


def open_session(name="1234"):
    return matthewcode.create_context(SimpleNamespace(resume_name=name))


def add_turn(ctx):
    ctx.messages.extend([{"role": "user", "content": "Check the build."},
                         {"role": "assistant", "content": "The build passed."}])


def snapshots(ctx):
    return [m["content"] for m in ctx.messages if m.get("name") == SESSION_FILE_MESSAGE_NAME]


def corrected_summary(summary, edits, evidence="The build passed."):
    if isinstance(edits, dict):
        edits = {key: {"evidence": evidence, "replacement": value} for key, value in edits.items()}
    payload = json.dumps({"session-file-corrections": edits})
    return f"{summary}\n\n```json\n{payload}\n```"


@pytest.mark.parametrize("use_switch", [False, True])
def test_new_session_reads_session_file_once_without_a_model_call(project, monkeypatch, use_switch):
    session_file = project / "1234.md"
    text = "# Session 1234\n\nKeep {{snippets}} and !`echo literal` as written.\n"
    session_file.write_text(text)
    generate = Mock(return_value=Completion("The build passed.", [], 10))
    monkeypatch.setattr(pipeline, "generate_completion", generate)
    if use_switch:
        ctx = open_session(None)
        commands.cmd_session(ctx, "1234")
    else:
        ctx = open_session()
    (snapshot,) = snapshots(ctx)
    assert '"Session File"' in snapshot.split("\n\n", 1)[0]
    assert session_file.name in snapshot.split("\n\n", 1)[0]
    assert ctx.messages[0]["role"] == "system"
    assert ctx.messages[1]["role"] == "user" and text in snapshot
    assert session_file.read_text() == text
    generate.assert_not_called()

    session_file.write_text("Changed outside the session.")
    monkeypatch.setattr("src.session_file.session_file_message", Mock(side_effect=AssertionError("reread")))
    reference = "{{" + SESSION_FILE_MESSAGE_NAME + "}}"
    commands.handle_input(f"Check {reference} for the build instructions.", ctx, interactive=False)
    generate.assert_called_once()
    assert ctx.messages[-2]["content"].strip() == f"Check {session_file.name} for the build instructions."
    assert snapshots(ctx) == [snapshot]
    assert session_file.read_text() == "Changed outside the session."
    if use_switch:
        commands.cmd_session(ctx, "1234")
    else:
        ctx = open_session()
    assert snapshots(ctx) == [snapshot]


def test_reference_follows_session_switch_and_rename(project, monkeypatch):
    reference = "{{" + SESSION_FILE_MESSAGE_NAME + "}}"
    for name in ("1234", "release candidate", "5678"):
        (project / f"{name}.md").write_text(f"Instructions for {name}.")
    ctx = open_session()
    assert prompt.expand_snippets(reference, ctx) == "1234.md"
    commands.cmd_session(ctx, "release candidate")
    assert prompt.expand_snippets(reference, ctx) == "release candidate.md"
    add_turn(ctx)
    monkeypatch.setattr("src.session_file.session_file_message", Mock(side_effect=AssertionError("reread")))
    commands.cmd_name(ctx, "5678")
    assert prompt.expand_snippets(reference, ctx) == "5678.md"
    (reference_message,) = snapshots(ctx)
    assert '"Session File"' in reference_message and "5678.md" in reference_message
    assert "release candidate.md" not in reference_message and "Instructions for " not in reference_message
    assert ctx.history_file == history.history_path("5678")
    assert (project / "5678.md").read_text() == "Instructions for 5678."


def test_session_file_reference_keeps_punctuation_in_the_filename_literal(project, monkeypatch):
    name = "release!`literal`"
    session_file = project / f"{name}.md"
    session_file.write_text("Release notes.")
    ctx = open_session(name)
    run_command = Mock()
    monkeypatch.setattr(commands, "run_prompt_command", run_command)
    monkeypatch.setattr(pipeline, "generate_completion", Mock(return_value=Completion("Done.", [], 1)))
    reference = "{{" + SESSION_FILE_MESSAGE_NAME + "}}"
    commands.handle_input(f"Check {reference}.", ctx, interactive=False)
    assert ctx.messages[-2]["content"].strip() == f"Check {session_file.name}."
    run_command.assert_not_called()


@pytest.mark.parametrize("contents,readable", [(b"Existing session notes.", True), (b"Invalid Markdown: \xff", False)])
def test_naming_an_empty_session_with_an_existing_file(project, contents, readable):
    session_file = project / "1234.md"
    session_file.write_bytes(contents)
    ctx = open_session(None)
    commands.cmd_name(ctx, "1234")
    assert ctx.session_name == "1234"
    if readable:
        (snapshot,) = snapshots(ctx)
        assert snapshot.endswith(contents.decode())
    else:
        assert not snapshots(ctx)
    assert history.load_history(ctx.history_file) == ctx.messages
    assert session_file.read_bytes() == contents


@pytest.mark.parametrize("marker,introduction", [
    ("session_ticket", "Your session/ticket is 1234. Use 1234.md"),
    (SESSION_FILE_MESSAGE_NAME, "Your session is 1234. Use the session file 1234.md"),
])
def test_legacy_snapshot_resumes_once_and_is_replaced_on_rebirth(project, monkeypatch, marker, introduction):
    session_file = project / "1234.md"
    session_file.write_text("Current instructions from disk.")
    ctx = open_session()
    cached = "A cached copy from an earlier session."
    old = f"{introduction} as read-only background for the user's requests.\n\n{cached}"
    ctx.messages[1] = {"role": "user", "name": marker, "content": old}
    add_turn(ctx)
    history.save_history(ctx.messages, ctx.history_file)

    ctx = open_session()
    (restored,) = snapshots(ctx)
    header, contents = restored.split("\n\n", 1)
    assert '"Session File"' in header and session_file.name in header
    assert contents == cached
    generate = Mock(return_value=SimpleNamespace(text="The build passed."))
    monkeypatch.setattr(rebirth, "generate_completion", generate)
    commands.cmd_rebirth(ctx, "")

    assert cached not in generate.call_args.args[1][-1]["content"]
    (snapshot,) = snapshots(ctx)
    assert snapshot.endswith(session_file.read_text())
    assert all(m.get("name") != "session_ticket" and cached not in m.get("content", "")
               for m in history.load_history(ctx.history_file))


def test_session_with_only_an_initial_system_message_is_fresh(project):
    ctx = open_session()
    history.save_history(ctx.messages, ctx.history_file)
    (project / "1234.md").write_text("A session file provided before the first question.")
    (snapshot,) = snapshots(open_session())
    assert snapshot.endswith("A session file provided before the first question.")


@pytest.mark.parametrize("name", ["1234", None])
def test_absent_or_unnamed_session_file_uses_normal_rebirth(project, monkeypatch, name):
    settings = config.CONFIG["pipeline_rebirth"]
    monkeypatch.setitem(settings, "summary_context", "Handoff [{summary}]")
    monkeypatch.setitem(settings, "recent_context", "Retained [{count}]")
    other = project / "default.md"
    other.write_text("unrelated")
    ctx = open_session(name)
    assert not snapshots(ctx)
    assert ctx.session_file is None
    reference = "{{" + SESSION_FILE_MESSAGE_NAME + "}}"
    assert prompt.expand_snippets(reference, ctx) == "(no session file)"
    add_turn(ctx)
    summary = "The build passed."
    generate = Mock(return_value=SimpleNamespace(text=summary))
    monkeypatch.setattr(rebirth, "generate_completion", generate)
    commands.cmd_rebirth(ctx, "")
    generate.assert_called_once()
    assert not snapshots(ctx)
    assert ctx.messages[1] == {"role": "system", "content": f"Handoff [{summary}]"}
    assert ctx.messages[2] == {"role": "system", "content": "Retained [2]"}
    assert list(project.glob("*.md")) == [other]
    assert other.read_text() == "unrelated"


def test_rebirth_uses_one_configured_prompt_for_history_and_session_file(project, monkeypatch, rebirth_timestamp):
    instructions = "Record the observed test result."
    monkeypatch.setitem(config.CONFIG["pipeline_rebirth"], "user_prompt", instructions)
    summary = "47 tests passed."
    generate = Mock(return_value=SimpleNamespace(text=summary))
    monkeypatch.setattr(rebirth, "generate_completion", generate)
    session_file = project / "1234.md"
    human_text = "# Ticket\n\nHuman-owned requirements.\n"
    session_file.write_text(human_text)
    tool_call = {"id": "t", "type": "function",
                 "function": {"name": "bash_run", "arguments": {"command": "pytest"}}}
    for name in ("history-only", "1234"):
        ctx = open_session(name)
        ctx.messages.extend([
            {"role": "user", "content": "Run the tests."},
            {"role": "assistant", "content": "", "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "t", "content": "47 passed"},
            {"role": "assistant", "content": "All tests passed."},
            {"role": "system", "content": "Session resume instructions."},
        ])
        commands.cmd_rebirth(ctx, "")
        assert ctx.exit_code == 0
        assert summary in ctx.messages[1]["content"]

    assert generate.call_count == 2
    history_call, file_call = generate.call_args_list
    assert history_call.args[1] == file_call.args[1]
    assert all(call.kwargs.get("tools") is None for call in generate.call_args_list)
    system, request = file_call.args[1]
    assert system == {"role": "system", "content": config.get_prompt("pipeline_rebirth", "system_prompt")}
    assert request["role"] == "user" and request["content"].startswith(instructions)
    assert "47 passed" in request["content"] and "bash_run" in request["content"]
    assert "Session resume instructions." not in request["content"]
    assert "Human-owned requirements." not in request["content"]
    assert session_file.read_text() == f"{human_text}\n{WORK_HEADING}\n\n### {rebirth_timestamp}\n\n> {summary}\n"
    assert not (project / "history-only.md").exists()


@pytest.mark.parametrize("add_session_file", [False, True])
def test_rebirth_carries_forward_a_previous_history_summary(project, monkeypatch, add_session_file):
    (project / "README.md").write_text("Project reference outside the conversation.")
    monkeypatch.setitem(config.CONFIG["pipeline_rebirth"], "num_messages_kept", 0)
    prior = "The first milestone was approved."
    generate = Mock(side_effect=[SimpleNamespace(text=prior),
                                 SimpleNamespace(text="Both milestones are approved.")])
    monkeypatch.setattr(rebirth, "generate_completion", generate)
    ctx = open_session()
    add_turn(ctx)
    commands.cmd_rebirth(ctx, "")
    if add_session_file:
        (project / "1234.md").write_text("# Milestones\n")
    ctx = open_session()
    ctx.messages.extend([{"role": "user", "content": "Approve the second milestone."},
                         {"role": "assistant", "content": "Approved."}])
    commands.cmd_rebirth(ctx, "")
    request = generate.call_args.args[1][-1]["content"]
    assert prior in request and "Approve the second milestone." in request
    assert "Project reference outside the conversation." not in request


def test_rebirth_uses_current_session_file_and_appends_each_summary_once(project, monkeypatch):
    session_file = project / "1234.md"
    session_file.write_text("Original session file description.")
    ctx = open_session()
    add_turn(ctx)
    dialogue = ctx.messages[-2:]
    ctx.messages.append({"role": "system", "content": "Session resume instructions."})
    original = b"# Requirements  \r\n\r\nA human edit made during summarization."
    summaries = iter(["First update\n## An apparent heading", "Second update"])

    def summarize(client, messages):
        if not session_file.read_bytes().startswith(original):
            session_file.write_bytes(original)
        return SimpleNamespace(text=next(summaries))

    generate = Mock(side_effect=summarize)
    monkeypatch.setattr(rebirth, "generate_completion", generate)
    commands.cmd_rebirth(ctx, "")
    system, request = generate.call_args.args[1]
    assert system["role"] == "system" and request["role"] == "user"
    assert all(message["content"] in request["content"] for message in dialogue)
    assert "Original session file description." not in request["content"]
    assert "Session resume instructions." not in request["content"]
    first = session_file.read_bytes()
    assert first.startswith(original + b"\r\n\r\n" + WORK_HEADING.encode() + b"\r\n")
    assert b"> First update\r\n> ## An apparent heading" in first
    assert snapshots(ctx)[0].endswith(first.decode())
    assert "Original session file description." not in str(ctx.messages)

    add_turn(ctx)
    commands.cmd_rebirth(ctx, "")
    assert generate.call_count == 2
    updated = session_file.read_bytes()
    assert updated.startswith(first) and updated.endswith(b"> Second update\r\n")
    assert updated.count(WORK_HEADING.encode()) == 1
    (snapshot,) = snapshots(ctx)
    assert snapshot.endswith(updated.decode())
    assert history.load_history(ctx.history_file) == ctx.messages


def test_existing_section_preserves_human_sections_and_markdown_examples(project, rebirth_timestamp):
    session_file = project / "1234.md"
    prefix = (f"---\ntitle: Example\n{WORK_HEADING}\n---\n"
              f"# Résumé  \n\n```markdown\n{WORK_HEADING}\n```\n\n"
              f"> {WORK_HEADING}\n\n{WORK_HEADING}\n\nPrior progress.\n\n").encode()
    suffix = b"Acceptance criteria\n-------------------\n\n- Leave me alone.  \n"
    session_file.write_bytes(prefix + suffix)
    with session_file_message("1234", summary="A new note.") as message:
        expected = prefix + f"### {rebirth_timestamp}\n\n> A new note.\n\n".encode() + suffix
        assert session_file.read_bytes() == expected
        assert message["content"].endswith(expected.decode())


def test_rebirth_corrects_only_live_progress_lines_and_dates_the_new_entry(project, monkeypatch, rebirth_timestamp):
    path = project / "1234.md"
    prefix = f"# Café\r\n\r\n## Description\r\n\r\n> Human requirement.  \r\n\r\n{WORK_HEADING}\r\n"
    body = ("\r\n> Build is blocked.\r\n> Keep this decision.  \r\n\r\n"
            "### 2025-10-11T19:20:21Z\r\n\r\n> Tests pending.\r\n\r\n"
            "```md\r\n> Fenced example.\r\n```\r\n\r\n")
    suffix = "Sign-off\r\n--------\r\n\r\n> Human sign-off.  \r\n"
    path.write_bytes((prefix + body.replace("Build is blocked.", "Cached claim.") + suffix).encode())
    ctx = open_session()
    add_turn(ctx)
    path.write_bytes((prefix + body + suffix).encode())
    summary = "Build and tests passed."
    edits = {2: "Build was blocked until the compiler was installed.", 7: "Tests passed."}
    generate = Mock(return_value=SimpleNamespace(text=corrected_summary(summary, edits)))
    monkeypatch.setattr(rebirth, "generate_completion", generate)

    assert rebirth.run_rebirth(ctx) == summary
    generate.assert_called_once()
    request = generate.call_args.args[1][-1]["content"]
    previous = json.loads(request.split("\n\n", 1)[0])
    assert previous["rebirth_utc"] == rebirth_timestamp
    dated = previous["prior_work_so_far_by_utc_date"]
    assert dated == {"undated": {"2": "Build is blocked.", "3": "Keep this decision.  "},
                     "2025-10-11T19:20:21Z": {"7": "Tests pending."}}
    assert all(s not in request for s in ("Cached claim.", "Human requirement.", "Fenced example.", "Human sign-off."))
    body = body.replace("Build is blocked.", edits[2]).replace("Tests pending.", edits[7])
    expected = prefix + body + f"### {rebirth_timestamp}\r\n\r\n> {summary}\r\n\r\n" + suffix
    assert path.read_bytes() == expected.encode()
    assert snapshots(ctx)[0].endswith(expected) and history.load_history(ctx.history_file) == ctx.messages


@pytest.mark.parametrize("edits", [{"1": "Replace the heading"}, {"2": "One\n## Two"}, ["bad"], {"2": ""}])
def test_invalid_progress_corrections_preserve_file_and_history(project, monkeypatch, edits):
    path = project / "1234.md"
    original = f"# Goal\n\n{WORK_HEADING}\n\n> Build is blocked.\n"
    path.write_text(original)
    ctx = open_session()
    add_turn(ctx)
    history.save_history(ctx.messages, ctx.history_file)
    monkeypatch.setattr(rebirth, "generate_completion",
                        Mock(return_value=SimpleNamespace(text=corrected_summary("Built.", edits))))
    commands.cmd_rebirth(ctx, "")
    assert ctx.exit_code == 1 and path.read_text() == original
    assert ctx.messages == history.load_history(ctx.history_file)
    assert snapshots(ctx)[0].endswith(original)


def test_rebirth_recognizes_only_a_complete_top_level_corrections_block():
    progress = {2: (None, "Pending.")}
    dialogue = [{"role": "assistant", "content": "The build passed."}]
    literal = "A Markdown example:\n\n````markdown\n```session-file-corrections\n{}\n```\n````"
    assert rebirth._summary_reply(literal, progress, dialogue) == (literal, {})
    block = corrected_summary("", {2: "Resolved."}).replace("```", "~~~")
    assert rebirth._summary_reply(literal + block, progress, dialogue) == (literal, {2: (progress[2], "Resolved.")})
    body = json.dumps({"2": {"evidence": "The build passed.", "replacement": "Resolved."}})
    for label in ("**Session file corrections**\n\n```json", "```session-file-corrections"):
        reply = f"Built.\n\n---\n\n{label}\n{body}\n```"
        assert rebirth._summary_reply(reply, progress, dialogue) == ("Built.", {2: (progress[2], "Resolved.")})
    with pytest.raises(ValueError, match="quote evidence"):
        rebirth._summary_reply(corrected_summary("Built.", {2: "Done."}, evidence="Invented."), progress, dialogue)
    for invalid in ('{"2": "Fixed."}', '{invalid json}\n```'):
        with pytest.raises(ValueError, match="Session File corrections"):
            rebirth._summary_reply("Built.\n\n```session-file-corrections\n" + invalid, progress, dialogue)


@pytest.mark.parametrize("failure", [None, "concurrent edit", "history save"])
def test_progress_corrections_preserve_concurrent_changes_and_roll_back_on_failure(project, monkeypatch, failure):
    path = project / "1234.md"
    original = f"# Initial\n\n{WORK_HEADING}\n\n> Still blocked."
    path.write_text(original)
    ctx = open_session()
    add_turn(ctx)
    history.save_history(ctx.messages, ctx.history_file)
    saved = history.load_history(ctx.history_file)
    intervening = original.replace("# Initial", "# Revised by the user")
    if failure == "concurrent edit":
        intervening = intervening.replace("Still blocked.", "Another author clarified the blocker.")

    def summarize(client, messages):
        path.write_text(intervening)
        return SimpleNamespace(text=corrected_summary("Checks passed.", {2: "Fixed."}))

    monkeypatch.setattr(rebirth, "generate_completion", summarize)
    if failure == "history save":
        monkeypatch.setattr(rebirth, "save_history", Mock(side_effect=OSError("disk full")))
    commands.cmd_rebirth(ctx, "")
    if failure:
        assert ctx.exit_code == 1 and path.read_text() == intervening
        assert ctx.messages == history.load_history(ctx.history_file) == saved
    else:
        assert ctx.exit_code == 0 and path.read_text().startswith(intervening.replace("Still blocked.", "Fixed."))
        assert path.read_text().endswith("> Checks passed.\n")


@pytest.mark.parametrize("has_turn", [False, True])
def test_rebirth_picks_up_session_file_added_after_start(project, monkeypatch, has_turn):
    ctx = open_session()
    if has_turn:
        add_turn(ctx)
    session_file = project / "1234.md"
    session_file.write_text("A new session file.")
    generate = Mock(return_value=SimpleNamespace(text="Build passed."))
    monkeypatch.setattr(rebirth, "generate_completion", generate)
    commands.cmd_rebirth(ctx, "")
    assert generate.call_count == int(has_turn)
    assert (WORK_HEADING in session_file.read_text()) == has_turn
    assert snapshots(ctx)[0].endswith(session_file.read_text())
    assert history.load_history(ctx.history_file) == ctx.messages


def test_session_file_removed_during_rebirth_stays_absent(project, monkeypatch):
    session_file = project / "1234.md"
    session_file.write_text("A session file that will be removed.")
    ctx = open_session()
    add_turn(ctx)

    def summarize(client, messages):
        session_file.unlink()
        return SimpleNamespace(text="Saved in session history.")

    monkeypatch.setattr(rebirth, "generate_completion", summarize)
    commands.cmd_rebirth(ctx, "")
    assert not session_file.exists() and not snapshots(ctx)
    assert "Saved in session history." in ctx.messages[1]["content"]


@pytest.mark.parametrize("failure", ["nothing", "empty", "model", "session_file", "history"])
def test_failed_or_empty_rebirth_preserves_session_file_and_history(project, monkeypatch, failure):
    session_file = project / "1234.md"
    session_file.write_bytes(b"Session file body with no final newline.")
    ctx = open_session()
    if failure != "nothing":
        add_turn(ctx)
    history.save_history(ctx.messages, ctx.history_file)
    original = history.load_history(ctx.history_file)
    if failure == "session_file":
        session_file.write_bytes(b"Unreadable session file: \xff")
    original_session_file = session_file.read_bytes()
    generate = Mock(return_value=SimpleNamespace(text="" if failure == "empty" else "Progress"))
    if failure == "model":
        generate.side_effect = ConnectionError("provider unavailable")
    if failure == "history":
        def fail_mid_write(messages, stream, **kwargs):
            stream.write("[")
            raise OSError("disk full")
        monkeypatch.setattr(history.json, "dump", fail_mid_write)
    monkeypatch.setattr(rebirth, "generate_completion", generate)
    commands.cmd_rebirth(ctx, "")
    assert generate.call_count == (failure not in ("nothing", "session_file"))
    assert ctx.exit_code == (failure != "nothing")
    assert ctx.messages == original == history.load_history(ctx.history_file)
    assert session_file.read_bytes() == original_session_file


def test_concurrent_rebirths_share_one_section_in_initially_empty_session_file(project):
    session_file = project / "1234.md"
    session_file.touch()

    def record(note):
        with session_file_message("1234", summary=note):
            pass

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(record, ["First.", "Second."]))
    lines = session_file.read_text().splitlines()
    assert lines.count(WORK_HEADING) == 1
    assert lines.count("> First.") == lines.count("> Second.") == 1
