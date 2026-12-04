"""Check how named sessions read, reference, and update their Markdown files."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import matthewcode
from src import commands, history, pipeline, prompt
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


def test_reference_follows_session_switch_and_rename(project):
    reference = "{{" + SESSION_FILE_MESSAGE_NAME + "}}"
    for name in ("1234", "release candidate", "5678"):
        (project / f"{name}.md").write_text(f"Instructions for {name}.")
    ctx = open_session()
    assert prompt.expand_snippets(reference, ctx) == "1234.md"
    commands.cmd_session(ctx, "release candidate")
    assert prompt.expand_snippets(reference, ctx) == "release candidate.md"
    commands.cmd_name(ctx, "5678")
    assert prompt.expand_snippets(reference, ctx) == "5678.md"
    assert ctx.history_file == history.history_path("5678")
    assert (project / "5678.md").read_text() == "Instructions for 5678."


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
    monkeypatch.setattr(commands, "generate_completion", generate)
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
    monkeypatch.setattr(commands, "generate_completion", generate)
    commands.cmd_rebirth(ctx, "")
    generate.assert_called_once()
    assert not snapshots(ctx)
    assert ctx.messages[1]["role"] == "system" and summary in ctx.messages[1]["content"]
    assert list(project.glob("*.md")) == [other]
    assert other.read_text() == "unrelated"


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
    monkeypatch.setattr(commands, "generate_completion", generate)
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


def test_existing_section_preserves_human_sections_and_markdown_examples(project):
    session_file = project / "1234.md"
    prefix = (f"---\ntitle: Example\n{WORK_HEADING}\n---\n"
              f"# Résumé  \n\n```markdown\n{WORK_HEADING}\n```\n\n"
              f"> {WORK_HEADING}\n\n{WORK_HEADING}\n\nPrior progress.\n\n").encode()
    suffix = b"Acceptance criteria\n-------------------\n\n- Leave me alone.  \n"
    session_file.write_bytes(prefix + suffix)
    with session_file_message("1234", summary="A new note.") as message:
        expected = prefix + b"> A new note.\n\n" + suffix
        assert session_file.read_bytes() == expected
        assert message["content"].endswith(expected.decode())


@pytest.mark.parametrize("has_turn", [False, True])
def test_rebirth_picks_up_session_file_added_after_start(project, monkeypatch, has_turn):
    ctx = open_session()
    if has_turn:
        add_turn(ctx)
    session_file = project / "1234.md"
    session_file.write_text("A new session file.")
    generate = Mock(return_value=SimpleNamespace(text="Build passed."))
    monkeypatch.setattr(commands, "generate_completion", generate)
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

    monkeypatch.setattr(commands, "generate_completion", summarize)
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
    monkeypatch.setattr(commands, "generate_completion", generate)
    commands.cmd_rebirth(ctx, "")
    assert generate.call_count == (failure != "nothing")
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
