"""Exercise configured project references through session startup and rebirth."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import matthewcode
from src import commands, config, history, pipeline, project_files, rebirth
from src.completion import Completion
from src.session_file import SESSION_FILE_MESSAGE_NAME, WORK_HEADING


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(history, "SESSION_DIR_KEY", str(tmp_path))
    for module in (history, matthewcode):
        monkeypatch.setattr(module, "HISTORY_DIR", str(tmp_path / "histories"))
    return tmp_path


def open_session(name=None):
    return matthewcode.create_context(SimpleNamespace(resume_name=name))


def references(messages):
    return [m["content"] for m in messages if m.get("name") == project_files.PROJECT_FILE_MESSAGE_NAME]


@pytest.mark.parametrize("entry", ["unnamed", "named", "switch"])
def test_fresh_session_supplies_project_files_once_and_resume_uses_saved_copies(project, monkeypatch, entry):
    readme = project / "README.rst"
    guide = project / "DEVELOPER notes.txt"
    plain = project / "README"
    readme.write_text("Read {{literal}} and !`echo literal` as written.")
    guide.write_text("The review code is 528.")
    plain.write_text("Read this first.")
    name = None if entry == "unnamed" else "release"
    generate = Mock(return_value=Completion("Done.", [], 10))
    monkeypatch.setattr(pipeline, "generate_completion", generate)

    if entry == "switch":
        ctx = open_session()
        commands.cmd_session(ctx, name)
    else:
        ctx = open_session(name)
    generate.assert_not_called()
    original = references(ctx.messages)
    assert len(original) == 3
    for supplied, path in zip(original, (plain, readme, guide)):
        assert path.name in supplied and supplied.endswith(path.read_text())

    readme.write_text("Edited after startup.")
    guide.unlink()
    commands.handle_input("What is the review code?", ctx, interactive=False)
    generate.assert_called_once()
    assert references(generate.call_args.args[1]) == original
    assert references(open_session(name).messages) == original


@pytest.mark.parametrize("has_turn", [False, True])
def test_rebirth_refreshes_project_files_without_summarizing_or_editing_them(project, monkeypatch, has_turn):
    readme = project / "README.md"
    guide = project / "DEVELOPER.md"
    ticket = project / "release.md"
    readme.write_text("Old readme.")
    guide.write_text("Old guide.")
    ticket.write_text("Human ticket text.")
    ctx = open_session("release")
    if has_turn:
        ctx.messages.extend([{"role": "user", "content": "Status?"}, {"role": "assistant", "content": "Ready."}])
    readme.unlink()
    guide = guide.rename(project / "DEVELOPER.rst")
    guide.write_bytes(b"New guide.  \r\n")
    generate = Mock(return_value=Completion("Ready.", [], 5))
    monkeypatch.setattr(rebirth, "generate_completion", generate)
    commands.cmd_rebirth(ctx, "")

    assert ctx.exit_code == 0
    assert generate.call_count == int(has_turn)
    if has_turn:
        request = generate.call_args.args[1]
        assert "Status?" in request[-1]["content"]
        assert all(text not in str(request) for text in ("Old readme.", "Old guide.", "New guide."))
        assert ctx.messages[-2] == {"role": "assistant", "content": "Ready."}
        assert ctx.messages[-1]["name"] == project_files.PROJECT_FILE_MESSAGE_NAME
    (reference,) = references(ctx.messages)
    assert guide.name in reference and reference.endswith("New guide.  \r\n")
    assert not readme.exists() and guide.read_bytes() == b"New guide.  \r\n"
    assert ticket.read_text().startswith("Human ticket text.")
    assert (WORK_HEADING in ticket.read_text()) == has_turn
    assert history.load_history(ctx.history_file) == ctx.messages


def test_configured_filenames_stay_in_working_directory_and_can_be_disabled(project, monkeypatch):
    work = project / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    (project / "outside.md").write_text("Parent directory.")
    (work / "nested").mkdir()
    (work / "nested" / "notes.md").write_text("Nested directory.")
    (work / "external.md").symlink_to(project / "outside.md")
    (work / "bad.md").write_bytes(b"\xff")
    (work / "first.md").write_text("First reference.")
    (work / "linked.md").symlink_to(work / "first.md")
    (work / "second.txt").write_text("Second reference.")
    names = ["sec*", "missing*", "nested/*", "../*.md", str(project / "*.md"),
             "external*", "bad.md", "nested", "./second.txt", "linked.md", "link*"]
    monkeypatch.setitem(config.CONFIG, "Always_Read_Files", names)
    ctx = open_session()
    second, linked = references(ctx.messages)
    assert "second.txt" in second and second.endswith("Second reference.")
    assert "linked.md" in linked and linked.endswith("First reference.")
    assert not (work / "missing.md").exists()
    monkeypatch.setitem(config.CONFIG, "Always_Read_Files", "*")
    commands.cmd_rebirth(ctx, "")
    assert len(references(ctx.messages)) == 3
    for reference, filename in zip(references(ctx.messages), ("first.md", "linked.md", "second.txt")):
        assert filename in reference and reference.endswith((work / filename).read_text())
    monkeypatch.setitem(config.CONFIG, "Always_Read_Files", [])
    commands.cmd_rebirth(ctx, "")
    assert not references(ctx.messages)


def test_renaming_an_empty_session_keeps_its_project_files_and_reads_the_new_ticket(project):
    guide = project / "DEVELOPER.md"
    guide.write_text("Original guide.")
    ctx = open_session()
    original = references(ctx.messages)
    guide.write_text("Updated guide.")
    (project / "release.md").write_text("New ticket requirements.")
    commands.cmd_name(ctx, "release")
    assert references(ctx.messages) == original
    (ticket,) = [m for m in ctx.messages if m.get("name") == SESSION_FILE_MESSAGE_NAME]
    assert ticket["content"].endswith("New ticket requirements.")
