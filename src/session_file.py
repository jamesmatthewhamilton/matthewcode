"""Read a named session's Markdown file and maintain its goal and rebirth notes."""

from contextlib import contextmanager
from datetime import UTC, datetime
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from markdown_it import MarkdownIt

from src.config import get_prompt


WORK_HEADING = "## Work So Far:"
SESSION_FILE_MESSAGE_NAME = "session_file"


def _headings(lines):
    """Yield top-level H1/H2 headings and their source line boundaries."""
    # Markdown templates can contain heading-like comments in YAML front matter.
    start = 0
    if lines and lines[0].removeprefix("\ufeff").rstrip() == "---":
        start = next((i + 1 for i, line in enumerate(lines[1:], 1)
                      if line.rstrip() in ("---", "...")), 0)
    tokens = MarkdownIt("commonmark").parse("".join(lines[start:]).removeprefix("\ufeff"))
    for index, token in enumerate(tokens):
        if token.type == "heading_open" and not token.level and token.tag in ("h1", "h2"):
            yield token.tag, tokens[index + 1].content, start + token.map[0], start + token.map[1]


def _summary_update(lines, summary):
    """Append to the progress section, preserving any human sections after it."""
    has_section = False
    end = len(lines)
    for tag, name, start, _ in _headings(lines):
        if has_section:
            end = start
            break
        has_section = tag == "h2" and name == WORK_HEADING[3:]

    before, after = "".join(lines[:end]), "".join(lines[end:])
    newline = next((line[len(line.rstrip("\r\n")):] for line in lines
                    if line.endswith(("\r", "\n"))), "\n")
    gap = ""
    if before and not before.endswith(newline * 2):
        gap = newline if before.endswith(("\r", "\n")) else newline * 2
    heading = "" if has_section else WORK_HEADING + newline * 2
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    # Quoting keeps headings in model output inside our section.
    note = newline.join("> " + line if line else ">" for line in summary.splitlines())
    entry = gap + heading + f"### {timestamp}" + newline * 2 + note + newline
    return before, after, entry + (newline if after else "") + after


def _message(session_name, session_file, contents):
    content = get_prompt(
        "pipeline_session_file", "context", session_name=session_name,
        session_file=session_file.name, session_file_contents=contents,
    )
    return {"role": "user", "name": SESSION_FILE_MESSAGE_NAME, "content": content}


def restore_session_file_reference(message, session_name):
    """Upgrade earlier snapshot introductions using the Markdown already in history."""
    marker = message.get("name")
    if message["role"] != "user" or marker not in (SESSION_FILE_MESSAGE_NAME, "session_ticket"):
        return message
    if not session_name:
        return {**message, "name": SESSION_FILE_MESSAGE_NAME}
    session_file = Path(f"{session_name}.md")
    header, separator, contents = message["content"].partition("\n\n")
    legacy_header = header.startswith(("Your session/ticket is ", "Your session is ",
                                       'When the user says "Session File",'))
    if separator and legacy_header and session_file.name in header:
        return _message(session_name, session_file, contents)
    if marker == "session_ticket":
        return _message(session_name, session_file, message["content"])
    return message


def session_file_path(session_name, *, must_exist=True):
    """Resolve a simple session name in the current directory."""
    if not session_name or Path(session_name).name != session_name:
        return None
    path = Path(f"{session_name}.md")
    return path if not must_exist or path.is_file() else None


def _goal_parts(contents):
    """Locate editable title and description, preserving all surrounding Markdown."""
    lines = contents.splitlines(keepends=True)
    headings = list(_headings(lines))
    if (len(headings) < 2 or headings[0][0] != "h1"
            or headings[1][:2] != ("h2", "Description")):
        raise ValueError("Revising a Session File requires a title and a ## Description heading.")
    _, title, top, below_title = headings[0]
    body = headings[1][3]
    # Pasted issue descriptions can contain their own Markdown headings.
    # In the ticket format the progress heading delimits the entire description.
    end = next((start for tag, name, start, _ in headings[2:]
                if tag == "h2" and name == WORK_HEADING[3:]),
               headings[2][2] if len(headings) > 2 else len(lines))
    description = "".join(lines[body:end]).strip("\r\n")
    return (title, description), lines, (top, below_title, body, end)


def _open_goal_file(path, mode):
    target = path.resolve()
    if target.parent != Path.cwd():
        raise ValueError("The Session File must be in the working directory.")
    return open(target, mode, encoding="utf-8", newline="",
                opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW))


def read_session_goal(path):
    with _open_goal_file(path, "r") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        goal, _, _ = _goal_parts(stream.read())
        return goal


@contextmanager
def write_session_goal(session_name, goal, *, previous=None):
    """Publish a complete new file, or revise the goal while retaining live progress."""
    path = session_file_path(session_name, must_exist=False)
    if path is None:
        raise ValueError("A named session is required to generate a Session File.")
    title, description = goal
    goal_text = f"# {title}\n\n## Description\n\n{description}\n\n"
    contents = goal_text + WORK_HEADING + "\n"
    progress = [start for tag, name, start, _ in _headings(contents.splitlines(keepends=True))
                if tag == "h2" and name == WORK_HEADING[3:]]
    if progress != [len(goal_text.splitlines())]:
        raise ValueError("The ticket Markdown must leave a single, separate Work So Far section.")
    if previous is None:
        # A private staging directory lets the published ticket inherit the normal file umask.
        with (TemporaryDirectory(dir=path.parent, prefix=".session-file-") as staging,
              (Path(staging) / path.name).open("x", encoding="utf-8", newline="") as stream):
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(contents)
            stream.flush()
            try:
                os.link(stream.name, path)  # Publish the completed file exclusively.
            except FileExistsError:
                raise FileExistsError(f"{path.name} already exists.") from None
            try:
                yield _message(session_name, path, contents)
            except BaseException:
                if path.exists() and path.samefile(stream.name):
                    path.unlink()
                raise
        return

    with _open_goal_file(path, "r+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        original = stream.read()
        current, lines, (top, below_title, body, end) = _goal_parts(original)
        if current != previous:
            raise ValueError("The goal changed during generation. Read the current file and retry.")
        newline = "\r\n" if lines[top].endswith("\r\n") else "\n"
        if description != current[1]:
            lines[body:end] = [newline, description, newline * 2]
        if title != current[0]:
            bom = "\ufeff" if lines[top].startswith("\ufeff") else ""
            lines[top:below_title] = [f"{bom}# {title}{newline}"]
        updated = "".join(lines)
        if updated == original:
            yield _message(session_name, path, original)
            return
        try:
            stream.seek(0)
            stream.write(updated)
            stream.truncate()
            stream.flush()
            yield _message(session_name, path, updated)
        except BaseException:
            stream.seek(0)
            stream.write(original)
            stream.truncate()
            raise


def refresh_session_file(messages, session_name, *, renamed=False):
    """Refresh the file snapshot, or just rebind its name when renaming live work."""
    messages = [m for m in messages if m.get("name") != SESSION_FILE_MESSAGE_NAME]
    if renamed and len(messages) > 1:
        # Keep the work turns and point at the new file. Rebirth will load its contents.
        session_file = session_file_path(session_name)
        if session_file is not None:
            messages.insert(1, _message(session_name, session_file, ""))
        return messages
    with session_file_message(session_name) as snapshot:
        if snapshot is not None:
            messages.insert(1, snapshot)
        return messages


@contextmanager
def session_file_message(session_name, *, summary=None):
    """Read the file or append a dated summary, rolling back if saving history fails."""
    session_file = session_file_path(session_name)
    if session_file is None:
        yield None
        return
    try:
        stream = session_file.open("r" if summary is None else "r+", encoding="utf-8", newline="")
    except FileNotFoundError:
        yield None
        return
    with stream:
        fcntl.flock(stream, fcntl.LOCK_SH if summary is None else fcntl.LOCK_EX)
        if summary is None:
            yield _message(session_name, session_file, stream.read())
            return

        before, original, updated = _summary_update(stream.readlines(), summary)
        offset = len(before.encode("utf-8"))
        stream.seek(offset)
        try:
            stream.write(updated)
            stream.truncate()
            stream.flush()
            yield _message(session_name, session_file, before + updated)
        except BaseException:
            stream.seek(offset)
            stream.write(original)
            stream.truncate()
            raise
