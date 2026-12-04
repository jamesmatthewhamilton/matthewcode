"""Read a named session's Markdown file and record its rebirth summaries."""

from contextlib import contextmanager
import fcntl
import json
from pathlib import Path

from markdown_it import MarkdownIt

from src.config import CONFIG


WORK_HEADING = "## Work So Far:"
SESSION_FILE_MESSAGE_NAME = "session_file"


def _section_end(lines):
    """Find the end line of the top-level progress section, or None if absent."""
    # Markdown templates can contain heading-like comments in YAML front matter.
    start = 0
    if lines and lines[0].removeprefix("\ufeff").rstrip() == "---":
        start = next((i + 1 for i, line in enumerate(lines[1:], 1)
                      if line.rstrip() in ("---", "...")), 0)
    tokens = MarkdownIt("commonmark").parse("".join(lines[start:]).removeprefix("\ufeff"))
    in_progress = False
    for index, token in enumerate(tokens):
        if token.type != "heading_open" or token.level or token.tag not in ("h1", "h2"):
            continue
        if in_progress:
            return start + token.map[0]
        in_progress = token.tag == "h2" and tokens[index + 1].content == WORK_HEADING[3:]
    return len(lines) if in_progress else None


def _summary_insertion(lines, summary):
    end = _section_end(lines)
    position = len(lines) if end is None else end
    before = "".join(lines[:position])
    after = "".join(lines[position:])
    newline = next((line[len(line.rstrip("\r\n")):] for line in lines
                    if line.endswith(("\r", "\n"))), "\n")
    gap = ""
    if before and not before.endswith(newline * 2):
        gap = newline if before.endswith(("\r", "\n")) else newline * 2
    heading = WORK_HEADING + newline * 2 if end is None else ""
    # Quoting keeps headings in model output inside our section.
    note = newline.join("> " + line if line else ">" for line in summary.splitlines())
    addition = gap + heading + note + newline + (newline if after else "")
    return before, addition, after


def _message(session_name, session_file, contents):
    content = CONFIG["pipeline_session_file"]["context"].format(
        session_name=session_name, session_file=session_file.name, session_file_contents=contents)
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
    old_headers = (
        f"Your session/ticket is {session_name}. Use {session_file.name} as read-only background for the user's requests.",
        f"Your session is {session_name}. Use the session file {session_file.name} as read-only background for the user's requests.",
    )
    if separator and header in old_headers:
        return _message(session_name, session_file, contents)
    if marker == "session_ticket":
        return _message(session_name, session_file, message["content"])
    return message


def session_file_path(session_name):
    """Return the existing Markdown file for a named session in the current directory."""
    if not session_name or Path(session_name).name != session_name:
        return None
    path = Path(f"{session_name}.md")
    return path if path.is_file() else None


def session_file_summary_request(session_name, dialogue):
    """Give the summarizer the work transcript, including tool calls and their results."""
    session_file = session_file_path(session_name)
    if session_file is None:
        return None
    transcript = "\n".join(json.dumps(message, ensure_ascii=False) for message in dialogue)
    content = CONFIG["pipeline_session_file"]["summary_prompt"].format(
        session_name=session_name, session_file=session_file.name, transcript=transcript)
    return {"role": "user", "content": content}


def refresh_session_file(messages, session_name):
    """Refresh the session file snapshot immediately after the system prompt."""
    with session_file_message(session_name) as snapshot:
        messages = [m for m in messages if m.get("name") != SESSION_FILE_MESSAGE_NAME]
        if snapshot is not None:
            messages.insert(1, snapshot)
        return messages


@contextmanager
def session_file_message(session_name, *, summary=None):
    """Yield the session file snapshot and roll back a note if saving history fails."""
    session_file = session_file_path(session_name)
    if session_file is None:
        yield None
        return
    try:
        mode = "r" if summary is None else "r+"
        stream = session_file.open(mode, encoding="utf-8", newline="")
    except FileNotFoundError:
        yield None
        return
    with stream:
        fcntl.flock(stream, fcntl.LOCK_SH if summary is None else fcntl.LOCK_EX)
        if summary is None:
            yield _message(session_name, session_file, stream.read())
            return

        before, addition, after = _summary_insertion(stream.readlines(), summary)
        offset = len(before.encode("utf-8"))
        stream.seek(offset)
        try:
            stream.write(addition + after)
            stream.flush()
            yield _message(session_name, session_file, before + addition + after)
        except BaseException:
            stream.seek(offset)
            stream.write(after)
            stream.truncate()
            raise
