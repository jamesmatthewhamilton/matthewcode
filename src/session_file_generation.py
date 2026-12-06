"""Generate a named session's ticket goal from the user's own words."""

import json
import os
import re

from src.completion import generate_completion
from src.config import get_prompt
from src.history import RAW_USER_INPUT, save_history
from src.session_file import (SESSION_FILE_MESSAGE_NAME, read_session_goal, session_file_path,
                              write_session_goal)

TICKET_ID = r"(?:#?\d+|[A-Z]\w*-\d+)"


def _source_span(field, sources, previous):
    """Return offsets into the original, unexpanded message."""
    if not isinstance(field, dict):
        raise ValueError("Expected ticket text or a source reference.")
    number = field.get("source")
    if type(number) is not int or not 1 <= number <= len(sources):
        raise ValueError("The selected ticket source does not exist.")
    source = sources[number - 1]
    if "quote" in field:
        quote = field["quote"]
        if not isinstance(quote, str) or not quote:
            raise ValueError("The selected quotation does not match the original ticket.")
        offset = previous[1] if previous and previous[0] == number else 0
        start = source.find(quote, offset)
        if start < 0:
            start = source.find(quote)
        if start < 0:
            raise ValueError("The selected quotation does not match the original ticket.")
        return number, start, start + len(quote)
    span = field.get("lines")
    lines = source.splitlines(keepends=True)
    if (not isinstance(span, list) or len(span) not in (1, 2) or any(type(n) is not int for n in span)
            or not 1 <= span[0] <= span[-1] <= len(lines)):
        raise ValueError("The selected ticket lines are outside the original text.")
    start = sum(len(line) for line in lines[:span[0] - 1])
    selection = "".join(lines[span[0] - 1:span[-1]]).removesuffix("\n").removesuffix("\r")
    return number, start, start + len(selection)


def _passages(fields, sources):
    """Copy original whitespace between selections from the same ticket."""
    parts = []
    previous = None
    for field in fields:
        gap = "\n\n" if parts else ""
        if isinstance(field, str):
            text = field
            previous = None
        else:
            number, start, end = _source_span(field, sources, previous)
            source = sources[number - 1]
            text = source[start:end]
            if previous and previous[0] == number and previous[1] <= start:
                original_gap = source[previous[1]:start]
                if not original_gap.strip():
                    gap = original_gap
            previous = (number, end)
        parts.extend((gap, text))
    return "".join(parts)


def _generate_goal(client, sources, previous):
    history = sources if previous is None else sources[:-1]
    numbered = [
        {"source": index, "lines": dict(enumerate(source.splitlines(), start=1))}
        for index, source in enumerate(history, start=1)
    ]
    request = {"sources": numbered}
    if previous is not None:
        # Put the existing goal first and the user's literal change request last.
        request = {"current_goal": {"title": previous[0], "description": previous[1]},
                   "sources": numbered, "requested_change": {"source": len(sources), "text": sources[-1]}}
    task = get_prompt("pipeline_session_file", "revise_goal" if previous is not None else "create_goal")
    messages = [{"role": "system", "content": get_prompt("pipeline_session_file", "generate_goal", task=task)},
                {"role": "user", "content": json.dumps(request, ensure_ascii=False)}]
    reply = generate_completion(client, messages).text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", reply, re.DOTALL | re.IGNORECASE)
    try:
        data = json.loads(fence[1] if fence else reply)
    except json.JSONDecodeError as error:
        raise ValueError("The model returned an invalid ticket goal. Retry with the ticket text.") from error
    return _ticket_goal(data, sources, previous)


def _ticket_goal(data, sources, previous):
    """Resolve the ticket fields and retain any existing field omitted in a revision."""
    if not isinstance(data, dict):
        raise ValueError("Expected a ticket goal from the model.")
    if data.get("question"):
        raise ValueError(str(data["question"]))
    if previous is None and not {"title", "description"} <= data.keys():
        raise ValueError("A ticket title and description are required.")
    if previous is not None and not data.keys() & {"title", "description", "tag"}:
        raise ValueError("The model did not identify a goal change.")
    old_title, old_description = previous or ("", "")
    title = _passages([data.get("title", old_title)], sources).strip("\r\n")
    if "title" in data:
        title = re.sub(r"^(?:#{1,6}[ \t]+)?(?:title:[ \t]*)?", "", title, flags=re.IGNORECASE)
    old_tag = re.match(rf"^(?:\[{TICKET_ID}\]|{TICKET_ID})(?=\s|$)", old_title)
    tag = data.get("tag", old_tag[0] if old_tag else "") or ""
    if not isinstance(tag, str) or tag != tag.strip() or len(tag.splitlines()) > 1:
        raise ValueError("Expected a single ticket tag.")
    if not title.strip() or len(title.splitlines()) != 1:
        raise ValueError("The ticket needs a single-line title.")
    if tag:
        tag_pattern = re.compile(r"(?<![\w-])" + re.escape(tag) + r"(?![\w-])")
        if not any(tag_pattern.search(s) for s in [old_title, *sources]):
            raise ValueError("The ticket tag must come from the supplied text.")
        if not tag_pattern.search(title):
            title = f"{tag} {title}"
    body = data.get("description", old_description)
    passages = body if isinstance(body, list) else [body]
    description = _passages(passages, sources)
    if "description" in data:
        # A selected source line can include the issue tracker's field label.
        description = re.sub(r"\A(?:#{1,6}[ \t]+)?Description(?:[ \t]*:?[ \t]*(?:\r?\n)+|:[ \t]?)",
                             "", description, count=1, flags=re.IGNORECASE)
    if not description.strip():
        raise ValueError("Please supply the ticket description or explain the goal.")
    return title, description


def generate_session_file(ctx, argument):
    path = session_file_path(ctx.session_name, must_exist=False)
    if path is None:
        raise ValueError("Open a named session before generating its Session File.")
    revise = re.match(r"^\s*--revise(?:\r\n|\s|$)", argument)
    if revise:
        argument = argument[revise.end():]
        if not argument.strip():
            raise ValueError("Supply the changed goal after --revise.")
        if not path.is_file():
            raise ValueError(f"{path.name} does not exist. Generate the Session File first.")
        previous = read_session_goal(path)
    else:
        if os.path.lexists(path):
            return f"{path.name} already exists. Use --revise for a changed goal."
        previous = None

    sources = [m.get(RAW_USER_INPUT, m.get("content", "")) for m in ctx.messages
               if m.get("role") == "user" and not m.get("name")]
    if argument.strip():
        sources.append(argument)
    sources = [s for s in sources if isinstance(s, str) and s.strip()]
    if not sources:
        raise ValueError("Paste the ticket after /session-generate-file, or describe the goal and run it again.")
    goal = _generate_goal(ctx.client, sources, previous)
    with write_session_goal(ctx.session_name, goal, previous=previous) as snapshot:
        messages = [m for m in ctx.messages if m.get("name") != SESSION_FILE_MESSAGE_NAME]
        messages.insert(1, snapshot)
        save_history(messages, ctx.history_file)
    ctx.messages = messages
    if goal == previous:
        return f"The goal in {path.name} already matches."
    return f"{'Revised' if revise else 'Created'} {path.name}."
