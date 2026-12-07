"""Generate a named session's ticket goal from the user's own words."""

import json
import os
import re

from src.completion import generate_completion
from src.config import get_prompt
from src.history import RAW_USER_INPUT, save_history
from src.session_file import (SESSION_FILE_MESSAGE_NAME, read_session_goal, session_file_path,
                              write_session_goal)


def _generate_goal(client, text, previous):
    prompt = "generate_goal"
    if previous is not None:
        prompt = "revise_goal"
        text = json.dumps({"current_goal": {"title": previous[0], "description": previous[1]},
                           "requested_change": text}, ensure_ascii=False)
    messages = [{"role": "system", "content": get_prompt("pipeline_session_file", prompt)},
                {"role": "user", "content": text}]
    reply = generate_completion(client, messages).text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", reply, re.DOTALL | re.IGNORECASE)
    try:
        data = json.loads(fence[1] if fence else reply)
    except json.JSONDecodeError as error:
        raise ValueError("The model returned an invalid ticket. Retry with the ticket text.") from error
    if not isinstance(data, dict):
        raise ValueError("Expected a ticket title and description.")
    if data.get("question"):
        raise ValueError(str(data["question"]))
    if not data.keys() & {"title", "description"}:
        raise ValueError("Expected a ticket title or description.")

    old_title, old_description = previous or ("", "")
    title = data.get("title", old_title)
    description = data.get("description", old_description)
    if not isinstance(title, str) or not isinstance(description, str):
        raise ValueError("Expected text for the ticket title and description.")
    title = title.strip().removeprefix("# ").lstrip()
    description = description.strip("\r\n")
    heading, _, body = description.partition("\n")
    if "description" in data and heading.strip().rstrip(":").casefold() in ("description", "## description"):
        description = body.lstrip("\r\n")
    if not title or len(title.splitlines()) != 1:
        raise ValueError("The ticket needs a single-line title.")
    if not description.strip():
        raise ValueError("The ticket needs a description.")
    # A title-only revision can omit the key already on the ticket.
    old_key = re.match(r"\[?([A-Z]\w*-\d+|#?\d+)\]?(?=\s|$)", old_title)
    if old_key and title.split(maxsplit=1)[0].strip("[]") != old_key[1]:
        title = f"{old_key[0]} {title}"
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
            return f"{path.name} already exists."
        previous = None

    if not argument.strip():
        # A bare command uses the user's original words, before snippet expansion.
        sources = (m.get(RAW_USER_INPUT, m.get("content", "")) for m in ctx.messages
                   if m.get("role") == "user" and not m.get("name"))
        argument = "\n\n---\n\n".join(s for s in sources if isinstance(s, str) and s.strip())
    if not argument.strip():
        raise ValueError("Paste the ticket after /session-generate-file, or describe the goal first.")
    goal = _generate_goal(ctx.client, argument, previous)
    with write_session_goal(ctx.session_name, goal, previous=previous) as snapshot:
        messages = [m for m in ctx.messages if m.get("name") != SESSION_FILE_MESSAGE_NAME]
        messages.insert(1, snapshot)
        save_history(messages, ctx.history_file)
    ctx.messages = messages
    if goal == previous:
        return f"The goal in {path.name} already matches."
    return f"{'Revised' if revise else 'Created'} {path.name}."
