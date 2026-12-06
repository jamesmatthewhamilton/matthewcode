"""Compress conversation history and record progress for the current session."""

import json

from markdown_it import MarkdownIt

from src.completion import generate_completion
from src.config import CONFIG, get_prompt
from src.history import model_message, sanitize_messages, save_history
from src.project_files import read_project_files, split_project_files
from src.prompt import SYSTEM_PROMPT
from src.session_file import (SESSION_FILE_MESSAGE_NAME, read_session_file_progress,
                              refresh_session_file, session_file_message, session_file_timestamp)

PIPELINE_REBIRTH = "pipeline_rebirth"
CORRECTIONS_FENCE = "session-file-corrections"


def _summary_messages(previous_context, dialogue, progress):
    # A history-only rebirth stores its previous summary just after the main system prompt.
    if previous_context["role"] == "system":
        dialogue = [previous_context, *dialogue]
    transcript = "\n".join(json.dumps(model_message(message), ensure_ascii=False) for message in dialogue)
    instructions = get_prompt(PIPELINE_REBIRTH, "user_prompt").rstrip()
    system = get_prompt(PIPELINE_REBIRTH, "system_prompt")
    content = f"{instructions}\n\n{transcript}"
    if progress:
        by_date = {}
        for number, (timestamp, line) in progress.items():
            by_date.setdefault(timestamp or "undated", {})[number] = line
        system += "\n" + get_prompt(PIPELINE_REBIRTH, "session_file_review")
        previous = json.dumps({"rebirth_utc": session_file_timestamp(), "prior_work_so_far_by_utc_date": by_date},
                              ensure_ascii=False)
        content = f"{previous}\n\n{content}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": content},
    ]


def _summary_reply(reply, progress, dialogue):
    """Separate optional line corrections from the summary shown to the user."""
    if not progress:
        return reply.strip(), {}
    tokens = MarkdownIt("commonmark").parse(reply)
    for index, block in enumerate(tokens):
        if block.type != "fence" or block.level:
            continue
        language = block.info.strip().lower()
        captioned = (index >= 3 and tokens[index - 2].type == "inline" and
                     tokens[index - 2].content.strip("*_` :").lower().replace(" ", "-") == CORRECTIONS_FENCE)
        labeled_json = language in ("", "json") and (captioned or f'"{CORRECTIONS_FENCE}"' in block.content)
        if language == CORRECTIONS_FENCE or labeled_json:
            break
    else:
        return reply.strip(), {}
    lines = reply.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    start, end = block.map
    closing = lines[end - 1].strip()
    if (len(closing) < len(block.markup) or closing.strip(block.markup[0])
            or any(line.strip() for line in lines[end:])):
        raise ValueError("Incomplete Session File corrections. Retry rebirth.")
    try:
        edits = json.loads(block.content)
    except json.JSONDecodeError as error:
        raise ValueError("Invalid JSON in the Session File corrections. Retry rebirth.") from error
    if isinstance(edits, dict) and CORRECTIONS_FENCE in edits:
        edits = edits[CORRECTIONS_FENCE]
    if not isinstance(edits, dict):
        raise ValueError("Expected Session File corrections keyed by line number.")
    sources = [message["content"] for message in dialogue if isinstance(message.get("content"), str)]
    corrections = {}
    for key, edit in edits.items():
        number = int(key) if key.isascii() and key.isdecimal() else None
        if number not in progress:
            raise ValueError("A Session File correction must refer to a supplied line number.")
        evidence = edit.get("evidence") if isinstance(edit, dict) else None
        if not isinstance(evidence, str) or not evidence.strip() or not any(evidence in source for source in sources):
            raise ValueError("A Session File correction must quote evidence from the transcript.")
        corrections[number] = (progress[number], edit.get("replacement"))
    if captioned:
        start = tokens[index - 2].map[0]
        index -= 3
    if index and tokens[index - 1].type == "hr":
        start = tokens[index - 1].map[0]
    return "\n".join(lines[:start]).strip(), corrections


def run_rebirth(ctx, *, on_summarize=None):
    """Return the summary text, or None when there is nothing to compress.

    Only a nonempty model reply replaces the conversation. The optional callback
    lets the terminal announce a model call after the local no-work check.
    """
    conversation, _ = split_project_files(ctx.messages)
    dialogue = [m for m in conversation[1:]
                if m["role"] != "system" and m.get("name") != SESSION_FILE_MESSAGE_NAME]
    if len(dialogue) < 2:
        refreshed = refresh_session_file(conversation, ctx.session_name)
        refreshed.extend(read_project_files())
        if refreshed != ctx.messages:
            save_history(refreshed, ctx.history_file)
            ctx.messages = refreshed
        return None

    progress = read_session_file_progress(ctx.session_name)
    if on_summarize is not None:
        on_summarize()
    request = _summary_messages(conversation[1], dialogue, progress)
    reply = generate_completion(ctx.client, request).text
    summary, corrections = _summary_reply(reply, progress, dialogue)
    if not summary:
        return summary

    limit = CONFIG.get(PIPELINE_REBIRTH, {}).get("num_messages_kept", 5)
    recent = dialogue[-limit:] if limit > 0 else []
    while recent and recent[0]["role"] == "tool":
        recent.pop(0)
    with session_file_message(ctx.session_name, summary=summary, corrections=corrections) as snapshot:
        context = snapshot or {
            "role": "system",
            "content": get_prompt(PIPELINE_REBIRTH, "summary_context", summary=summary),
        }
        recent_context = get_prompt(PIPELINE_REBIRTH, "recent_context", count=len(recent))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            context,
            {"role": "system", "content": recent_context},
            *recent,
        ]
        messages = sanitize_messages(messages)
        messages.extend(read_project_files())
        save_history(messages, ctx.history_file)
    ctx.messages = messages
    ctx.ctx_tokens = 0
    return summary
