"""Compress conversation history and record progress for the current session."""

import json

from src.completion import generate_completion
from src.config import CONFIG, get_prompt
from src.history import model_message, sanitize_messages, save_history
from src.project_files import read_project_files, split_project_files
from src.prompt import SYSTEM_PROMPT
from src.session_file import SESSION_FILE_MESSAGE_NAME, refresh_session_file, session_file_message

PIPELINE_REBIRTH = "pipeline_rebirth"


def _summary_messages(previous_context, dialogue):
    # A history-only rebirth stores its previous summary just after the main system prompt.
    if previous_context["role"] == "system":
        dialogue = [previous_context, *dialogue]
    transcript = "\n".join(json.dumps(model_message(message), ensure_ascii=False) for message in dialogue)
    instructions = get_prompt(PIPELINE_REBIRTH, "user_prompt").rstrip()
    return [
        {"role": "system", "content": get_prompt(PIPELINE_REBIRTH, "system_prompt")},
        {"role": "user", "content": f"{instructions}\n\n{transcript}"},
    ]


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

    if on_summarize is not None:
        on_summarize()
    request = _summary_messages(conversation[1], dialogue)
    summary = generate_completion(ctx.client, request).text.strip()
    if not summary:
        return summary

    limit = CONFIG.get(PIPELINE_REBIRTH, {}).get("num_messages_kept", 5)
    recent = dialogue[-limit:] if limit > 0 else []
    while recent and recent[0]["role"] == "tool":
        recent.pop(0)
    with session_file_message(ctx.session_name, summary=summary) as snapshot:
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
