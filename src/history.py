"""Keep the conversation that becomes the next completion's input.

ReplContext holds the current session. History is a JSON list of messages:
user input, generated continuations, and the results of executed tools.
JSON histories are scoped to the launch directory. Markdown session and plan
files belong to the current directory. Repairing tool-call/result pairs keeps
saved input valid for providers.
"""

import json
import os
from pathlib import Path
import sys
import tempfile

from src.config import HISTORY_DIR
from src.display import DIM, RESET
from src.project_files import read_project_files, split_project_files
from src.session_file import refresh_session_file, restore_session_file_reference, session_file_path

SESSION_DIR_KEY = os.getcwd()
UNNAMED_SESSION_LABEL = "default"
RAW_USER_INPUT = "raw_user_input"


def model_message(message):
    """Keep the literal input used for ticket generation local to saved history."""
    if RAW_USER_INPUT not in message:
        return message
    return {key: value for key, value in message.items() if key != RAW_USER_INPUT}


class ReplContext:
    """Mutable REPL state a command handler reads/writes.

    The same state object is used by interactive commands, one-shot flags,
    and the completion pipeline.
    """

    def __init__(self, *, args, console, client, messages,
                 session_name, history_file, ctx_tokens, interactive=True):
        self.args = args
        self.console = console
        self.client = client
        self.messages = messages
        self.session_name = session_name
        self.history_file = history_file
        self.ctx_tokens = ctx_tokens
        self.interactive = interactive
        self.should_exit = False
        self.exit_code = 0  # Status of the latest command or completion turn.

    @property
    def session_file(self):
        """The active session's Markdown file, if present."""
        return session_file_path(self.session_name)


def _encode_path(path):
    # emacs ~/.emacs.d/backup convention: escape '!' then '/' -> '!'
    return os.path.abspath(path).replace("!", "!!").replace("/", "!")


def history_path(name="last_session"):
    return os.path.join(HISTORY_DIR, f"{_encode_path(SESSION_DIR_KEY)}!{name}.json")


def _list_session_names():
    """Names of saved sessions for the current directory.

    Single source for both the `/session` listing and TAB completion.
    """
    os.makedirs(HISTORY_DIR, exist_ok=True)
    prefix = f"{_encode_path(SESSION_DIR_KEY)}!"
    return sorted(f[len(prefix):-5] for f in os.listdir(HISTORY_DIR)
                  if f.startswith(prefix) and f.endswith(".json"))


def plan_file(ctx):
    """Path of this session's checkbox plan: TODO_<session>.md in the working
    directory. Computed at call time from ctx.session_name so it follows
    /session-rename and /session switches automatically."""
    name = ctx.session_name or UNNAMED_SESSION_LABEL
    return os.path.join(os.getcwd(), f"TODO_{name}.md")


def session_vars(ctx):
    """Dynamic per-session prompt variables: usable as {{name}} in any prompt
    (via expand_snippets) and as {name} format vars in pipeline templates."""
    session_file = ctx.session_file
    return {
        "session_name": ctx.session_name or UNNAMED_SESSION_LABEL,
        "session_file": session_file.name if session_file is not None else "(no session file)",
        "plan_file": plan_file(ctx),
    }


def save_history(messages, history_file):
    os.makedirs(HISTORY_DIR, exist_ok=True)
    # Keep the previous conversation available if saving its replacement fails.
    pending = tempfile.NamedTemporaryFile("w", dir=Path(history_file).parent, delete=False)
    try:
        with pending:
            json.dump(messages, pending, indent=2, default=str)
        os.replace(pending.name, history_file)
    finally:
        Path(pending.name).unlink(missing_ok=True)


def load_history(history_file):
    if os.path.isfile(history_file):
        with open(history_file, "r") as f:
            return json.load(f)
    return []


def restore_history(history_file, system_prompt, *, session_name=None, resume_prompt=None):
    """Restore usable conversation state for startup or an active session switch."""
    messages = [restore_session_file_reference(m, session_name)
                for m in sanitize_messages(load_history(history_file))]
    if messages and messages[0]["role"] == "system":
        messages[0]["content"] = system_prompt
    conversation, project_files = split_project_files(messages)
    if not conversation:
        conversation = [{"role": "system", "content": system_prompt}]
    if len(conversation) == 1 and conversation[0]["role"] == "system":
        try:
            conversation = refresh_session_file(conversation, session_name)
        except (OSError, UnicodeError) as error:
            print(f"Could not read session file {session_name}.md: {error}", file=sys.stderr)
        return [*conversation, *(project_files or read_project_files())]
    if resume_prompt and conversation[-1]["role"] != "user":
        messages.append({"role": "system", "content": resume_prompt})
    return messages


def sanitize_messages(messages: list, quiet: bool = False) -> list:
    """Fix corrupted history so it satisfies strict OpenAI/litellm tool-call
    pairing (Ollama is lenient about this; litellm is not).

    - Drop messages with no 'role'.
    - Coerce tool_calls arguments from JSON strings to dicts.
    - Forward: an assistant 'tool_calls' must be answered by one 'tool' message
      per call id, immediately following. If incomplete, drop the tool_calls
      (keeping the assistant's text if any) and discard the partial results.
    - Backward: a 'tool' message with no matching preceding assistant tool_calls
      is an orphan and is dropped — anywhere in the list, not just the tail.
    - Drop a trailing assistant with empty content and no tool_calls.
    """
    if not messages:
        return messages

    original_len = len(messages)

    # Pass 1: drop role-less messages; coerce string tool-call arguments.
    normalized = []
    for msg in messages:
        if "role" not in msg:
            continue
        m = dict(msg)
        if m.get("tool_calls"):
            for tc in m["tool_calls"]:
                func = tc.get("function", {})
                args = func.get("arguments", {})
                if isinstance(args, str):
                    try:
                        func["arguments"] = json.loads(args)
                    except json.JSONDecodeError:
                        func["arguments"] = {}
        normalized.append(m)

    # Pass 2: enforce tool-call pairing in both directions.
    paired = []
    repairs = 0  # in-place fixes (stripped tool_calls) — not captured by len delta
    i = 0
    n = len(normalized)
    while i < n:
        m = normalized[i]
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            ids = [tc.get("id") for tc in m["tool_calls"]]
            # gather the contiguous 'tool' results immediately following
            j = i + 1
            answered = {}
            while j < n and normalized[j].get("role") == "tool":
                answered[normalized[j].get("tool_call_id")] = normalized[j]
                j += 1
            if all(tid in answered for tid in ids):
                paired.append(m)
                for tid in ids:  # canonical order; any extra/dup tools dropped
                    paired.append(answered[tid])
            elif m.get("content"):
                # incomplete tool_calls: keep the text, drop the call + partials
                m2 = dict(m)
                m2.pop("tool_calls", None)
                paired.append(m2)
                repairs += 1
            # else: drop the dangling assistant entirely
            i = j
        elif role == "tool":
            i += 1  # orphan tool result — no assistant block consumed it
        else:
            paired.append(m)
            i += 1

    # Pass 3: drop a trailing assistant with empty content and no tool_calls.
    while len(paired) > 1 and paired[-1].get("role") == "assistant" \
            and not paired[-1].get("content") and not paired[-1].get("tool_calls"):
        paired.pop()

    fixed = (original_len - len(paired)) + repairs
    if fixed:
        print(f"{DIM}(cleaned {fixed} corrupted messages from history){RESET}")
    elif not quiet:
        print(f"{DIM}(history inspected — no corruption found){RESET}")

    return paired
