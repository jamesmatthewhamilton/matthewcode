"""Build model input from templates, user text, and session variables.

Prompt construction transforms text. Shell substitutions are supplied by the
caller so this module never executes commands or connects to a model itself.
Conversation history is passed separately to the completion step.
"""

import os
import re

from src.config import CONFIG
from src.history import session_vars

PROMPT_VARS = {
    "home_dir": os.path.expanduser("~"),
    "working_dir": os.getcwd(),
    "project_root": os.getcwd(),
}
SNIPPET_RE = re.compile(r"\{\{(\w+)\}\}")

def get_prompt(pipeline: str, prompt_type: str, **extra_vars) -> str:
    """Get a prompt from config. pipeline='pipeline_main', prompt_type='system_prompt'."""
    template = CONFIG.get(pipeline, {}).get(prompt_type, "")
    if not template:
        raise ValueError(f"Missing prompt: {pipeline}.{prompt_type} not found in config.yaml")
    all_vars = {**PROMPT_VARS, **extra_vars}
    return template.format(**all_vars)


def expand_snippets(text, ctx=None):
    """Replace each {{name}} in a prompt with config.yaml snippets.<name>, so
    shared fragments (e.g. commit rules) are written once and reused inline by
    any alias or typed prompt. When a ctx is given, the dynamic session_vars
    built-ins (session_name, plan_file) are also available — those names are
    reserved and win over same-named config snippets. Unknown names are left
    untouched."""
    snippets = dict(CONFIG.get("snippets") or {})
    if ctx is not None:
        snippets.update(session_vars(ctx))
    return SNIPPET_RE.sub(
        lambda m: str(snippets.get(m.group(1), m.group(0))).rstrip("\n"), text)


SYSTEM_PROMPT = get_prompt("pipeline_main", "system_prompt")


def build_prompt(text, ctx, *, expand_commands):
    """Expand snippets before shell substitutions, then format the user message."""
    text = expand_snippets(text, ctx)
    text = expand_commands(text)
    return get_prompt("pipeline_main", "user_prompt", user_input=text, **session_vars(ctx))
