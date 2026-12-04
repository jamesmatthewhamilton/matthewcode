"""Route user input to local commands or to the completion pipeline.

One registry drives slash commands, CLI flags, help, and completion. Aliases
and plan commands feed prompts back through handle_input, so interactive and
one-shot execution follow the same path without the pipeline importing the CLI.
"""

from dataclasses import dataclass, field
from functools import partial
from typing import Callable, Optional
import json
import os
import re
import sys

from rich.markdown import Markdown

from src import connections
from src.completion import generate_completion
from src.config import CONFIG, CONFIG_FILE
from src.connections import LLMConnection, ProviderCatalog
from src.display import (CYAN, DIM, GREEN, RED, RESET, YELLOW,
                         _terminal_width, _tool_summary, render_markdown)
from src.history import (_list_session_names, history_path, load_history, plan_file,
                         restore_history, sanitize_messages, save_history, session_vars)
from src.pipeline import run_pipeline
from src.prompt import SYSTEM_PROMPT, build_prompt, get_prompt
from src.session_file import (SESSION_FILE_MESSAGE_NAME, refresh_session_file,
                              session_file_message, session_file_summary_request)
from src.shell import is_restricted_bash, tool_bash_run
from src.tabcompletion import build_slash_completer
from src.tools import _ask_yes_no, confirm_tool

PIPELINE_PLAN = "pipeline_plan"
PIPELINE_NEXT = "pipeline_next"
UNCHECKED_STEP_RE = re.compile(r"^[ \t]*[-*] \[ \]", re.M)
INLINE_CMD_RE = re.compile(r"!`([^`\n]+)`")

def handle_input(user_input, ctx, *, interactive):
    """Process one line of input: run a !command, dispatch a /command, or run an
    agent turn. The one path shared by the interactive REPL and the one-shot
    --prompt mode."""
    ctx.exit_code = 0
    if try_run_bang_command(user_input, ctx, interactive=interactive):
        return
    if try_dispatch_command(user_input, ctx):
        return
    content = build_prompt(user_input, ctx,
                           expand_commands=partial(expand_inline_commands, interactive=interactive))
    ctx.messages.append({"role": "user", "content": content})
    run_pipeline(ctx, interactive=interactive)


@dataclass(frozen=True)
class Command:
    """One user-facing thing, declared ONCE. `flag_command` holds the bare token
    name(s) — NO `/` or `--`. The surface prefix is added at use-time: `/<token>`
    for the command form, `--<token>` for the flag form. The two booleans decide
    which surfaces this appears on (in help) and is usable from. Both default to
    True — a thing is a command AND a flag unless an entry opts out below."""
    help: str                              # the single description for both surfaces
    flag_command: tuple = ()               # bare token name(s), e.g. ("exit","quit"); no / or --
    run: Optional[Callable] = None         # handler for the command / one-shot flag
    arghint: str = ""                      # "[<name>]" — /help display
    arg_values: Optional[Callable] = None  # tab-completion source for the arg
    flag_kwargs: dict = field(default_factory=dict)  # extra argparse kwargs for the flag
    is_command: bool = True                # shows in /help as /<token> and usable as a command
    is_flag: bool = True                   # shows in --help as --<token> and usable as a flag
    needs_client: bool = False             # one-shot flag runs AFTER provider/client setup
    one_shot: bool = False                 # flag runs run(ctx,"") once, then exits

    def __post_init__(self):
        # Footgun guard: `("session")` is a *string*, not a tuple (missing comma) —
        # iterating it would yield characters ('s','e',...). Coerce a bare string
        # to a 1-tuple so a missing comma can't silently register --s, --e, ...
        if isinstance(self.flag_command, str):
            object.__setattr__(self, "flag_command", (self.flag_command,))


def cmd_help(ctx, arg):
    print(f"{DIM}Commands:{RESET}")
    rows = []
    for c in COMMANDS:
        if not c.is_command:            # flag-only (e.g. --prompt) — see --help
            continue
        label = ", ".join(f"/{t}" for t in c.flag_command)   # add / per surface
        if c.arghint:
            label += f" {c.arghint}"
        rows.append((label, c.help))
    width = max(len(label) for label, _ in rows)
    for label, helptext in rows:
        print(f"  {label:<{width}}  {helptext}")


def cmd_verbose(ctx, arg):
    ctx.args.verbose = not ctx.args.verbose
    print(f"{DIM}Verbose: {'on' if ctx.args.verbose else 'off'}{RESET}")


def cmd_yes(ctx, arg):
    ctx.args.yes = not ctx.args.yes
    print(f"{DIM}Auto-approve: {'on' if ctx.args.yes else 'off'}{RESET}")


def cmd_exit(ctx, arg):
    print(f"{DIM}Bye!{RESET}")
    ctx.should_exit = True


def cmd_clear(ctx, arg):
    # Empty the CURRENT session in place (keep its name/file) and persist — so
    # `--session X --clear` actually wipes X, and /clear wipes the open session.
    ctx.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    ctx.ctx_tokens = 0
    save_history(ctx.messages, ctx.history_file)
    print(f"{DIM}Conversation cleared.{RESET}")


def cmd_history(ctx, arg):
    """Render the session as a chronological transcript — one rich Panel per turn,
    colour-coded by role, with prose as Markdown, tool results as pretty JSON, and
    tool calls as concise `→ name summary` lines (no raw JSON blobs)."""
    from rich.console import Group
    from rich.json import JSON
    from rich.panel import Panel

    if not ctx.messages:
        print(f"{DIM}No history.{RESET}")
        return

    ROLE_STYLE = {"user": "cyan", "assistant": "green", "system": "dim", "tool": "yellow"}

    def _panel(i, msg):
        role = msg.get("role", "?")
        parts = []
        content = msg.get("content")
        if content:
            if role in ("user", "assistant", "system"):
                parts.append(Markdown(content if isinstance(content, str) else str(content)))
            else:                                   # tool result: pretty JSON, else plain text
                try:
                    parts.append(JSON(content))
                except (ValueError, TypeError):
                    parts.append(str(content))
        for tc in msg.get("tool_calls") or []:      # de-mangle tool calls → one tidy line
            fn = tc.get("function", tc)
            name = fn.get("name", "?")
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            parts.append(f"[bold]→ {name}[/]  [dim]{_tool_summary(name, args)}[/]")
        body = Group(*parts) if parts else "[dim](no content)[/dim]"
        return Panel(body, title=f"#{i} · {role}", title_align="left",
                     border_style=ROLE_STYLE.get(role, "white"), padding=(0, 1))

    # Print straight to the terminal — rich emits colour, the terminal interprets it,
    # and rich auto-strips colour when piped to a file. (Paging via `less` was the
    # bug: it showed the colour codes as literal `ESC[..m` text unless run with -R.
    # Want paging? `matthewcode --history | less -R`.)
    for i, msg in enumerate(ctx.messages):
        ctx.console.print(_panel(i, msg))


def cmd_diagnose(ctx, arg):
    """Display diagnostics collected by the connection helpers."""
    base_url = connections.provider_base_url(ctx.args.provider)
    print(f"{DIM}── /diagnose {ctx.args.provider} ──{RESET}")
    print(f"  base_url: {base_url or '(none)'}")
    for path, code, dt, body in connections.probe_provider(ctx.args.provider):
        color = GREEN if code == 200 else RED
        print(f"  {color}{path:<10} {code} ({dt*1000:.0f}ms){RESET}")
        if body and (code != 200 or path == "/api/ps"):
            print(f"    {DIM}{body}{RESET}")
    handle = connections.active_session(ctx.args.provider)
    if handle is not None:
        print(f"  {DIM}Slurm: cluster={handle.cluster}, job={handle.job_id}, "
              f"remote={handle.remote_host}:{handle.remote_port}, gpu={handle.gpu_info}{RESET}")
        print(f"  {DIM}Check the job manually:{RESET}")
        print(f"    ssh {handle.ssh_target} 'squeue -j {handle.job_id}; "
              f"tail -50 ~/log/{handle.name}-{handle.job_id}.log'")
    elif base_url and ("localhost" in base_url or "127.0.0.1" in base_url):
        print(f"  {DIM}Local Ollama; if /api/tags hangs run 'pkill ollama' and restart.{RESET}")


def cmd_kill_model(ctx, arg):
    """Ask the connection helpers to stop the provider and display the result."""
    managed, target = connections.terminate_provider(ctx.args.provider)
    if target:
        print(f"{GREEN}/kill-model: terminated {target}.{RESET}")
    elif managed:
        print(f"{YELLOW}No local 'ollama serve' process was running.{RESET}")
    else:
        base_url = connections.provider_base_url(ctx.args.provider)
        print(f"{YELLOW}Provider '{ctx.args.provider}' is at {base_url or '?'}; "
              f"not managed by matthewcode (not local, no Slurm session).{RESET}")


def cmd_name(ctx, arg):
    if not arg:
        if ctx.session_name:
            print(f"{DIM}Current session: '{ctx.session_name}'{RESET}")
        else:
            print(f"{DIM}Session unnamed. Usage: /name <session_name>{RESET}")
        return
    new_name = arg.strip()
    new_history_file = history_path(new_name)
    if os.path.isfile(new_history_file) and new_name != ctx.session_name:
        if not _ask_yes_no(f"{YELLOW}Session '{new_name}' exists. Overwrite? [y/N] ", default_yes=False):
            print(f"{DIM}Cancelled.{RESET}")
            return
    ctx.session_name = new_name
    ctx.history_file = new_history_file
    save_history(ctx.messages, ctx.history_file)
    print(f"{DIM}Session saved as '{ctx.session_name}'{RESET}")


def cmd_session(ctx, arg):
    if not arg:
        sessions = _list_session_names()
        if sessions:
            print(f"{DIM}Saved sessions:{RESET}")
            for s in sessions:
                marker = f" {CYAN}<--- [Active]{RESET}" if s == (ctx.session_name or "last_session") else ""
                msgs = load_history(history_path(s))
                print(f"  {s} ({len(msgs)} messages){marker}")
        else:
            print(f"{DIM}No saved sessions.{RESET}")
        return
    new_session = arg.strip()
    save_history(ctx.messages, ctx.history_file)            # save current before switching
    ctx.session_name = new_session
    ctx.history_file = history_path(new_session)
    ctx.messages = restore_history(ctx.history_file, SYSTEM_PROMPT, session_name=new_session)
    if os.path.isfile(ctx.history_file):
        print(f"{DIM}Switched to '{ctx.session_name}' ({len(ctx.messages)} messages){RESET}")
    else:
        print(f"{DIM}Created new session '{ctx.session_name}'{RESET}")
    ctx.ctx_tokens = 0


def cmd_provider(ctx, arg):
    if not arg:
        # offline listing from config (no connection / Slurm spin-up)
        paths = (os.path.expanduser("~/.llm-connections/config.yaml"), CONFIG_FILE)
        catalog = ProviderCatalog.from_paths(paths)
        print(f"{DIM}Providers:{RESET}")
        for p in catalog:
            marker = f" {CYAN}<--- [Active]{RESET}" if p.name == ctx.args.provider else ""
            print(f"  {p.name} ({p.model}){marker}")
        return
    name = arg.strip()
    try:
        ctx.client = LLMConnection.get(name)
        ctx.args.provider = name
        print(f"{DIM}Switched to {ctx.client}{RESET}")
    except KeyError as e:
        print(f"{RED}{e}{RESET}")


def cmd_rebirth(ctx, arg):
    recent_msgs = [msg for msg in ctx.messages[1:]
                   if msg["role"] != "system" and msg.get("name") != SESSION_FILE_MESSAGE_NAME]
    try:
        if len(recent_msgs) < 2:
            refreshed = refresh_session_file(ctx.messages, ctx.session_name)
            if refreshed != ctx.messages:
                save_history(refreshed, ctx.history_file)
                ctx.messages = refreshed
            print(f"{DIM}Nothing to compress.{RESET}")
            return
        RED_BG = "\033[41;30m"
        rebirth_text = " Now I must destroy myself to be born again anew... 🧎 "
        visible_len = len(rebirth_text) + 1   # emoji takes 2 columns
        dash_len = _terminal_width() - visible_len
        print(RED_BG + rebirth_text + RESET + RED + "—" * max(dash_len, 0) + RESET)
        old_count = len(ctx.messages)
        old_tokens = ctx.ctx_tokens

        summarize_messages = [{"role": "system", "content": get_prompt("pipeline_rebirth", "system_prompt")}]
        request = session_file_summary_request(ctx.session_name, recent_msgs)
        if request is None:
            summarize_messages.extend(ctx.messages[1:])
            request = {"role": "user", "content": get_prompt("pipeline_rebirth", "user_prompt")}
        summarize_messages.append(request)
        response = generate_completion(ctx.client, summarize_messages)
        summary_text = response.text.strip()

        if not summary_text:
            _command_error(ctx, "Failed to generate summary.")
            return

        num_kept = CONFIG.get("pipeline_rebirth", {}).get("num_messages_kept", 5)
        recent_msgs = recent_msgs[-num_kept:] if num_kept > 0 else []
        # Drop leading orphan tool results so the window starts on a clean boundary.
        while recent_msgs and recent_msgs[0].get("role") == "tool":
            recent_msgs.pop(0)
        with session_file_message(ctx.session_name, summary=summary_text) as snapshot:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                snapshot or {"role": "system", "content": f"Previous conversation summary:\n{summary_text}"},
                {"role": "system", "content": f"The following {len(recent_msgs)} message(s) are the most recent user requests from before the conversation was compressed:"},
            ] + recent_msgs
            messages = sanitize_messages(messages)
            save_history(messages, ctx.history_file)
        ctx.messages = messages
        ctx.ctx_tokens = 0
        print(f"{DIM}Rebirth complete: {old_count} messages → {len(ctx.messages)}, "
              f"{old_tokens} tokens → {len(summary_text)} chars{RESET}")
        render_markdown(summary_text)
    except Exception as e:
        _command_error(ctx, f"Rebirth failed: {e}")


def _alias_spec(token):
    """(help, prompt) for config.yaml aliases.<token>. A value is either the
    prompt string itself, or a mapping with `prompt` and an optional `help`."""
    spec = (CONFIG.get("aliases") or {}).get(token, "")
    if isinstance(spec, dict):
        return spec.get("help", ""), spec.get("prompt", "")
    return "", spec


def _dispatch_prompt(ctx, prompt, arg=""):
    """Shared tail of every config-backed prompt command (aliases AND pipeline
    commands like /plan, /next): paste the typed arg at the bottom of the
    configured prompt, then run it through the one shared input path."""
    if arg:
        prompt = f"{prompt}\n\n{arg}"
    handle_input(prompt, ctx, interactive=ctx.interactive)


def _prompt_command(token):
    """Build a run() for an alias command/flag: a commonly-used prompt kept in
    config.yaml under aliases.<token> so users can edit it without code. Any text
    typed after the token is pasted at the bottom of the configured prompt. The
    same handler serves /<token> (runs in the REPL) and --<token> (one-shot, then
    exits); ctx.interactive decides which."""
    def run(ctx, arg):
        _, prompt = _alias_spec(token)
        if not prompt:
            print(f"{RED}No prompt configured for '{token}' (aliases.{token} in config.yaml).{RESET}")
            return
        _dispatch_prompt(ctx, prompt, arg)
    return run


def cmd_plan(ctx, arg):
    """/plan — no arg shows the session's plan file (pure file read, no model
    call, matching the /session and /provider convention); /plan <description>
    asks the model to create or revise the checkbox plan."""
    path = plan_file(ctx)
    if not arg:
        if os.path.isfile(path):
            with open(path, "r") as f:
                render_markdown(f.read())
        else:
            print(f"{DIM}No plan file at {path}. Usage: /plan <description>{RESET}")
        return
    prompt = get_prompt(PIPELINE_PLAN, "user_prompt", **session_vars(ctx))
    _dispatch_prompt(ctx, prompt, arg)


def cmd_next(ctx, arg):
    """/next — execute the first unchecked step of the session's plan. Missing
    file and all-steps-checked are detected locally so no model turn is spent
    on a no-op; any typed arg is passed along as extra guidance for the step."""
    path = plan_file(ctx)
    if not os.path.isfile(path):
        print(f"{DIM}No plan file at {path}. Create one with /plan <description>.{RESET}")
        return
    with open(path, "r") as f:
        content = f.read()
    step = UNCHECKED_STEP_RE.search(content)
    if not step:
        print(f"{DIM}All steps in {path} are complete.{RESET}")
        return
    first_index = content[:step.start()].count("\n")
    first_line = content.splitlines()[first_index]
    prompt = get_prompt(PIPELINE_NEXT, "user_prompt", **session_vars(ctx))
    _dispatch_prompt(ctx, prompt, arg)
    if ctx.exit_code:
        return
    # A generated checklist is not evidence that the plan on disk was updated.
    try:
        with open(path, "r") as f:
            lines = f.read().splitlines()
    except OSError as error:
        _command_error(ctx, f"Could not verify the plan: {error}")
        return
    checked = first_line.replace("[ ]", "[x]", 1)
    checked_forms = (checked, checked.replace("[x]", "[X]", 1))
    if len(lines) <= first_index or lines[first_index] not in checked_forms:
        _command_error(ctx, f"The step was not marked complete in {path}. "
                           "Inspect the work before retrying; it may be partially done.")


def _command_error(ctx, message):
    """Report a shared command failure in both the REPL and one-shot CLI."""
    ctx.exit_code = 1
    stream = None if ctx.interactive else sys.stderr
    print(f"{RED}Error: {message}{RESET}" if ctx.interactive else f"Error: {message}", file=stream)


# THE single list. Each entry has bare `flag_command` token(s); `is_command` and
# `is_flag` decide which surfaces it appears on. /<token> and --<token> are built
# at use-time. /help shows is_command entries; --help shows is_flag entries.
COMMANDS = [
    Command(flag_command=("help",),
            help="Show this help.",
            run=cmd_help,
            is_flag=False),                 # --help is argparse's builtin
    Command(flag_command=("exit", "quit"),
            help="Exit MatthewCode",
            run=cmd_exit,
            is_flag=False),                 # --exit would be a no-op
    Command(flag_command=("clear",),
            help="Delete all conversation history.",
            run=cmd_clear,
            one_shot=True),
    Command(flag_command=("history",),
            help="Print session history.",
            run=cmd_history,
            one_shot=True),
    Command(flag_command=("rebirth",),
            help="Compress the conversation and record progress in the Markdown session file if it exists.",
            run=cmd_rebirth,
            is_flag=False),
    Command(flag_command=("plan",),
            help="Show the session's plan (TODO_<session>.md). With <arg>, create or revise it as a checkbox to-do list.",
            run=cmd_plan,
            arghint="[<description>]",
            needs_client=True,
            one_shot=True),
    Command(flag_command=("next",),
            help="Execute the first unchecked step of the session's plan, mark it done, then stop.",
            run=cmd_next,
            arghint="[<guidance>]",
            needs_client=True,
            one_shot=True),
    Command(flag_command=("session",),
            help="List sessions or open <arg>. A fresh session reads <arg>.md if present. Refer to it in chat with {{session_file}}.",
            run=cmd_session,
            arghint="[<arg>]",
            arg_values=_list_session_names,
            flag_kwargs={"dest": "resume_name", "default": None, "metavar": "<arg>"}),
    Command(flag_command=("session-rename",),
            help="Set this current session's name to <arg>.",
            run=cmd_name,
            arghint="[<arg>]",
            is_flag=False),
    Command(flag_command=("sessions-list",),
            help="List all sessions.",
            run=cmd_session,
            one_shot=True),
    Command(flag_command=("provider",),
            help="Switch to provider <arg>.",
            run=cmd_provider,
            arghint="[<arg>]",
            arg_values=LLMConnection.list_providers,
            flag_kwargs={"default": "default", "metavar": "<arg>"}),
    Command(flag_command=("providers-list",),
            help="List all providers.",
            run=cmd_provider,
            one_shot=True),
    Command(flag_command=("verbose",),
            help="Toogle displaying of detailed tool calls.",
            run=cmd_verbose,
            flag_kwargs={"action": "store_true", "default": CONFIG.get("verbose", False)}),
    Command(flag_command=("kill",),
            help="Terminate the active LLM. Works for local ollama serve or slurm job.",
            run=cmd_kill_model,
            needs_client=True,
            one_shot=True),
    Command(flag_command=("diagnose",),
            help="Provider connection diagnostics.",
            run=cmd_diagnose,
            needs_client=True,
            one_shot=True),
    Command(flag_command=("yes",),
            help="Toggle approval of tool calls.",
            run=cmd_yes,
            flag_kwargs={"action": "store_true", "default": CONFIG.get("auto_approve", True)}),
    Command(flag_command=("prompt",),
            help="Run a single prompt non-interactively then exit.",
            flag_kwargs={"nargs": "?", "const": "-", "default": None, "metavar": "<prompt>"},
            is_command=False),
]
# Aliases (config.yaml: aliases.<token>): every configured alias becomes its own
# /<token> command and --<token> one-shot flag, named after its config key — add
# any number without touching code. As a flag it runs once against the client and
# exits; as a command it runs inside the REPL. A token that collides with a
# built-in command above is skipped (the built-in wins).
COMMANDS += [
    Command(flag_command=(token,),
            help=_alias_spec(token)[0] or f"Run the '{token}' alias prompt from config.yaml.",
            run=_prompt_command(token),
            needs_client=True,
            one_shot=True)
    for token in (CONFIG.get("aliases") or {})
    if token not in {t for c in COMMANDS for t in c.flag_command}
]
COMMAND_BY_TOKEN = {tok: c for c in COMMANDS if c.is_command for tok in c.flag_command}


def _flag_dest(c):
    """argparse dest for an is_flag entry: explicit flag_kwargs['dest'], else the
    first bare token with dashes normalized (e.g. 'kill-model' → 'kill_model')."""
    return c.flag_kwargs.get("dest") or c.flag_command[0].replace("-", "_")


def try_dispatch_command(user_input, ctx):
    """If `user_input` is a registered /command, run it against `ctx` and return
    True; otherwise return False. This is the ONE dispatch path, shared by the
    interactive REPL and the one-shot --prompt mode — so every command is reachable
    from both, with no per-mode or per-command special-casing to maintain."""
    if not user_input.startswith("/"):
        return False
    head, _, raw_arg = user_input[1:].partition(" ")
    cmd = COMMAND_BY_TOKEN.get(head)
    if cmd is None:
        return False
    cmd.run(ctx, raw_arg.strip())
    return True


def _completer_from_commands():
    """Build the REPL TAB completer from the command registry."""
    return build_slash_completer(
        [f"/{tok}" for c in COMMANDS if c.is_command for tok in c.flag_command],
        arg_value_funcs={
            f"/{tok}": c.arg_values
            for c in COMMANDS if c.is_command and c.arg_values
            for tok in c.flag_command
        },
    )


def run_prompt_command(cmd, *, interactive):
    """Run one prompt-embedded bash command — the single executor behind both
    !`command` inline injection and a !command line typed at the prompt.
    Restricted commands follow the restricted_bash_commands rule: y/N confirm
    when interactive, skipped when not. Returns the cleaned output."""
    if is_restricted_bash("bash_run", {"command": cmd}):
        if not interactive or not confirm_tool("bash_run", {"command": cmd}, restricted=True):
            return f"[skipped restricted command: {cmd}]"
    out = tool_bash_run(cmd)
    out = re.sub(r"\n?\[exit code: 0\]$", "", out)   # success marker is noise in a prompt
    out = out.rstrip("\n")   # trailing-newline strip, same as $(...) substitution
    if out == "(no output, exit 0 — command succeeded)":
        out = "(empty)"   # unambiguous for prompt rules that branch on empty output
    return out


def expand_inline_commands(text, *, interactive, expand_variables=str):
    """Claude Code-style dynamic context injection: replace each !`command` in a
    prompt with the command's output before it is sent to the model. Runs for
    every prompt source (REPL, --prompt, aliases)."""
    # Parse command boundaries before inserting filenames that may contain backticks.
    parts = []
    start = 0
    for match in INLINE_CMD_RE.finditer(text):
        parts.append(expand_variables(text[start:match.start()]))
        cmd = expand_variables(match.group(1))
        out = run_prompt_command(cmd, interactive=interactive)
        if interactive:
            print(f"{DIM}!`{cmd}` → {len(out)} chars{RESET}")
        parts.append(out)
        start = match.end()
    parts.append(expand_variables(text[start:]))
    return "".join(parts)


def try_run_bang_command(user_input, ctx, *, interactive):
    """If `user_input` is a !command line (e.g. '!git st'), run it immediately
    and return True; otherwise return False. Checked before /command dispatch
    and before any model turn, so a typed bash command always wins. The output
    is shown to the user and recorded in the conversation as context for later
    turns — no model call is made. A line starting with !` falls through so the
    inline !`command` injection form keeps working as a prompt."""
    if not user_input.startswith("!") or user_input.startswith("!`"):
        return False
    cmd = user_input[1:].strip()
    if not cmd:
        return False
    out = run_prompt_command(cmd, interactive=interactive)
    print(out)
    ctx.messages.append({"role": "user",
                         "content": get_prompt("pipeline_bang_command", "user_prompt",
                                               command=cmd, output=out)})
    save_history(ctx.messages, ctx.history_file)
    return True
