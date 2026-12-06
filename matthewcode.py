#!/usr/bin/env python3
"""Start MatthewCode: configure the CLI, open a session, and route user input.

Follow src/commands.py into src/pipeline.py to see the completion workflow.
Model connections, prompt construction, tools, history, and display each have
one module; the launcher only connects those components.
"""

import argparse
import os
import sys

from prompt_toolkit import prompt as pt_prompt
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.history import FileHistory
from prompt_toolkit.shortcuts import CompleteStyle

from src import commands, connections
from src.config import HISTORY_DIR, get_prompt
from src.display import DIM, RED, RESET, console, _terminal_width, render_terminal_bar, show_splash
from src.history import ReplContext, load_history, restore_history, save_history, history_path
from src.prompt import SYSTEM_PROMPT


def main(argv=None):
    """Run one command or prompt, or enter the interactive input loop."""
    parser = build_parser()
    args = parser.parse_args(argv)
    oneshot = select_command(args)

    # Help and offline commands must work without starting a model or Slurm job.
    if oneshot is not None and not oneshot.needs_client:
        ctx = create_context(args, offline=True)
        oneshot.run(ctx, getattr(args, commands._flag_dest(oneshot)).strip())
    else:
        connections.load_providers(args.provider)
        try:
            client = connections.LLMConnection.get(args.provider)
        except KeyError as error:
            print(f"{RED}{error}{RESET}")
            return 1
        ctx = create_context(args, client=client, interactive=oneshot is None and args.prompt is None)
        if args.prompt is not None:
            args.yes = True  # --prompt has no terminal for approval questions
            text = sys.stdin.read().strip() if args.prompt == "-" else args.prompt
            if not text:
                print("No input received.", file=sys.stderr)
                return 1
            commands.handle_input(text, ctx, interactive=False)
        elif oneshot is not None:
            oneshot.run(ctx, getattr(args, commands._flag_dest(oneshot)).strip())
        else:
            show_splash(client, ctx.ctx_tokens)
            run_interactive(ctx)
    save_history(ctx.messages, ctx.history_file)
    return ctx.exit_code


def build_parser():
    """Build flags from the same registry used by slash commands and completion."""
    parser = argparse.ArgumentParser(
        description="MatthewCode - Matthew Hamilton's personal agentic coding assistant.",
        epilog=connections._providers_help_text(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
    )
    help_command = commands.COMMAND_BY_TOKEN.get("help")
    parser.add_argument("-h", "--help", action="help",
                        help=help_command.help if help_command else "Show this help and exit")
    for command in commands.COMMANDS:
        if command.is_flag:
            kwargs = dict(command.flag_kwargs)
            if command.one_shot:
                kwargs.setdefault("nargs", "?")
                kwargs.setdefault("const", "")
                kwargs.setdefault("default", None)
                kwargs.setdefault("metavar", "<arg>")
            parser.add_argument(*[f"--{token}" for token in command.flag_command],
                                help=command.help, **kwargs)
    return parser


def select_command(args):
    """Select one-shot execution and reject conflicting modes before connecting."""
    active = [command for command in commands.COMMANDS if command.one_shot
              and getattr(args, commands._flag_dest(command)) is not None]
    modes = [f"--{command.flag_command[0]}" for command in active]
    if args.prompt is not None:
        modes.append("--prompt")
    if len(modes) > 1:
        print(f"{RED}[Error] Pick one. These cannot be logically combined: "
              f"{', '.join(modes)}{RESET}", file=sys.stderr)
        raise SystemExit(2)
    return active[0] if active else None


def create_context(args, *, client=None, interactive=False, offline=False):
    """Restore the directory's session and construct shared conversation state."""
    name = args.resume_name
    history_file = history_path(name) if name else history_path()
    if not offline:
        if name and not os.path.isfile(history_file):
            print(f"{DIM}Created new session '{name}'{RESET}")
        elif not name:
            legacy = os.path.join(HISTORY_DIR, "last_session.json")
            if os.path.isfile(legacy) and not os.path.isfile(history_file):
                os.makedirs(HISTORY_DIR, exist_ok=True)
                os.rename(legacy, history_file)
    messages = (load_history(history_file) if offline else
                restore_history(history_file, SYSTEM_PROMPT, session_name=name,
                                resume_prompt=get_prompt("pipeline_session_resume", "system_prompt")))
    if not offline and interactive and os.path.isfile(history_file):
        label = f"session '{name}'" if name else "last session"
        print(f"{DIM}Resumed {label} ({len(messages)} messages){RESET}")
    tokens = 0 if offline else sum(len(str(message.get("content", ""))) for message in messages) // 4
    return ReplContext(args=args, console=console, client=client, messages=messages,
                       session_name=name, history_file=history_file, ctx_tokens=tokens,
                       interactive=interactive)


def run_interactive(ctx):
    """Read terminal input and send each line through the shared command router."""
    os.makedirs(HISTORY_DIR, exist_ok=True)
    history = FileHistory(os.path.join(HISTORY_DIR, "prompt_history"))
    completer = commands._completer_from_commands()
    while True:
        try:
            print(render_terminal_bar(ctx, _terminal_width()))
            text = pt_prompt(ANSI("◗ "), history=history, completer=completer,
                             complete_while_typing=False,
                             complete_style=CompleteStyle.READLINE_LIKE).strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{DIM}Bye!{RESET}")
            break
        if not text:
            continue
        commands.handle_input(text, ctx, interactive=True)
        if ctx.should_exit:
            break
        if sys.stdin.isatty() and sys.stdout.isatty():
            ctx.console.bell()


if __name__ == "__main__":
    sys.exit(main())
