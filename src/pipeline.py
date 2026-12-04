"""Repeat completion → tool execution → updated history until an answer arrives.

The model only generates output. Python interprets requests, executes tools,
and feeds the results into the next completion. Interactive and one-shot modes
share this pipeline; only presentation and confirmation differ.
"""

import json
import random
import sys

from src.completion import generate_completion
from src.config import CONFIG
from src.display import DIM, QUOTES, RED, RESET, YELLOW, format_quote, render_markdown
from src.history import sanitize_messages, save_history
from src.loop_detection import LoopDetector
from src.tools import TOOLS, execute_tool_calls, parse_tool_calls_from_text


def run_pipeline(ctx, *, interactive):
    """Complete the latest user turn, stopping at an answer, rejection, or limit."""
    ctx.exit_code = 0
    if interactive and QUOTES and random.random() < 0.20:
        print(f"\n{YELLOW}{format_quote(random.choice(QUOTES))}{RESET}\n")
    detector = make_loop_detector()
    for _ in range(CONFIG.get("max_iterations", 10)):
        try:
            ctx.messages = sanitize_messages(ctx.messages, quiet=True)
            completion = generate_completion(ctx.client, ctx.messages,
                                             tools=TOOLS, interactive=interactive)
            ctx.ctx_tokens = max(ctx.ctx_tokens, completion.prompt_tokens)
            calls = requested_tools(completion, interactive=interactive)
            if not calls:
                if not completion.text or not completion.text.strip():
                    raise RuntimeError("Model returned no text or tool calls.")
                finish_turn(ctx, completion.text, interactive=interactive)
                break
            if execute_tool_calls(calls, ctx, detector, interactive=interactive,
                                  assistant_content=completion.text or ""):
                ctx.exit_code = 1
                break
        except KeyboardInterrupt:
            ctx.exit_code = 130
            if interactive:
                print(f"\n{DIM}(interrupted){RESET}")
            break
        except Exception as error:
            ctx.exit_code = 1
            recover_turn(ctx, error, interactive=interactive)
            break
    else:
        ctx.exit_code = 1
        message = f"(stopped after {CONFIG.get('max_iterations', 10)} iterations)"
        if interactive:
            print(f"\n{YELLOW}{message}{RESET}")
        else:
            print(message, file=sys.stderr)


def requested_tools(completion, *, interactive):
    """Interpret native tool requests, or the text fallback used by some models."""
    if completion.tool_calls:
        calls = [(call["name"], call["arguments"]) for call in completion.tool_calls]
    else:
        calls = parse_tool_calls_from_text(completion.text) if completion.text else []
        if calls and interactive:
            print(f"{DIM}(parsed tool call from text){RESET}")
    return [(name, args if isinstance(args, dict) else json.loads(args))
            for name, args in calls]


def finish_turn(ctx, text, *, interactive):
    """Display the final continuation and persist the conversation."""
    if text:
        if interactive:
            render_markdown(text)
        else:
            print(text)
        ctx.messages.append({"role": "assistant", "content": text})
    save_history(ctx.messages, ctx.history_file)


def recover_turn(ctx, error, *, interactive):
    """Report a failed completion and roll back invalid provider input if needed."""
    message = str(error)
    if interactive:
        print(f"\n{RED}Error: {message}{RESET}")
    else:
        print(f"Error: {message}", file=sys.stderr)
    if any(code in message for code in ("400", "401", "422")):
        ctx.messages = sanitize_messages(ctx.messages)
        while len(ctx.messages) > 1 and ctx.messages[-1]["role"] != "user":
            ctx.messages.pop()
        save_history(ctx.messages, ctx.history_file)
        if interactive:
            print(f"{DIM}(rolled back to last clean state — try again){RESET}")


def make_loop_detector():
    """Stop repeating identical actions by adding a corrective tool result."""
    config = CONFIG.get("loop_detection", {})
    return LoopDetector(threshold=config.get("consecutive_threshold", 3),
                        enabled=config.get("enabled", True))
