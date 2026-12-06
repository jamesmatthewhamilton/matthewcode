"""Present the pipeline's progress and results in the terminal.

Rendering stays here so the completion pipeline can concentrate on messages,
model output, and tools. Interactive output includes Markdown and animations;
tool logs go to stderr in one-shot mode to keep the answer on stdout clean.
"""

import json
import os
import random
import sys
import time

from rich.console import Console
from rich.markdown import Markdown
from rich.theme import Theme

from src.config import QUOTES_FILE, THINKING_FILE

console = Console(theme=Theme({
    "info": "dim",
    "warning": "yellow",
    "error": "bold red",
    "success": "green",
    "prompt": "green",
}))

# ANSI colors (kept for simple inline use)
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"


def render_markdown(text: str):
    """Render markdown text (tables, code blocks, bold, etc.) to terminal."""
    if not text.strip():
        return
    try:
        console.print(Markdown(text))
    except Exception:
        # Fallback to plain text if rich fails
        print(text)


def load_quotes() -> list:
    """Load config/quotes.json: a list of records, each with a `text` map keyed
    by language code (always including 'en'), plus `author` and the optional
    `original` (which language key is the source text) and `source`. Keyed by
    language rather than a field per language so adding a language is just
    another key — no schema or consumer change."""
    with open(QUOTES_FILE, "r") as f:
        return json.load(f)


def format_quote(quote: dict) -> str:
    """Render one quote record for display: source-language line (when it isn't
    English), then the English, then the attribution. Absent optional fields
    just drop their line, so a bare {text: {en}, author} record renders too."""
    original = quote.get("original", "en")
    lines = [quote["text"][original]]
    if original != "en":
        lines.append(quote["text"]["en"])
    attribution = f"— {quote['author']}"
    if quote.get("source"):
        attribution += f", {quote['source']}"
    lines.append(attribution)
    return "\n".join(lines)


def load_thinking_tiers() -> list:
    """Load config/thinking.json: spinner vocabulary layered by how long the
    turn has been running. Each tier carries its own `min_seconds` threshold, so
    adding or retiming a tier is a data edit — no tier name is known to code."""
    with open(THINKING_FILE, "r") as f:
        return sorted(json.load(f), key=lambda tier: tier["min_seconds"])


def thinking_word(elapsed: float) -> str:
    """Pick a spinner word for a turn that has run `elapsed` seconds: the last
    tier whose threshold has been passed, so the vocabulary intensifies as the
    turn drags on and the word itself reports progress."""
    tier = THINKING_TIERS[0]
    for candidate in THINKING_TIERS:
        if elapsed >= candidate["min_seconds"]:
            tier = candidate
    return random.choice(tier["words"])


QUOTES = load_quotes()
THINKING_TIERS = load_thinking_tiers()


def _tty_requested(value):
    """Interpret the tool argument for its display label, including JSON strings."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def _tool_summary(name, args):
    if name == "file_read": return args.get("path", "?")
    if name == "file_write": return f"{args.get('path', '?')} ({len(args.get('content', ''))} chars)"
    if name == "file_edit": return args.get("path", "?")
    if name == "bash_run":
        cmd = args.get("command", "?")
        prefix = "(tty) " if _tty_requested(args.get("tty")) else ""
        return prefix + (cmd if len(cmd) < 60 else cmd[:57] + "...")
    if name == "dir_list": return args.get("path", ".")
    if name == "file_find": return args.get("pattern", "?")
    if name == "file_grep": return args.get("pattern", "?")
    return str(args)


def _log_tool_call(name, args, *, interactive, verbose):
    """Announce a tool call in the log. bash_run always prints its FULL command
    on its own unstyled line — however long — so it can be double-clicked/
    selected and copied verbatim; other tools get the compact one-line summary.
    Interactive output goes to stdout (dimmed); non-interactive goes to stderr so
    it never mixes into --prompt's result on stdout."""
    stream = None if interactive else sys.stderr
    dim, reset = (DIM, RESET) if interactive else ("", "")
    if interactive and verbose:
        print(f"{dim}[tool: {name}({json.dumps(args, indent=2)})]{reset}", file=stream)
    elif name == "bash_run":
        tty = " (tty)" if _tty_requested(args.get("tty")) else ""
        print(f"{dim}[bash_run{tty}]{reset}", file=stream)
        print(args.get("command", ""), file=stream)  # plain + own line = easy copy
    else:
        print(f"{dim}[{name}: {_tool_summary(name, args)}]{reset}", file=stream)


_TERMINAL_BAR_REPEATED_CHAR = "—"
_TERMINAL_BAR_REPEATED_CHAR_COLOR = "RAINBOW"
_TERMINAL_BAR_NOTIFICATIONS_COLOR = "RAINBOW"
_TERMINAL_BAR_RAINBOW = ["91", "93", "92", "96", "94", "95"]


def _num_ctx(client):
    """The provider's configured num_ctx, or 0 when unknown."""
    return getattr(client, "_provider", None) and client._provider.config.get("num_ctx", 0) or 0


def _notif_tokens(ctx):
    """Notification: context-token usage, with a threshold colour override."""
    if ctx.ctx_tokens <= 0:
        return None
    num_ctx = _num_ctx(ctx.client)
    text = f"[{ctx.ctx_tokens}/{num_ctx} tokens]" if num_ctx else f"[{ctx.ctx_tokens} tokens]"
    if ctx.ctx_tokens >= 200000:
        return text, "5;41;30"   # blinking red bg, black text
    if ctx.ctx_tokens >= 120000:
        return text, "5;43;30"   # blinking yellow bg, black text
    return text


def _notif_session(ctx):
    """Notification: the open session's name."""
    return ctx.session_name or None


_TERMINAL_BAR_LEFT = []                                 # ≤2 producers (left-to-right)
_TERMINAL_BAR_RIGHT = [_notif_tokens, _notif_session]   # ≤2 producers


def _terminal_width(default=80):
    try:
        return os.get_terminal_size().columns
    except OSError:
        return default


def show_rebirth_banner():
    text = " Now I must destroy myself to be born again anew... 🧎 "
    width = len(text) + 1  # The emoji occupies two terminal columns.
    print("\033[41;30m" + text + RESET + RED + "—" * max(_terminal_width() - width, 0) + RESET)


def _colorize(text, color, counter):
    """Colour `text` with `color` — an ANSI SGR code (e.g. "36"), or one of:
    "RAINBOW"        — each char the next colour in _TERMINAL_BAR_RAINBOW, advancing
                       `counter` (a 1-element list) so the cycle flows continuously
                       across the whole bar (fill AND chips);
    "RANDOM_RAINBOW" — (secret) each char a random colour from _TERMINAL_BAR_RAINBOW,
                       duplicates allowed (no cycle, ignores `counter`)."""
    if not text:
        return ""
    if color not in ("RAINBOW", "RANDOM_RAINBOW"):
        return f"\033[{color}m{text}{RESET}"
    out = []
    for ch in text:
        if color == "RANDOM_RAINBOW":
            code = random.choice(_TERMINAL_BAR_RAINBOW)
        else:
            code = _TERMINAL_BAR_RAINBOW[counter[0] % len(_TERMINAL_BAR_RAINBOW)]
            counter[0] += 1
        out.append(f"\033[{code}m{ch}")
    return "".join(out) + RESET


def _bar_fill(n, counter):
    """`n` chars of the repeated sequence, coloured per _TERMINAL_BAR_REPEATED_CHAR_COLOR."""
    if n <= 0:
        return ""
    seq = _TERMINAL_BAR_REPEATED_CHAR
    return _colorize((seq * (n // len(seq) + 1))[:n], _TERMINAL_BAR_REPEATED_CHAR_COLOR, counter)


def render_terminal_bar(ctx, width):
    """The full-width banner bar: up to two notifications per side, each separated
    from the fill by two chars of the repeated sequence; the middle expands to fill.
    One shared counter → RAINBOW (fill and/or chips) flows continuously across the bar."""
    def resolve(notifs):                     # → [(chip_text, colour_override), ...]
        chips = []
        for n in notifs[:2]:
            r = n(ctx)
            if not r:
                continue
            text, override = r if isinstance(r, tuple) else (r, None)
            if text:
                chips.append((f" {text} ", override))
        return chips

    left, right = resolve(_TERMINAL_BAR_LEFT), resolve(_TERMINAL_BAR_RIGHT)
    left_vis = sum(2 + len(t) for t, _ in left)
    right_vis = sum(len(t) + 2 for t, _ in right)
    middle = max(width - left_vis - right_vis, 1)

    counter = [0]
    chip = lambda t, o: _colorize(t, o or _TERMINAL_BAR_NOTIFICATIONS_COLOR, counter)
    out = []
    for text, override in left:              # [fill2 + Lchip] ...
        out.append(_bar_fill(2, counter))
        out.append(chip(text, override))
    out.append(_bar_fill(middle, counter))
    for text, override in right:             # ... [Rchip + fill2]
        out.append(chip(text, override))
        out.append(_bar_fill(2, counter))
    return "".join(out)


class ThinkingDisplay:
    """Animate streamed output without changing the completion being collected.

    Call update() once per nonempty text chunk and finish() when collection ends.
    Chunk counts preserve the existing display; they are not tokenizer counts.
    """

    def __init__(self, interactive=True):
        self.interactive = interactive
        if interactive:
            self.llama_frames = ["🦙      ", "  🦙    ", "    🦙  "]
            self.bubble_frames = ["·", "∘", "○", "◎", "◉", "◎", "○", "∘"]
            self.spinner_word = thinking_word(0)
            self.next_word_change = time.time() + random.uniform(5, 20)
            self.start_time = time.time()
            self.frame_idx = 0
            self.chunk_count = 0

    def update(self):
        if not self.interactive:
            return
        self.chunk_count += 1
        if self.chunk_count % 3:
            return
        frame = self.llama_frames[self.frame_idx % len(self.llama_frames)]
        elapsed = int(time.time() - self.start_time)
        bubble = self.bubble_frames[elapsed % len(self.bubble_frames)]
        sys.stdout.write(
            f"\r{frame}{bubble} {self.spinner_word}... "
            f"({elapsed}s, {self.chunk_count} tokens)   "
        )
        sys.stdout.flush()
        self.frame_idx += 1
        if time.time() >= self.next_word_change:
            self.spinner_word = thinking_word(elapsed)
            self.next_word_change = time.time() + random.uniform(5, 20)

    def finish(self):
        if self.interactive:
            sys.stdout.write("\r\033[K")


def show_splash(client, ctx_tokens):
    """Show the startup animation and estimated context usage in interactive mode."""
    num_ctx = _num_ctx(client)
    if num_ctx:
        ctx_display = f"{ctx_tokens}/{num_ctx} tokens (estimated)"
    else:
        ctx_display = f"{ctx_tokens} tokens (estimated)"
    # Splash screen — spitting llama animation. One static llama body; the
    # spit glob is animated on top of it (see SPIT_SEQUENCE below).
    LLAMA_FRAMES = [
        [
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣴⣫⡏⡆⠀",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡠⠊⠣⢉⠙⠤⡀",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢰⠁⠀⠀⠈⠀⠀⣺",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⠀⠀⠀⠁⢲⠉⠁",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⡆⠀⠀⠀⠈⡇⠀",
            "⠀⠀⠀⣠⠤⠤⠤⠄⠒⠒⠒⠒⠒⠦⠤⠤⠔⠒⠒⠇⠀⠀⠀⠀⢸⠀",
            "⢀⣠⠞⠀⢀⢀⠄⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡀⠀⠀⢸⠀",
            "⢲⡿⠀⠀⠀⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⢢⠀⡞⠀",
            "⠙⠒⣇⡄⢀⡇⠀⠀⠀⠀⠀⠈⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡹⠀⠀",
            "⠀⠀⠀⠉⠉⡷⡀⠀⠀⠀⠀⢠⠇⠀⠀⠀⠀⠀⠀⢀⠀⠀⡰⠃⠀⠀",
            "⠀⠀⠀⠀⠀⢸⠘⡄⠀⠀⢠⠿⢤⠀⠀⠀⠀⢀⡠⠃⣀⡴⠋⠀⠀⠀",
            "⠀⠀⠀⠀⠀⣎⡀⢹⠢⣀⡌⠀⠈⠙⠒⠲⠚⢹⠀⣠⠏⠀⠀⠀⠀⠀",
            "⠀⠀⠀⠀⠀⡇⠰⠏⠀⡘⠀⠀⠀⠀⠀⠀⠀⢸⢦⠃⠀⠀⠀⠀⠀⠀",
            "⠀⠀⠀⠀⠀⢱⠀⣧⠀⢇⠀⠀⠀⠀⠀⠀⠀⡜⠹⠀⠀⠀⠀⠀⠀⠀",
            "⠀⠀⠀⠀⠀⠈⢆⡹⣇⠘⡄⠀⠀⠀⠀⠀⢀⡇⡜⢦⠀⠀⠀⠀⠀⠀",
            "⠀⠀⠀⠀⠀⠀⠀⠙⠛⠲⢎⣢⠀⠀⠀⠀⠳⢎⣫⠁⠀⠀⠀⠀⠀⠀",
        ],
    ]
    # The static llama body; the spit glob is overlaid/animated on top of it.
    BASE_LLAMA = LLAMA_FRAMES[0]
    SPIT_ROW = 3  # line at the llama's mouth height where the glob launches

    # Each step: (text drawn to the right of SPIT_ROW, shake = leading-space
    # jitter applied to the whole llama). The glob swells ·→•→●→◉ as it flies,
    # trails behind itself, then freezes mid-air on the final frame (which stays
    # on screen, since the title prints below without erasing it).
    SPIT_SEQUENCE = [
        (" ·",            0),
        ("  ·",           0),
        ("   ·•",         0),
        ("    ·•",        0),
        ("     ·•●",      0),
        ("      ·•●",     0),
        ("       ·•◉",    0),
        ("        ·•◉",   0),
        ("         ·•◉",  0),
        ("          ·•◉", 0),  # spit frozen in mid-air — final frame stays on screen
    ]
    num_lines = len(BASE_LLAMA)
    for step, (spit, shake) in enumerate(SPIT_SEQUENCE):
        if step:
            sys.stdout.write(f"\033[{num_lines}A")  # rewind to redraw in place
        pad = " " * shake
        for i, line in enumerate(BASE_LLAMA):
            row = pad + line + (spit if i == SPIT_ROW else "")
            sys.stdout.write("\r" + row + "\033[K\n")  # \033[K wipes stale tail
        sys.stdout.flush()
        time.sleep(0.11)

    print(f"{BOLD}{CYAN}MatthewCode{RESET} {DIM}({client}){RESET}")
    print(f"{DIM}Type /help for commands | {ctx_display}{RESET}")
    print()
