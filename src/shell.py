"""Execute shell commands and turn process output into bounded model input.

``tool_bash_run`` chooses pipes or a pseudo-terminal, enforces a timeout, and
returns text containing the exit status. Full output stays in a log; only the
useful portion is returned to the completion pipeline. This module launches
processes and writes logs, so callers must apply their approval policy first.
"""

import errno
import fcntl
import os
import re
import select
import signal
import struct
import subprocess
import termios
import time

from src.config import CONFIG, HISTORY_DIR
from src.prompt import get_prompt

MAX_BASH_OUTPUT = CONFIG.get("max_bash_output", 30_000)

BASH_SUCCESS_TAIL = CONFIG.get("bash_success_tail", 2_000)

BASH_FAILURE_HEAD = CONFIG.get("bash_failure_head", 5_000)

BASH_LOG_FILE = os.path.join(HISTORY_DIR, "logs", "last_bash.log")

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")


def tool_bash_run(command, timeout=120, tty=False):
    """Run a shell command. `tty` (or a tty_commands match) swaps the piped
    executor for a pseudo-terminal one. A non-tty failure that looks like a
    TTY complaint gets the tty_required hint appended — or, with
    tty_auto_retry on, is re-run under a pty straight away."""
    use_tty = tty or needs_tty(command)
    try:
        try:
            output, rc = (_run_in_pty if use_tty else _run_piped)(command, timeout)
        except subprocess.TimeoutExpired:
            return get_prompt("pipeline_tool_errors", "bash_timeout")
        result = _format_bash_result(output, rc, command)
        if rc != 0 and not use_tty and _looks_like_tty_error(output):
            # Auto-retry must not silently re-run a restricted command under a
            # pty — that would sidestep the approval gate the caller applied.
            # Those fall through to the hint, so the model re-issues with
            # tty=true and passes through confirmation normally.
            if CONFIG.get("tty_auto_retry", False) and not is_restricted_bash(
                    "bash_run", {"command": command}):
                return tool_bash_run(command, timeout, tty=True)  # bounded: use_tty next pass
            result += "\n" + get_prompt("pipeline_tool_errors", "tty_required", command=command).rstrip("\n")
        return result
    except Exception as e:
        return get_prompt("pipeline_tool_errors", "bash_error", error=e)


def is_restricted_bash(name: str, args: dict) -> bool:
    """True if a bash_run command contains a restricted word. These force a
    y/N prompt even when --yes / auto_approve is set."""
    if name != "bash_run":
        return False
    cmd = args.get("command", "")
    for word in CONFIG.get("restricted_bash_commands", []):
        if re.search(rf"\b{re.escape(word)}\b", cmd):
            return True
    return False


def needs_tty(command: str) -> bool:
    """True if a bash_run command matches a tty_commands regex (config), so it
    runs inside a pseudo-terminal without the model asking for one."""
    return any(re.search(p, command) for p in CONFIG.get("tty_commands", []))


def _looks_like_tty_error(output: str) -> bool:
    """True if a failed command's output matches a tty_error_patterns regex."""
    return any(re.search(p, output, re.I) for p in CONFIG.get("tty_error_patterns", []))


def _as_bool(value) -> bool:
    """Coerce a model-supplied boolean: dispatch has no type layer, so a model
    that emits the string "true" must still count as true."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def _kill_group(proc):
    """Kill everything a shell=True command spawned: with start_new_session the
    child leads its own session, so killpg reaches its descendants too. Fully
    best-effort — this is cleanup before a TimeoutExpired is raised, and closing
    the pty master just before this can already be tearing the child down (a
    race that surfaces as EPERM/ESRCH), so no kill error may escape. Always reap."""
    for kill in (lambda: os.killpg(os.getpgid(proc.pid), signal.SIGKILL), proc.kill):
        try:
            kill()
            break
        except OSError:
            continue
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def _run_piped(command, timeout):
    """Default executor: stdin closed, stdout/stderr captured through pipes and
    concatenated (stdout first). Kills the child and re-raises on timeout."""
    proc = subprocess.Popen(
        command, shell=True,
        stdin=subprocess.DEVNULL,  # no interactive input — EOF immediately
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,    # own process group, so a timeout reaps children too
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(proc)          # not just the shell — its backgrounded children as well
        raise
    output = ""
    if stdout:
        output += stdout
    if stderr:
        output += ("\n" if output else "") + stderr
    return output, proc.returncode


def _run_in_pty(command, timeout):
    """Executor for commands that insist on a terminal (docker run -it, ssh -t):
    the child gets a pseudo-terminal on all three fds so isatty() is true and
    we read the master side. stdout/stderr arrive merged and interleaved. No
    input is ever written, so a command that truly waits for a key runs until
    the deadline and is then killed."""
    master, slave = os.openpty()
    try:
        # a 0x0 window breaks programs that measure columns (docker forwards it)
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 200, 0, 0))
        proc = subprocess.Popen(
            command, shell=True,
            stdin=slave, stdout=slave, stderr=slave,
            close_fds=True, start_new_session=True,
            env={**os.environ, "TERM": "dumb"},  # curbs terminfo-driven decoration
        )
    except BaseException:  # a failed spawn must not leak the pty fd pair
        os.close(master)
        os.close(slave)
        raise
    os.close(slave)  # parent must drop the slave or EOF never arrives
    chunks = []
    deadline = time.monotonic() + timeout
    timed_out = False
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([master], [], [], remaining)[0]:
                timed_out = True
                break
            try:
                data = os.read(master, 65536)
            except OSError as e:
                if e.errno == errno.EIO:  # linux signals child exit this way
                    break
                raise
            if not data:  # macOS signals it with plain EOF
                break
            chunks.append(data)
    finally:
        os.close(master)
    if timed_out:
        _kill_group(proc)
        raise subprocess.TimeoutExpired(command, timeout)
    try:
        proc.wait(timeout=max(deadline - time.monotonic(), 1))
    except subprocess.TimeoutExpired:  # closed the pty but kept running
        _kill_group(proc)
        raise
    # decode once so a multibyte char split across reads survives
    output = b"".join(chunks).decode("utf-8", errors="replace")
    output = ANSI_RE.sub("", output)
    output = re.sub(r"\r+\n", "\n", output)  # pty ONLCR: \n -> \r\n, \r\n -> \r\r\n
    output = output.replace("\r", "\n")      # lone CR (progress bars) -> line break
    return output, proc.returncode


def _save_bash_log(command, output, rc):
    """Write the full, untrimmed output of the last bash_run to BASH_LOG_FILE so
    whatever _trim_bash_output drops from the model's view stays on disk."""
    try:
        os.makedirs(os.path.dirname(BASH_LOG_FILE), exist_ok=True)
        with open(BASH_LOG_FILE, "w") as f:
            f.write(f"$ {command}\n{output.rstrip(chr(10))}\n[exit code: {rc}]\n")
    except OSError:
        pass  # logging is best-effort; never fail the tool call over it


def _scan_omitted(region, first_log_line):
    """Pull error/warning-looking lines out of the omitted middle of a failed
    command's output (see bash_omitted_scan in config). Each line is tagged
    with its line number in BASH_LOG_FILE so the model can read around it."""
    cfg = CONFIG.get("bash_omitted_scan") or {}
    patterns = [re.compile(p, re.I) for p in cfg.get("patterns", [])]
    if not patterns:
        return ""
    hits = [(first_log_line + i, line) for i, line in enumerate(region.splitlines())
            if any(p.search(line) for p in patterns)]
    if not hits:
        return ""
    shown = hits[:cfg.get("max_lines", 40)]
    begin = get_prompt("pipeline_tool_errors", "bash_omitted_matches_begin",
                       shown=len(shown), total=len(hits), log_path=BASH_LOG_FILE).rstrip("\n")
    end = get_prompt("pipeline_tool_errors", "bash_omitted_matches_end").rstrip("\n")
    return "\n".join([begin] + [f"  L{n}: {line}" for n, line in shown] + [end]) + "\n"


def _trim_bash_output(output, rc):
    """Cut long output by exit status. A successful command keeps only its tail
    (a passing build's log is noise); a failed one keeps a head slice plus the
    tail, because compilers and test runners put the reason at the end. Cuts
    snap to line boundaries so the model never sees a torn line."""
    head, limit = (0, BASH_SUCCESS_TAIL) if rc == 0 else (BASH_FAILURE_HEAD, MAX_BASH_OUTPUT)
    if len(output) <= limit:
        return output
    tail = limit - head
    head_part = output[:head]
    head_part = head_part[:head_part.rfind("\n") + 1] if head_part else ""
    tail_part = output[-tail:]
    tail_part = tail_part[tail_part.find("\n") + 1:]
    omitted = len(output) - len(head_part) - len(tail_part)
    marker = get_prompt("pipeline_tool_errors", "bash_output_omitted",
                        omitted=omitted, log_path=BASH_LOG_FILE).rstrip("\n")
    scan = ""
    if rc != 0:
        # log line 1 is the "$ command" header, so output line k is log line k+1
        region = output[len(head_part):len(output) - len(tail_part)]
        scan = _scan_omitted(region, first_log_line=head_part.count("\n") + 2)
    return head_part + marker + "\n" + scan + tail_part


def _format_bash_result(output, rc, command=""):
    _save_bash_log(command, output, rc)
    # Trim the command's own output first so the exit-code marker below is
    # never cut off.
    output = _trim_bash_output(output, rc)
    if not output:
        # Give silent success an explicit signal so the model doesn't
        # misread it as failure and re-probe in a loop.
        return ("(no output, exit 0 — command succeeded)" if rc == 0
                else f"(no output)\n[exit code: {rc}] COMMAND FAILED")
    marker = f"[exit code: {rc}]" + ("" if rc == 0 else " COMMAND FAILED")
    return output.rstrip("\n") + "\n" + marker
