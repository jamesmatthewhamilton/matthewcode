"""Describe available tools, approve requests, and execute ordinary Python functions.

The model produces a tool name and arguments; it does not execute code itself.
``TOOLS`` describes the callable interface sent to the model. ``TOOL_DISPATCH``
maps that interface to file/search functions here and shell execution in
``shell.py``. The completion pipeline checks permissions before dispatching and
adds each returned string to the conversation as a tool result.
"""

import difflib
import fnmatch
import json
import os
import re
import time

from src.config import CONFIG, get_prompt
from src.display import BOLD, DIM, GREEN, RED, RESET, YELLOW, _log_tool_call
from src.session_file import is_session_file_target, session_file_path
from src.shell import _as_bool, is_restricted_bash, needs_tty, tool_bash_run

def execute_tool_calls(calls, ctx, detector, *, interactive, assistant_content):
    """Append the assistant tool_calls message + paired tool results for `calls`
    (a list of (name, args_dict)). Returns True if the turn should stop (a tool was
    rejected). The single tool-execution path, shared by the fallback + native paths
    and both modes — keeps the strict-provider id pairing in exactly one place."""
    ctx.messages.append({
        "role": "assistant",
        "content": assistant_content,
        "tool_calls": [
            {"id": f"call_{i}", "type": "function",
             "function": {"name": name, "arguments": args}}
            for i, (name, args) in enumerate(calls)
        ],
    })
    session_path = session_file_path(ctx.session_name, must_exist=False)
    for i, (name, args) in enumerate(calls):
        call_id = f"call_{i}"
        _log_tool_call(name, args, interactive=interactive, verbose=ctx.args.verbose)
        writes_session_file = (name in ("file_write", "file_edit")
                               and is_session_file_target(session_path, args.get("path")))

        # Tool-safety confirmation is interactive-only — non-interactive (--prompt)
        # has no TTY to confirm at, so it auto-executes (caller opted in via --prompt).
        if interactive and not writes_session_file:
            protected = CONFIG.get("rules", {}).get("protected_paths", [])
            tool_path = args.get("path", "")
            is_safe = name in SAFE_TOOLS and not is_protected_path(tool_path, protected)
            restricted = is_restricted_bash(name, args)
            if restricted or (not is_safe and not ctx.args.yes):
                if not confirm_tool(name, args, restricted=restricted):
                    ctx.messages.append({"role": "tool", "tool_call_id": call_id,
                                         "content": get_prompt("pipeline_tool_rejected", "message")})
                    # answer the remaining declared call ids so the block stays paired
                    for j in range(i + 1, len(calls)):
                        ctx.messages.append({"role": "tool", "tool_call_id": f"call_{j}",
                                             "content": get_prompt("pipeline_tool_skipped", "message")})
                    return True

        if writes_session_file:
            result = get_prompt("pipeline_tool_errors", "session_file_write")
        elif name in TOOL_DISPATCH:
            t0 = time.time()
            result = TOOL_DISPATCH[name](args)
            if interactive:
                rc = len(result)
                print(f"{DIM}  → {rc} chars ({rc // 4} tokens) in {time.time() - t0:.1f}s{RESET}")
        else:
            result = get_prompt("pipeline_tool_errors", "unknown_tool", name=name)

        if detector.record(name, args, result):
            if interactive:
                print(f"{YELLOW}  ⚠ loop detected — nudging model{RESET}")
            result += get_prompt("pipeline_loop_detected", "message", name=name, count=detector.threshold)
            detector.reset()
        ctx.messages.append({"role": "tool", "tool_call_id": call_id, "content": result})

        if interactive and ctx.args.verbose:
            preview = result[:500] + ("..." if len(result) > 500 else "")
            print(f"{DIM}{preview}{RESET}")
    return False


MAX_FILE_READ = CONFIG.get("max_file_read", 50_000)


MAX_TOOL_OUTPUT = CONFIG.get("max_tool_output", 50_000)


MAX_SEARCH_RESULTS = CONFIG.get("max_search_results", 25)


TRIM_TRAILING_WHITESPACE = CONFIG.get("trim_trailing_whitespace", True)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "file_read",
            "description": "Read the contents of a file. Files over the size limit are refused; read those "
            "in line ranges with bash_run (sed -n START,ENDp) instead.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute or relative file path to read"}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_write",
            "description": "Create a new file or completely overwrite an existing file. "
            "Use file_edit instead for surgical changes to existing files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute or relative file path to write"},
                    "content": {"type": "string", "description": "The full content to write to the file"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_edit",
            "description": "Edit an existing file by replacing a specific text block with new text. "
            "The old_text must match exactly as it appears in the file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute or relative file path to edit"},
                    "old_text": {"type": "string", "description": "The exact text to find and replace"},
                    "new_text": {"type": "string", "description": "The replacement text"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash_run",
            "description": "Execute a shell command and return its output. By default stdin is "
            "closed, so commands needing input get EOF. Set tty=true to run inside a "
            "pseudo-terminal for commands that insist on a terminal (e.g. scripts wrapping "
            "`docker run -it`, `ssh -t`); in tty mode stdout and stderr are merged and no "
            "input is supplied, so a command that truly waits for a keypress times out. "
            "Every result ends with `[exit code: N]`; non-zero means the command failed. "
            "Long output is trimmed: a successful command shows only its tail, a failed one "
            "its head and tail; the full output is saved to a log file named in the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The shell command to execute"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 120)"},
                    "tty": {"type": "boolean", "description": "Run inside a pseudo-terminal (default false). "
                            "Use after a command fails with 'the input device is not a TTY' or similar, "
                            "re-sending the identical command string."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dir_list",
            "description": "List the contents of a directory. Shows files and subdirectories.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path to list (default: current directory)"}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_find",
            "description": "Recursively search for files matching a pattern (like 'main.cpp' or '*.py'). "
            "Use this to locate files in a project before reading or building them. Stops after "
            f"{MAX_SEARCH_RESULTS} matches, so give a specific path and pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Filename or glob pattern to search for"},
                    "path": {"type": "string", "description": "Directory to search in (default: current directory)"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_grep",
            "description": "Search for a text pattern inside files. Returns matching lines with file paths. "
            "Use this to find where functions, classes, or variables are defined. Stops after "
            f"{MAX_SEARCH_RESULTS} matches, so give a specific path, pattern, and file glob.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Text or regex pattern to search for"},
                    "path": {"type": "string", "description": "File or directory to search in (default: current directory)"},
                    "glob": {"type": "string", "description": "Only search files matching this glob (e.g. '*.cpp', '*.py')"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_build_env",
            "description": "Search a project for build environments: conda environment files, "
            "Dockerfiles, docker-compose, and CI/CD configs (GitLab, GitHub Actions, Jenkins, Travis, CircleCI).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Project root to search (default: current directory)"},
                },
                "required": [],
            },
        },
    },
]


SAFE_TOOLS = {"file_read", "dir_list", "file_find", "file_grep", "find_build_env"}


PRUNE_DIRS = ("node_modules", "__pycache__", ".git", "venv", "env")


def is_protected_path(path: str, protected: list) -> bool:
    """Check if a path matches any protected path pattern."""
    path = os.path.expanduser(path)
    for pattern in protected:
        pattern = os.path.expanduser(pattern)
        if fnmatch.fnmatch(path, pattern) or path.startswith(pattern.rstrip("*")):
            return True
    return False


def tool_file_read(path):
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        return get_prompt("pipeline_tool_errors", "file_not_found", path=path)
    try:
        with open(path, "r") as f:
            content = f.read()
        if len(content) > MAX_FILE_READ:
            return get_prompt("pipeline_tool_errors", "file_read_too_large",
                            path=path, len_content=len(content), max_limit=MAX_FILE_READ)
        return content
    except Exception as e:
        return get_prompt("pipeline_tool_errors", "file_read_error", error=e)


def _normalize_trailing_whitespace(text):
    """Editor-on-save normalization: strip trailing spaces/tabs from every
    line, drop trailing blank lines, and guarantee a single final newline.
    Empty content stays empty (don't create a lone-newline file). No-op when
    the trim_trailing_whitespace config flag is disabled."""
    if not TRIM_TRAILING_WHITESPACE:
        return text
    stripped = "\n".join(line.rstrip() for line in text.split("\n"))
    stripped = stripped.rstrip("\n")
    return stripped + "\n" if stripped else ""


def tool_file_write(path, content):
    path = os.path.expanduser(path)
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        content = _normalize_trailing_whitespace(content)
        with open(path, "w") as f:
            f.write(content)
        return get_prompt("pipeline_tool_success", "file_write", path=path, len_content=len(content))
    except Exception as e:
        return get_prompt("pipeline_tool_errors", "file_write_error", error=e)


def tool_file_edit(path, old_text, new_text):
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        return get_prompt("pipeline_tool_errors", "file_not_found", path=path)
    try:
        with open(path, "r") as f:
            content = f.read()
        if old_text in content:
            count = content.count(old_text)
            if count > 1:
                return get_prompt("pipeline_tool_errors", "file_edit_multiple_matches", count=count)
            new_content = content.replace(old_text, new_text, 1)
            new_content = _normalize_trailing_whitespace(new_content)
            with open(path, "w") as f:
                f.write(new_content)
            return get_prompt("pipeline_tool_success", "file_edit", path=path)
        lines = content.split("\n")
        old_lines = old_text.split("\n")
        matcher = difflib.SequenceMatcher(None, lines, old_lines)
        best = matcher.find_longest_match(0, len(lines), 0, len(old_lines))
        if best.size > 0 and best.size >= len(old_lines) * 0.6:
            return get_prompt("pipeline_tool_errors", "file_edit_fuzzy_match",
                            start_line=best.a + 1, end_line=best.a + best.size)
        return get_prompt("pipeline_tool_errors", "file_edit_not_found")
    except Exception as e:
        return get_prompt("pipeline_tool_errors", "file_edit_error", error=e)


def tool_dir_list(path):
    path = os.path.expanduser(path or ".")
    if not os.path.isdir(path):
        return get_prompt("pipeline_tool_errors", "directory_not_found", path=path)
    try:
        entries = sorted(os.listdir(path))
        result = []
        for entry in entries:
            full = os.path.join(path, entry)
            if os.path.isdir(full):
                result.append(f"  {entry}/")
            else:
                result.append(f"  {entry} ({os.path.getsize(full)} bytes)")
        return f"{path}/\n" + "\n".join(result) if result else f"{path}/ (empty)"
    except Exception as e:
        return f"Error listing directory: {e}"


def tool_file_find(pattern, path="."):
    path = os.path.expanduser(path or ".")
    if not os.path.isdir(path):
        return get_prompt("pipeline_tool_errors", "directory_not_found", path=path)
    matches = []
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in PRUNE_DIRS]
        for f in files:
            if fnmatch.fnmatch(f, pattern):
                matches.append(os.path.join(root, f))
                if len(matches) >= MAX_SEARCH_RESULTS:
                    return "\n".join(matches) + "\n" + get_prompt("pipeline_tool_errors", "search_truncated", max_results=MAX_SEARCH_RESULTS).rstrip("\n")
    return "\n".join(matches) if matches else get_prompt("pipeline_tool_success", "find_no_matches", pattern=pattern, path=path)


def tool_file_grep(pattern, path=".", file_glob=None):
    path = os.path.expanduser(path or ".")
    try:
        regex = re.compile(pattern)
    except re.error:
        regex = re.compile(re.escape(pattern))
    matches = []
    files_to_search = [path] if os.path.isfile(path) else []
    if not files_to_search:
        for root, dirs, files in os.walk(path):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in PRUNE_DIRS]
            for f in files:
                if file_glob and not fnmatch.fnmatch(f, file_glob):
                    continue
                files_to_search.append(os.path.join(root, f))
    for fpath in files_to_search[:200]:
        try:
            with open(fpath, "r", errors="ignore") as fh:
                for i, line in enumerate(fh, 1):
                    if regex.search(line):
                        matches.append(f"{fpath}:{i}: {line.rstrip()}")
                        if len(matches) >= MAX_SEARCH_RESULTS:
                            return "\n".join(matches) + "\n" + get_prompt("pipeline_tool_errors", "search_truncated", max_results=MAX_SEARCH_RESULTS).rstrip("\n")
        except (OSError, UnicodeDecodeError):
            continue
    return "\n".join(matches) if matches else get_prompt("pipeline_tool_success", "grep_no_matches", pattern=pattern, path=path)


def tool_find_build_env(path="."):
    """Find build environments: conda, Docker, build systems, CI/CD configs."""
    path = os.path.expanduser(path or ".")

    # Priority 1: Build environments (what you should use to build)
    env_patterns = [
        "environment.yml", "environment.yaml", "env.yml", "env.yaml",
        "conda*.yml", "conda*.yaml",
        "requirements.txt", "requirements*.txt", "pyproject.toml", "setup.py",
        "Dockerfile", "Dockerfile.*",
        "docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml",
    ]
    # Priority 2: Build systems
    build_patterns = [
        "CMakeLists.txt", "Makefile", "GNUmakefile", "makefile",
        "meson.build", "BUILD", "BUILD.bazel", "WORKSPACE",
    ]
    # Priority 3: CI/CD
    ci_patterns = [
        ".gitlab-ci.yml", "Jenkinsfile", ".travis.yml",
    ]

    envs = []
    builds_top = []   # depth 0-1
    builds_deep = 0   # count of depth 2+
    ci = []

    for root, dirs, files in os.walk(path):
        depth = root.replace(path, "").count(os.sep)
        if depth >= 3:
            dirs.clear()
            continue
        dirs[:] = [d for d in dirs if d not in PRUNE_DIRS]
        for f in files:
            fpath = os.path.join(root, f)
            for pattern in env_patterns:
                if fnmatch.fnmatch(f, pattern):
                    envs.append(fpath)
                    break
            else:
                for pattern in build_patterns:
                    if fnmatch.fnmatch(f, pattern):
                        if depth <= 1:
                            builds_top.append(fpath)
                        else:
                            builds_deep += 1
                        break
                else:
                    for pattern in ci_patterns:
                        if fnmatch.fnmatch(f, pattern):
                            ci.append(fpath)
                            break

    # Check .github/workflows and .circleci
    gh_dir = os.path.join(path, ".github", "workflows")
    if os.path.isdir(gh_dir):
        count = len([f for f in os.listdir(gh_dir) if f.endswith((".yml", ".yaml"))])
        if count:
            ci.append(f"{gh_dir}/ ({count} workflow files)")
    ci_file = os.path.join(path, ".circleci", "config.yml")
    if os.path.isfile(ci_file):
        ci.append(ci_file)

    # Check for conda references in top-level yml files (skip .github/)
    seen = set(envs)
    for f in os.listdir(path):
        if f.endswith((".yml", ".yaml")):
            fpath = os.path.join(path, f)
            if fpath not in seen:
                try:
                    with open(fpath, "r", errors="ignore") as fh:
                        if "conda" in fh.read(500).lower():
                            envs.append(fpath + " (conda reference)")
                except OSError:
                    pass

    # Format output by priority
    output = []
    if envs:
        output.append("Build environments:")
        output.extend(f"  {e}" for e in envs)
    if builds_top or builds_deep:
        output.append("Build systems:")
        output.extend(f"  {b}" for b in builds_top)
        if builds_deep:
            output.append(f"  ... and {builds_deep} more in subdirectories")
    if ci:
        output.append("CI/CD:")
        output.extend(f"  {c}" for c in ci)
    if not output:
        return f"No build environments found in {path}"
    # Add conda hint if any conda env files were found
    has_conda = any("environment" in e.lower() or "conda" in e.lower() for e in envs)
    if has_conda:
        output.append("")
        output.append("Hint: Use 'conda run -n envname <command>' to run commands in a conda env.")
    return "\n".join(output)


def _cap_tool_output(result):
    """Backstop cap applied to EVERY tool result before it reaches the model: an
    unbounded search (file_grep on a broad pattern, file_find in a huge tree) can
    return enough text to overflow the context and fail the turn. Truncate to
    MAX_TOOL_OUTPUT and append a hint to narrow the query. Tools with their own
    tighter limit (bash_run, file_read) truncate first and stay under this, so
    they keep their tool-specific message; this only catches the rest."""
    if not isinstance(result, str) or len(result) <= MAX_TOOL_OUTPUT:
        return result
    hint = get_prompt("pipeline_tool_errors", "output_truncated", max_limit=MAX_TOOL_OUTPUT)
    return result[:MAX_TOOL_OUTPUT] + "\n" + hint


def _safe(name, fn):
    def call(a):
        try:
            return _cap_tool_output(fn(a))
        except KeyError as e:
            return f"Error: Tool call {name} is missing required argument {e}. Retry with the argument included."
    return call


TOOL_DISPATCH = {
    "file_read": _safe("file_read", lambda a: tool_file_read(a["path"])),
    "file_write": _safe("file_write", lambda a: tool_file_write(a["path"], a["content"])),
    "file_edit": _safe("file_edit", lambda a: tool_file_edit(a["path"], a["old_text"], a["new_text"])),
    "bash_run": _safe("bash_run", lambda a: tool_bash_run(a["command"], a.get("timeout", 120),
                                                          _as_bool(a.get("tty", False)))),
    "dir_list": _safe("dir_list", lambda a: tool_dir_list(a.get("path", "."))),
    "file_find": _safe("file_find", lambda a: tool_file_find(a["pattern"], a.get("path", "."))),
    "file_grep": _safe("file_grep", lambda a: tool_file_grep(a["pattern"], a.get("path", "."), a.get("glob"))),
    "find_build_env": _safe("find_build_env", lambda a: tool_find_build_env(a.get("path", "."))),
}


def _ask_yes_no(prompt, default_yes=True):
    """y/N-style confirmation with the EOF/Ctrl-C-means-No guard. default_yes
    controls whether a bare Enter accepts ([Y/n]) or declines ([y/N])."""
    accepted = ("", "y", "yes") if default_yes else ("y", "yes")
    try:
        return input(f"{BOLD}{prompt}{RESET}").strip().lower() in accepted
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def confirm_tool(name, args, restricted=False):
    if name == "file_write":
        path = args.get("path", "?")
        prompt_text = get_prompt("pipeline_confirmations", "file_write_prompt",
                                path=path, len_content=len(args.get('content', '')))
        print(f"\n{YELLOW}{prompt_text}{RESET}")
        if os.path.isfile(os.path.expanduser(path)):
            warning_text = get_prompt("pipeline_confirmations", "file_exists_warning")
            print(f"{DIM}{warning_text}{RESET}")
    elif name == "file_edit":
        prompt_text = get_prompt("pipeline_confirmations", "file_edit_prompt", path=args.get('path', '?'))
        print(f"\n{YELLOW}{prompt_text}{RESET}")
        for line in difflib.unified_diff(
            args.get("old_text", "").splitlines(keepends=True),
            args.get("new_text", "").splitlines(keepends=True),
            fromfile="before", tofile="after",
        ):
            if line.startswith("+") and not line.startswith("+++"):
                print(f"  {GREEN}{line.rstrip()}{RESET}")
            elif line.startswith("-") and not line.startswith("---"):
                print(f"  {RED}{line.rstrip()}{RESET}")
            else:
                print(f"  {line.rstrip()}")
    elif name == "bash_run":
        cmd = args.get("command", "?")
        key = "bash_run_tty_prompt" if (_as_bool(args.get("tty")) or needs_tty(cmd)) else "bash_run_prompt"
        print(f"\n{YELLOW}{get_prompt('pipeline_confirmations', key, command=cmd).rstrip()}{RESET}")
    if restricted:
        print(f"{RED}Restricted command — approval required even with --yes.{RESET}")
        return _ask_yes_no("Run anyway? [y/N] ", default_yes=False)
    return _ask_yes_no("Allow? [Y/n] ")


def parse_tool_calls_from_text(text):
    calls = []
    clean = re.sub(r'```(?:json)?\s*', '', text)
    i = 0
    while i < len(clean):
        if clean[i] == '{' and '"name"' in clean[i:i+200]:
            depth = 0
            start = i
            for j in range(i, len(clean)):
                if clean[j] == '{':
                    depth += 1
                elif clean[j] == '}':
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(clean[start:j+1])
                            name = obj.get("name")
                            tc_args = obj.get("arguments") or obj.get("parameters") or {}
                            if name and name in TOOL_DISPATCH:
                                calls.append((name, tc_args))
                        except json.JSONDecodeError:
                            pass
                        i = j + 1
                        break
            else:
                i += 1
        else:
            i += 1
    return calls
