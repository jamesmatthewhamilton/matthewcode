"""Protect the launcher and the boundary between offline CLI work and providers."""

import io
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

import matthewcode
from src import commands, config, connections, history


def forbid_connection(*args, **kwargs):
    pytest.fail("Offline startup attempted to initialize a model provider")


def test_help_never_connects(monkeypatch, capsys):
    monkeypatch.setattr(connections, "load_providers", forbid_connection)
    with pytest.raises(SystemExit) as exit:
        matthewcode.main(["--help"])
    assert exit.value.code == 0
    assert "usage:" in capsys.readouterr().out


@pytest.mark.parametrize("handler", [commands.cmd_clear, commands.cmd_history,
                                      commands.cmd_session, commands.cmd_provider])
def test_offline_commands_never_connect(handler, tmp_path, monkeypatch):
    monkeypatch.setattr(connections, "load_providers", forbid_connection)
    monkeypatch.setattr(history, "HISTORY_DIR", str(tmp_path))
    monkeypatch.setattr(matthewcode, "HISTORY_DIR", str(tmp_path))
    command = next(c for c in commands.COMMANDS if c.one_shot and c.run is handler)
    assert matthewcode.main([f"--{command.flag_command[0]}"]) == 0
    assert Path(history.history_path()).is_file()


def test_help_from_another_directory(tmp_path):
    launcher = os.path.join(config.SCRIPT_DIR, "matthewcode.py")
    result = subprocess.run([sys.executable, launcher, "--help"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    assert list(tmp_path.iterdir()) == []


def test_piped_prompt_uses_completion_and_saves_session(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(history, "HISTORY_DIR", str(tmp_path))
    monkeypatch.setattr(matthewcode, "HISTORY_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "stdin", io.StringIO("a piped request"))
    connected = []
    monkeypatch.setattr(connections, "load_providers", connected.append)

    class Response:
        text = "a generated answer"
        tool_calls = []
        prompt_tokens = 25

        def __iter__(self):
            return iter([])

    def chat(messages, *, tools, stream):
        assert "a piped request" in messages[-1]["content"]
        assert tools and stream
        return Response()

    client = SimpleNamespace(chat=chat)
    monkeypatch.setattr(connections.LLMConnection, "get", lambda name: client)
    command = next(c for c in commands.COMMANDS if not c.is_command)
    assert matthewcode.main([f"--{command.flag_command[0]}"]) == 0
    assert len(connected) == 1
    assert history.load_history(history.history_path())[-1]["content"] == Response.text
    assert capsys.readouterr().out == Response.text + "\n"


@pytest.mark.parametrize("input_tty,output_tty", [(True, True), (True, False), (False, True)])
def test_bell_when_ready_for_next_input(input_tty, output_tty, tmp_path, monkeypatch,
                                        make_ctx, make_command, capsys):
    monkeypatch.setattr(matthewcode, "HISTORY_DIR", str(tmp_path))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: input_tty)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: output_tty)
    monkeypatch.setenv("TERM", "xterm-256color")
    command, calls = make_command()
    quit_command = next(c for c in commands.COMMANDS if c.run is commands.cmd_exit)
    inputs = iter(["", f"/{command.flag_command[0]}", f"/{quit_command.flag_command[0]}"])
    bells_before_prompt = []

    def read_input(*args, **kwargs):
        bells_before_prompt.append(capsys.readouterr().out.count("\a"))
        return next(inputs)

    monkeypatch.setattr(matthewcode, "pt_prompt", read_input)
    ctx = make_ctx(console=matthewcode.console)
    matthewcode.run_interactive(ctx)

    assert calls == [(ctx, "")]
    assert bells_before_prompt == [0, 0, int(input_tty and output_tty)]
    assert "\a" not in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["startup", "interactive"])
@pytest.mark.parametrize("saved", [[], [{"content": "missing role"}]])
def test_history_repair_restores_system_prompt(mode, saved, tmp_path, monkeypatch, make_ctx):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(history, "HISTORY_DIR", str(tmp_path))
    monkeypatch.setattr(matthewcode, "HISTORY_DIR", str(tmp_path))
    name = "zz-restored-session"
    history.save_history(saved, history.history_path(name))
    if mode == "startup":
        ctx = matthewcode.create_context(SimpleNamespace(resume_name=name))
    else:
        ctx = make_ctx(history_file=str(tmp_path / "previous.json"))
        command = next(c for c in commands.COMMANDS if c.run is commands.cmd_session
                       and not c.one_shot)
        commands.handle_input(f"/{command.flag_command[0]} {name}", ctx, interactive=True)
    assert ctx.messages == [{"role": "system", "content": matthewcode.SYSTEM_PROMPT}]
