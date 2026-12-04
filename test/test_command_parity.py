"""Flags and slash commands use the same handlers, effects, and failure status."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import matthewcode
from src import commands, config, connections, history, pipeline


class Response:
    def __init__(self, text="", calls=None):
        self.text = text
        self.tool_calls = calls or []
        self.prompt_tokens = 10

    def __iter__(self):
        return iter([])


@pytest.fixture
def invoke(monkeypatch, tmp_path):
    """Run the real CLI with isolated history and a caller-supplied fake client."""
    monkeypatch.chdir(tmp_path)
    storage = str(tmp_path / "history")
    monkeypatch.setattr(history, "HISTORY_DIR", storage)
    monkeypatch.setattr(history, "SESSION_DIR_KEY", str(tmp_path))
    monkeypatch.setattr(matthewcode, "HISTORY_DIR", storage)
    monkeypatch.setattr(connections, "load_providers", lambda name: None)
    monkeypatch.setattr(connections, "_providers_help_text", lambda: "")

    def run(command, mode, client):
        monkeypatch.setattr(connections.LLMConnection, "get", lambda name: client)
        token = command.flag_command[0]
        if mode == "flag":
            return matthewcode.main([f"--{token}"])
        prompt_command = next(c for c in commands.COMMANDS if not c.is_command)
        return matthewcode.main([f"--{prompt_command.flag_command[0]}", f"/{token}"])

    return run


@pytest.mark.parametrize("mode", ["flag", "slash"])
@pytest.mark.parametrize("updates_plan", [False, True])
def test_next_checks_the_plan_on_disk(mode, updates_plan, invoke, make_ctx,
                                     monkeypatch):
    command = next(c for c in commands.COMMANDS if c.run is commands.cmd_next)
    plan = Path(history.plan_file(make_ctx()))
    original = "- [ ] first step\n- [ ] second step\n"
    plan.write_text(original)
    # Keep this integration test independent of shell substitutions in real prompts.
    monkeypatch.setitem(config.CONFIG, commands.PIPELINE_NEXT,
                        {"user_prompt": "Complete the first unchecked step in {plan_file}."})
    responses = []
    if updates_plan:
        responses.append(Response(calls=[{
            "name": "file_edit",
            "arguments": {"path": str(plan), "old_text": "- [ ] first step",
                          "new_text": "- [x] first step"},
        }]))
    responses.append(Response("The first step is complete."))
    chat = Mock(side_effect=responses)

    code = invoke(command, mode, SimpleNamespace(chat=chat))

    assert code == (0 if updates_plan else 1)
    assert plan.read_text() == (original.replace("[ ]", "[x]", 1)
                                if updates_plan else original)
    assert chat.call_count == (2 if updates_plan else 1)


@pytest.mark.parametrize("mode", ["flag", "slash"])
@pytest.mark.parametrize("duplicate", ["existing", "appended", "later"])
def test_next_rejects_checked_duplicates(mode, duplicate, invoke, make_ctx, monkeypatch):
    command = next(c for c in commands.COMMANDS if c.run is commands.cmd_next)
    plan = Path(history.plan_file(make_ctx()))
    unchecked, checked = "- [ ] first step\n", "- [x] first step\n"
    original = {"existing": checked + unchecked, "appended": unchecked,
                "later": unchecked * 2}[duplicate]
    plan.write_text(original)
    monkeypatch.setitem(config.CONFIG, commands.PIPELINE_NEXT,
                        {"user_prompt": "Complete the first unchecked step in {plan_file}."})
    responses = []
    if duplicate in ("appended", "later"):
        responses.append(Response(calls=[{
            "name": "file_edit",
            "arguments": {"path": str(plan), "old_text": original,
                          "new_text": original + checked if duplicate == "appended"
                          else unchecked + checked},
        }]))
    responses.append(Response("The first step is complete."))

    assert invoke(command, mode, SimpleNamespace(chat=Mock(side_effect=responses))) == 1
    assert unchecked in plan.read_text()
    assert checked in plan.read_text()


@pytest.mark.parametrize("mode", ["flag", "slash"])
def test_alias_empty_completion_fails_on_both_surfaces(mode, invoke, monkeypatch):
    token = "zz-parity-alias"
    monkeypatch.setitem(config.CONFIG, "aliases", {token: "Perform a synthetic task."})
    command = commands.Command(flag_command=(token,), help="Synthetic alias",
                               run=commands._prompt_command(token), one_shot=True,
                               needs_client=True)
    monkeypatch.setattr(commands, "COMMANDS", [*commands.COMMANDS, command])
    monkeypatch.setitem(commands.COMMAND_BY_TOKEN, token, command)
    chat = Mock(return_value=Response())

    assert invoke(command, mode, SimpleNamespace(chat=chat)) == 1
    assert chat.call_count == 1
    messages = history.load_history(history.history_path())
    assert messages[-1]["role"] == "user"
    assert all(message["role"] != "assistant" for message in messages)


@pytest.mark.parametrize("mode", ["flag", "slash"])
def test_kill_uses_the_same_termination_handler(mode, invoke, monkeypatch):
    command = next(c for c in commands.COMMANDS if c.run is commands.cmd_kill_model)
    terminate = Mock(return_value=(True, "synthetic local server"))
    monkeypatch.setattr(connections, "terminate_provider", terminate)
    chat = Mock(side_effect=AssertionError("Termination must not request a completion"))

    assert invoke(command, mode, SimpleNamespace(chat=chat)) == 0
    provider_command = next(c for c in commands.COMMANDS if c.run is commands.cmd_provider
                            and "default" in c.flag_kwargs)
    terminate.assert_called_once_with(provider_command.flag_kwargs["default"])
    chat.assert_not_called()


def test_interactive_command_clears_previous_failure(make_ctx, monkeypatch, tmp_path):
    monkeypatch.setattr(history, "HISTORY_DIR", str(tmp_path))
    monkeypatch.setattr(pipeline, "QUOTES", [])
    ctx = make_ctx(args=SimpleNamespace(verbose=False, yes=False),
                   client=SimpleNamespace(chat=Mock(return_value=Response())),
                   history_file=str(tmp_path / "session.json"))
    commands.handle_input("A synthetic request", ctx, interactive=True)
    assert ctx.exit_code == 1

    command = next(c for c in commands.COMMANDS if c.run is commands.cmd_help)
    commands.handle_input(f"/{command.flag_command[0]}", ctx, interactive=True)

    assert ctx.exit_code == 0
    assert ctx.should_exit is False
