"""Exercise the completion pipeline with generated responses, never a live model."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from src import commands, config, history, pipeline, prompt, tools


class Response:
    def __init__(self, text="", calls=None, *, streamed=True):
        self.text = text
        self.tool_calls = calls or []
        self.prompt_tokens = 123
        self.streamed = streamed

    def __iter__(self):
        if self.streamed:
            yield SimpleNamespace(text=self.text, tool_calls=self.tool_calls)


class Client:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.inputs = []

    def chat(self, messages, *, tools, stream):
        assert stream is True
        self.inputs.append(deepcopy(messages))
        return next(self.responses)


@pytest.mark.parametrize("text_request", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
def test_prompt_tool_result_answer(tmp_path, monkeypatch, make_ctx, capsys,
                                  text_request, streamed):
    """Both provider request formats and stream styles follow the same round trip."""
    monkeypatch.setattr(history, "HISTORY_DIR", str(tmp_path))
    monkeypatch.setitem(config.CONFIG, "snippets", {"zz_subject": "the example"})
    source = tmp_path / "example.txt"
    source.write_text("contents from the requested file")
    args = {"path": str(source)}
    request = {"name": "file_read", "arguments": args}
    first = (Response(json.dumps(request), streamed=streamed) if text_request else
             Response(calls=[{**request, "arguments": json.dumps(args)}], streamed=streamed))
    client = Client(first, Response("The file contains the example.", streamed=streamed))
    ctx = make_ctx(client=client, args=SimpleNamespace(verbose=False, yes=True),
                   history_file=str(tmp_path / "session.json"))

    commands.handle_input("Read {{zz_subject}}", ctx, interactive=False)

    assert len(client.inputs) == 2
    assert "Read the example" in client.inputs[0][-1]["content"]
    assistant, result = client.inputs[1][-2:]
    assert assistant["tool_calls"][0]["function"]["arguments"] == args
    assert result["tool_call_id"] == assistant["tool_calls"][0]["id"]
    assert source.read_text() in result["content"]
    assert history.load_history(ctx.history_file) == ctx.messages
    assert ctx.ctx_tokens == 123
    assert ctx.exit_code == 0
    output = capsys.readouterr()
    assert output.out == "The file contains the example.\n"
    assert "file_read" in output.err


def test_rejection_answers_every_declared_call(tmp_path, monkeypatch, make_ctx):
    monkeypatch.setattr(pipeline, "QUOTES", [])
    monkeypatch.setattr(tools, "confirm_tool", lambda *args, **kwargs: False)
    calls = [{"name": "file_write", "arguments": {"path": str(tmp_path / str(i)),
                                                   "content": "must not be written"}}
             for i in range(2)]
    client = Client(Response(calls=calls))
    ctx = make_ctx(client=client, args=SimpleNamespace(verbose=False, yes=False),
                   messages=[{"role": "user", "content": "example request"}])

    pipeline.run_pipeline(ctx, interactive=True)

    assert len(client.inputs) == 1
    assert ctx.exit_code == 1
    assistant, rejected, skipped = ctx.messages[-3:]
    assert [rejected["tool_call_id"], skipped["tool_call_id"]] == [
        call["id"] for call in assistant["tool_calls"]]
    assert rejected["content"] == prompt.get_prompt("pipeline_tool_rejected", "message")
    assert skipped["content"] == prompt.get_prompt("pipeline_tool_skipped", "message")
    assert list(tmp_path.iterdir()) == []


def test_repeated_tools_receive_nudge_and_stop_at_limit(monkeypatch, make_ctx, capsys):
    monkeypatch.setitem(config.CONFIG, "max_iterations", 2)
    monkeypatch.setitem(config.CONFIG, "loop_detection", {"consecutive_threshold": 2})
    monkeypatch.setitem(tools.TOOL_DISPATCH, "zz_tool", lambda args: "same result")
    request = Response(calls=[{"name": "zz_tool", "arguments": {}}])
    client = Client(request, request)
    ctx = make_ctx(client=client, args=SimpleNamespace(verbose=False, yes=True))

    pipeline.run_pipeline(ctx, interactive=False)

    assert len(client.inputs) == 2
    assert ctx.exit_code == 1
    assert prompt.get_prompt("pipeline_loop_detected", "message", name="zz_tool", count=2) in ctx.messages[-1]["content"]
    output = capsys.readouterr()
    assert output.out == ""
    assert "stopped after 2 iterations" in output.err


@pytest.mark.parametrize("text", ["", " \n\t"])
def test_empty_completion_is_a_failed_turn(text, make_ctx, capsys):
    messages = [{"role": "user", "content": "example request"}]
    ctx = make_ctx(client=Client(Response(text)), messages=messages.copy())

    pipeline.run_pipeline(ctx, interactive=False)

    assert ctx.exit_code == 1
    assert ctx.messages == messages
    output = capsys.readouterr()
    assert output.out == ""
    assert "Model returned no text or tool calls" in output.err


def test_provider_error_then_success_clears_status(tmp_path, monkeypatch, make_ctx, capsys):
    monkeypatch.setattr(history, "HISTORY_DIR", str(tmp_path))

    def fail(*args, **kwargs):
        raise ConnectionError("provider unavailable")

    ctx = make_ctx(client=SimpleNamespace(chat=fail),
                   messages=[{"role": "user", "content": "example request"}],
                   history_file=str(tmp_path / "session.json"))
    pipeline.run_pipeline(ctx, interactive=False)
    assert ctx.exit_code == 1
    assert "provider unavailable" in capsys.readouterr().err

    ctx.client = Client(Response("Recovered."))
    pipeline.run_pipeline(ctx, interactive=False)
    assert ctx.exit_code == 0
    assert ctx.messages[-1] == {"role": "assistant", "content": "Recovered."}
    assert history.load_history(ctx.history_file) == ctx.messages


def test_interrupted_completion_sets_interrupt_status(make_ctx):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    ctx = make_ctx(client=SimpleNamespace(chat=interrupt))
    pipeline.run_pipeline(ctx, interactive=False)
    assert ctx.exit_code == 130
