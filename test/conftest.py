"""Shared pytest fixtures for the matthewcode test suite.

Tests import the module that owns each function and patch dependencies where
that module looks them up. Handlers use a hand-built ReplContext — no REPL,
no provider, no network.

Ground rule for this suite: tests may reference functions (cmd_clear,
expand_snippets — renaming a function is a code change that should touch
tests), but must NOT hardcode command tokens, alias names, snippet names, or
prompt text as string literals. Those live in the registry/config: iterate
them, or inject synthetic entries with monkeypatch.
"""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from src import commands as m
from src import history, session_file


@pytest.fixture
def rebirth_timestamp(monkeypatch):
    def now(tz):
        assert tz is UTC
        return datetime(2026, 1, 2, 3, 4, 5, tzinfo=tz)

    monkeypatch.setattr(session_file, "datetime", SimpleNamespace(now=now))
    return "2026-01-02T03:04:05Z"


@pytest.fixture
def make_ctx():
    """Factory for a minimal ReplContext."""
    def _make(**kw):
        defaults = dict(args=None, console=None, client=None, messages=[],
                        session_name=None, history_file="x.json", ctx_tokens=0)
        defaults.update(kw)
        return history.ReplContext(**defaults)
    return _make


@pytest.fixture
def make_command(monkeypatch):
    """Factory for a synthetic Command registered under a token no real command
    uses, so dispatch tests exercise the machinery without naming any real
    command. Returns (command, calls) — calls records each (ctx, arg) run."""
    def _make(token="zz-test-cmd"):
        assert token not in m.COMMAND_BY_TOKEN     # never shadow a real command
        calls = []
        cmd = m.Command(flag_command=(token,), help="synthetic test command",
                        run=lambda ctx, arg: calls.append((ctx, arg)))
        monkeypatch.setitem(m.COMMAND_BY_TOKEN, token, cmd)
        return cmd, calls
    return _make
