"""Application connection setup preserves selection without real providers."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from src import connections


def write_config(tmp_path, providers, filename="providers.yaml"):
    path = tmp_path / filename
    path.write_text(yaml.safe_dump({"llm-providers": providers}))
    return path


@pytest.fixture
def slurm(monkeypatch):
    handle = SimpleNamespace(local_url="http://localhost:54321", job_id="42", gpu_info="gpu")
    session = SimpleNamespace(start=Mock(return_value=handle))
    registry = SimpleNamespace(load=Mock(), get=Mock(return_value=session))
    monkeypatch.setitem(sys.modules, "llm_connections.slurm_session",
                        SimpleNamespace(SlurmSession=registry))
    return registry, session


def test_local_selection_does_not_start_slurm(tmp_path, monkeypatch, slurm):
    path = write_config(tmp_path, {
        "local": {"provider": "ollama", "model": "m"},
        "cluster": {"provider": "ollama", "slurm_session": "remote"},
    })
    load = Mock()
    monkeypatch.setattr(connections.LLMConnection, "load", load)
    connections.load_connections([path], provider_name="local")
    load.assert_called_once_with(str(path))
    slurm[0].load.assert_not_called()


def test_selected_slurm_provider_is_resolved_and_temporary_file_removed(tmp_path, monkeypatch, slurm):
    original = {
        "first": {"provider": "ollama", "slurm_session": "one", "ssh_tunnel": {}},
        "second": {"provider": "ollama", "slurm_session": "two"},
    }
    path = write_config(tmp_path, original)
    loaded_paths = []

    def load(resolved):
        loaded_paths.append(resolved)
        with open(resolved) as stream:
            providers = yaml.safe_load(stream)["llm-providers"]
        assert providers["first"]["base_url"] == "http://localhost:54321"
        assert "slurm_session" not in providers["first"]
        assert "ssh_tunnel" not in providers["first"]
        assert providers["second"] == original["second"]

    monkeypatch.setattr(connections.LLMConnection, "load", load)
    events = []
    connections.load_connections([path], "first", status=lambda key, **fields: events.append(key))
    slurm[0].get.assert_called_once_with("one")
    assert events == ["starting_slurm", "provider_ready"]
    assert loaded_paths and all(not os.path.exists(p) for p in loaded_paths)
    assert yaml.safe_load(path.read_text())["llm-providers"] == original


@pytest.mark.parametrize("model", ["expanded-model", "${MATTHEWCODE_TEST_NESTED}"])
def test_library_expansion_and_client_loading_preserve_provider_options(tmp_path, monkeypatch, slurm,
                                                                      model):
    from llm_connections import ssh

    monkeypatch.setenv("MATTHEWCODE_TEST_SESSION", "expanded-session")
    monkeypatch.setenv("MATTHEWCODE_TEST_MODEL", model)
    monkeypatch.setenv("MATTHEWCODE_TEST_NESTED", "must-not-expand-twice")
    original = {
        "cluster": {
            "provider": "ollama", "model": "${MATTHEWCODE_TEST_MODEL}",
            "slurm_session": "${MATTHEWCODE_TEST_SESSION}",
            "ssh_tunnel": {"host": "unused.example"},
            "temperature": 0.25, "custom_option": {"values": ["keep", 7]},
        },
    }
    path = write_config(tmp_path, original)
    monkeypatch.setattr(connections.LLMConnection, "_registry", {})
    forbidden = Mock(side_effect=AssertionError("Loading configuration must not connect"))
    monkeypatch.setattr(ssh, "open_tunnel", forbidden)
    monkeypatch.setattr(connections.urllib.request, "urlopen", forbidden)

    connections.load_connections([path], provider_name="cluster")

    slurm[0].get.assert_called_once_with("expanded-session")
    client = connections.LLMConnection.get("cluster")
    assert client.model == model
    assert client._provider.config == {
        "provider": "ollama", "model": model,
        "base_url": "http://localhost:54321", "temperature": 0.25,
        "custom_option": {"values": ["keep", 7]},
    }
    assert yaml.safe_load(path.read_text())["llm-providers"] == original
    forbidden.assert_not_called()


def test_shared_slurm_session_starts_once(tmp_path, monkeypatch, slurm):
    shared = write_config(tmp_path, {
        name: {"provider": "ollama", "slurm_session": "shared"}
        for name in ("first", "second")
    })
    project = write_config(tmp_path, {
        "third": {"provider": "ollama", "slurm_session": "shared"},
    }, "project.yaml")
    monkeypatch.setattr(connections.LLMConnection, "load", Mock())
    connections.load_connections([shared, project])
    slurm[0].load.assert_called_once_with(str(shared))
    slurm[1].start.assert_called_once_with()


def test_temporary_file_removed_when_provider_load_fails(tmp_path, monkeypatch, slurm):
    path = write_config(tmp_path, {"cluster": {"provider": "ollama", "slurm_session": "one"}})
    loaded_paths = []

    def load(resolved):
        loaded_paths.append(resolved)
        raise ValueError("invalid provider")

    monkeypatch.setattr(connections.LLMConnection, "load", load)
    with pytest.raises(ValueError, match="invalid provider"):
        connections.load_connections([path])
    assert loaded_paths and all(not os.path.exists(p) for p in loaded_paths)


def test_session_start_failure_propagates_without_loading_client(tmp_path, monkeypatch, slurm):
    path = write_config(tmp_path, {"cluster": {"provider": "ollama", "slurm_session": "one"}})
    slurm[1].start.side_effect = ConnectionError("session failed to start")
    load = Mock()
    monkeypatch.setattr(connections.LLMConnection, "load", load)
    with pytest.raises(ConnectionError, match="session failed to start"):
        connections.load_connections([path])
    load.assert_not_called()


def test_probe_without_endpoint_does_not_request_http(monkeypatch):
    monkeypatch.setattr(connections.LLMConnection, "_registry", {})
    urlopen = Mock(side_effect=AssertionError("must not connect"))
    monkeypatch.setattr(connections.urllib.request, "urlopen", urlopen)
    assert connections.probe_provider("missing") == [
        ("/api/tags", "?", 0.0, "no base_url"),
        ("/api/ps", "?", 0.0, "no base_url"),
    ]
    urlopen.assert_not_called()


def test_terminate_owned_slurm_runtime(monkeypatch):
    handle = SimpleNamespace(kill=Mock(), job_id="42", cluster="cluster")
    monkeypatch.setattr(connections, "active_session", lambda name: handle)
    assert connections.terminate_provider("remote") == (True, "Slurm job 42 on cluster cluster")
    handle.kill.assert_called_once_with()


def test_terminate_unmanaged_provider_does_nothing(monkeypatch):
    monkeypatch.setattr(connections, "active_session", lambda name: None)
    monkeypatch.setattr(connections, "provider_base_url", lambda name: "https://model.example")
    assert connections.terminate_provider("remote") == (False, None)
