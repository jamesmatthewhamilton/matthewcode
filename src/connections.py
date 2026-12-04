"""Connect MatthewCode to model providers through llm-connections.

Select application configuration and connect Slurm tunnel URLs to providers.
The submodule handles model requests, SSH, jobs, and readiness. Diagnostics and
shutdown are shared by flags and slash commands; help only reads configuration.
"""

import os
import sys
import tempfile
import time
import urllib.error
import urllib.request

import yaml

from src.config import CONFIG, CONFIG_FILE, SCRIPT_DIR

# Support running the repository directly without installing its submodules.
for path in (
    "llm-connections/python",
    "llm-connections/slurm-manipulator/python",
):
    sys.path.insert(0, os.path.join(SCRIPT_DIR, path))

from llm_connections import LLMConnection, ProviderCatalog
from llm_connections.config import load_providers as read_providers


def load_providers(provider_name=None):
    """Load the app's configured providers after CLI arguments are known."""
    from src.display import console
    from src.prompt import get_prompt

    def status(key, **fields):
        console.print(get_prompt("pipeline_status", key, **fields))

    paths = [os.path.expanduser("~/.llm-connections/config.yaml")]
    if "llm-providers" in CONFIG:
        paths.append(CONFIG_FILE)
    load_connections(paths, provider_name=provider_name, status=status)


def _providers_help_text():
    """Read provider descriptions without starting models, jobs, or tunnels."""
    paths = (os.path.expanduser("~/.llm-connections/config.yaml"), CONFIG_FILE)
    return ProviderCatalog.from_paths(paths).format(title="providers")


def load_connections(paths, provider_name=None, status=None):
    """Use the library to read providers and start the selected Slurm sessions.

    The first config supplies shared Slurm sessions. Later configs can add or
    override providers that use those sessions. With no provider name, start
    every referenced session.
    """
    paths = [os.path.expanduser(os.fspath(path)) for path in paths]
    started = {}
    for path in paths:
        providers = read_providers(path)
        refs = {
            name: provider["slurm_session"]
            for name, provider in providers.items()
            if isinstance(provider, dict) and provider.get("slurm_session")
            and (not provider_name or name == provider_name)
        }
        if not refs:
            LLMConnection.load(path)
            continue

        # Preserve raw values so LLMConnection.load expands environment variables once.
        with open(path) as source:
            providers = yaml.safe_load(source)["llm-providers"]
        from llm_connections.slurm_session import SlurmSession

        if not started:
            SlurmSession.load(paths[0])
        for name, session_name in refs.items():
            if session_name not in started:
                if status:
                    status("starting_slurm", name=session_name)
                started[session_name] = SlurmSession.get(session_name).start()
            handle = started[session_name]
            providers[name]["base_url"] = handle.local_url
            providers[name].pop("slurm_session", None)
            providers[name].pop("ssh_tunnel", None)
            if status:
                status("provider_ready", provider=name, url=handle.local_url,
                       job_id=handle.job_id, gpu=handle.gpu_info)

        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as stream:
            yaml.safe_dump({"llm-providers": providers}, stream)
            stream.flush()
            LLMConnection.load(stream.name)


def provider_base_url(name):
    """Return a registered provider's endpoint, or None if it has no endpoint."""
    try:
        client = LLMConnection.get(name)
    except KeyError:
        return None
    return getattr(getattr(client, "_provider", None), "base_url", None)


def probe_provider(name, timeout=5.0):
    """Return ``(path, status, seconds, body)`` for Ollama diagnostic endpoints."""
    base_url = provider_base_url(name)
    results = []
    for path in ("/api/tags", "/api/ps"):
        if not base_url:
            results.append((path, "?", 0.0, "no base_url"))
            continue
        started = time.time()
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + path, timeout=timeout) as response:
                body = response.read().decode("utf-8", errors="replace")
                code = response.status
                body = body[:500]
        except urllib.error.HTTPError as exc:
            code, body = exc.code, str(exc)
        except Exception as exc:
            code, body = "ERR", f"{type(exc).__name__}: {exc}"
        results.append((path, code, time.time() - started, body))
    return results


def active_session(name):
    """Find the Slurm runtime owning a provider endpoint, if Slurm is installed."""
    base_url = provider_base_url(name)
    if not base_url:
        return None
    try:
        from llm_connections.slurm_session import SlurmSession
    except ImportError:
        return None
    return SlurmSession.active_by_local_url(base_url)


def terminate_provider(name):
    """Return ``(managed, terminated_target)`` after stopping a managed runtime.

    A local server that is already stopped returns ``(True, None)``. A remote
    endpoint without an owned Slurm session returns ``(False, None)``.
    """
    handle = active_session(name)
    if handle is not None:
        handle.kill()
        return True, f"Slurm job {handle.job_id} on cluster {handle.cluster}"
    base_url = provider_base_url(name)
    if base_url and ("localhost" in base_url or "127.0.0.1" in base_url):
        from llm_connections.llm_providers.ollama import kill_local_server
        return True, "local ollama serve" if kill_local_server() else None
    return False, None
