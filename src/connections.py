"""Use the llm-connections checkout to discover and connect model providers.

This adapter selects MatthewCode's configuration files and formats progress.
Provider requests, SSH, Slurm, probes, and termination belong to the submodule.
Help reads catalog metadata only; connections are loaded after argument parsing.
"""

import os
import sys

from src.config import CONFIG, CONFIG_FILE, SCRIPT_DIR

# Support running the repository directly without installing its submodules.
sys.path.insert(0, os.path.join(SCRIPT_DIR, "llm-connections", "python"))
for path in (
    os.path.join(SCRIPT_DIR, "llm-connections", "slurm-manipulator", "python"),
    os.path.expanduser("~/Repos/slurm-manipulator/python"),
):
    if os.path.isdir(path):
        sys.path.insert(0, path)
        break

from llm_connections import LLMConnection, ProviderCatalog
from llm_connections.runtime import (
    active_session,
    load_connections,
    probe_provider,
    provider_base_url,
    terminate_provider,
)


def load_providers(provider_name=None):
    """Ask the submodule to connect providers after CLI arguments are known."""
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
