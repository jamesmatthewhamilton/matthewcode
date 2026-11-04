"""Load application settings and locate resources relative to this checkout.

Repository resources belong beside the launcher, regardless of the directory
where the user runs it. Session history belongs in the user's home directory.
Configuration is data; importing this module never connects to a model.
"""

import os

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY_DIR = os.path.expanduser("~/.matthewcode")
CONFIG_FILE = os.path.join(SCRIPT_DIR, "config", "config.yaml")
QUOTES_FILE = os.path.join(SCRIPT_DIR, "config", "quotes.json")
THINKING_FILE = os.path.join(SCRIPT_DIR, "config", "thinking.json")

def load_config() -> dict:
    """Read application settings from config/config.yaml."""
    import yaml

    with open(CONFIG_FILE, "r") as f:
        config = yaml.safe_load(f) or {}

    return config


CONFIG = load_config()
