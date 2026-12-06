"""Load the configured project documents as read-only conversation context."""

from glob import glob
from pathlib import Path
import sys

from src.config import CONFIG, get_prompt


PROJECT_FILE_MESSAGE_NAME = "project_file"


def read_project_files():
    """Read matching local files once, in pattern order and then filename order."""
    patterns = CONFIG.get("Always_Read_Files") or []
    if isinstance(patterns, str):
        patterns = [patterns]
    if not isinstance(patterns, list):
        return []

    directory = Path.cwd()
    filenames = []
    for pattern in patterns:
        if not isinstance(pattern, str):
            continue
        local_pattern = Path(pattern)
        if len(local_pattern.parts) == 1:
            filenames.extend(sorted(glob(local_pattern.name, root_dir=directory)))

    messages = []
    for filename in dict.fromkeys(filenames):
        path = directory / filename
        try:
            if not path.is_file():
                continue
            target = path.resolve()
            if target.parent != directory:
                continue
            with target.open(encoding="utf-8", newline="") as source:
                contents = source.read()
        except FileNotFoundError:
            continue
        except (OSError, UnicodeError) as error:
            print(f"Could not read project file {filename}: {error}", file=sys.stderr)
            continue
        content = get_prompt("pipeline_project_files", "context", filename=path.name, contents=contents)
        messages.append({"role": "user", "name": PROJECT_FILE_MESSAGE_NAME, "content": content})
    return messages


def split_project_files(messages):
    """Separate saved project references from the session's conversation and handoff."""
    conversation, project_files = [], []
    for message in messages:
        if message.get("name") == PROJECT_FILE_MESSAGE_NAME:
            project_files.append(message)
        else:
            conversation.append(message)
    return conversation, project_files
