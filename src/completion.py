"""Generate one continuation from a conversation, without executing any tools.

The provider accepts chat messages as model input. Its continuation can contain
text, structured tool requests, or both. Collecting a stream is separate from
deciding what to do with it; that decision belongs to the pipeline.
"""

from dataclasses import dataclass

from src.display import ThinkingDisplay
from src.history import model_message


@dataclass
class Completion:
    """The generated output of one model request."""

    text: str
    tool_calls: list
    prompt_tokens: int


def generate_completion(client, messages, *, tools=None, interactive=False):
    """Collect one streamed response; leave conversation and tool execution alone."""
    response = client.chat([model_message(m) for m in messages], tools=tools, stream=True)
    text = ""
    calls = []
    thinking = ThinkingDisplay(interactive)
    try:
        for chunk in response:
            if chunk.text:
                text += chunk.text
                thinking.update()
            if chunk.tool_calls:
                calls.extend(chunk.tool_calls)
        # Some providers only populate the final response after iteration.
        return Completion(text or response.text, calls or response.tool_calls,
                          response.prompt_tokens or 0)
    finally:
        thinking.finish()
