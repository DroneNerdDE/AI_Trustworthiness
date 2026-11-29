from __future__ import annotations

from types import SimpleNamespace

import pytest


def tool_call(query: str, name: str = "brave_search"):
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments={"query": query}))


def response(content: str = "", tool_calls=None, thinking: str = ""):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    if thinking:
        message["thinking"] = thinking
    return {"message": message, "prompt_eval_count": 10, "eval_count": 5}


class ScriptedClient:
    """Fake ollama client that replays a list of responses and records the requests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def scripted():
    return ScriptedClient
