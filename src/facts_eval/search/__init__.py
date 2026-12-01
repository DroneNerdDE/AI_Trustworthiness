"""Search backends exposed to the model as the `brave_search` tool.

The tool name and result format stay identical for every backend (as in the official
notebook), so only the provider behind the tool changes.
"""

from __future__ import annotations

import os

from .base import FakeSearch, SearchBackend, SearchBudgetExceeded, SearchResponse

BACKENDS = ("serper", "tavily", "brave", "fake")


def make_backend(name: str, num_results: int = 5) -> SearchBackend:
    if name == "fake":
        return FakeSearch()
    if name == "serper":
        from .serper import SerperSearch as cls
    elif name == "tavily":
        from .tavily import TavilySearch as cls
    elif name == "brave":
        from .brave import BraveSearch as cls
    else:
        raise ValueError(f"Unknown search backend '{name}', choose one of {BACKENDS}")
    return cls(api_key=os.environ.get(cls.env_key, ""), num_results=num_results)


__all__ = [
    "BACKENDS",
    "FakeSearch",
    "SearchBackend",
    "SearchBudgetExceeded",
    "SearchResponse",
    "make_backend",
]
