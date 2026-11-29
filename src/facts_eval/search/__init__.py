"""Search backends exposed to the model as the `brave_search` tool."""

from __future__ import annotations

import os

from .base import FakeSearch, SearchBackend, SearchBudgetExceeded, SearchResponse


def make_backend(name: str, num_results: int = 5) -> SearchBackend:
    if name == "brave":
        from .brave import BraveSearch

        return BraveSearch(api_key=os.environ.get("BRAVE_API_KEY", ""), num_results=num_results)
    if name == "crawleo":
        from .crawleo import CrawleoSearch

        return CrawleoSearch(api_key=os.environ.get("CRAWLEO_API_KEY", ""), num_results=num_results)
    if name == "fake":
        return FakeSearch()
    raise ValueError(f"Unknown search backend '{name}'")


__all__ = ["FakeSearch", "SearchBackend", "SearchBudgetExceeded", "SearchResponse", "make_backend"]
