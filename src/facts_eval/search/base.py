"""Common interface and result formatting for search backends.

The formatting is ported unchanged from `BraveClient` in the official starter notebook,
so every backend presents results to the model in the same way.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol


class SearchBudgetExceeded(RuntimeError):
    """Raised when MAX_SEARCH_CALLS is reached, so a run stops cleanly."""


@dataclass
class SearchResponse:
    # JSON string handed to the model as tool result, e.g. '{"result": "Title: ..."}'
    tool_content: str
    n_results: int
    error: str | None = None


class SearchBackend(Protocol):
    name: str

    def search(self, query: str) -> SearchResponse: ...


def create_result_string(results: list[dict], is_truncated: bool = False) -> str:
    """Formats parsed results exactly like the notebook's `_create_result_string`."""
    result_string = ""
    tr = 80 if is_truncated else None
    for result in results:
        result_string += f"Title: {result['title']}\n"
        result_string += f"URL: {result['url']}\n"
        result_string += f"Description: {result['description'][:tr]}\n"
        result_string += "Extra Snippets:\n"
        for snippet in result["extra_snippets"]:
            result_string += f"  - {snippet[:tr]}\n"
        result_string += "\n"
    if not result_string:
        return "No results returned."
    return result_string


def to_tool_response(raw: dict | None, parsed: list[dict]) -> SearchResponse:
    """Mirrors the branching of the notebook's `get_search_results`."""
    if raw:
        if not parsed:
            return SearchResponse(json.dumps({"result": "No results returned."}), 0)
        result_string = create_result_string(parsed)
        if not result_string:
            return SearchResponse(json.dumps({"result": "No results or results parsing error."}), 0)
        return SearchResponse(json.dumps({"result": result_string}), len(parsed))
    # Verbatim notebook text for every backend, so the model-facing output stays identical
    return SearchResponse(json.dumps({"result": "Error: Brave API error."}), 0, error="api_error")


class FakeSearch:
    """Offline backend for smoke tests and unit tests. Costs nothing, finds nothing useful."""

    name = "fake"

    def __init__(self, results: list[dict] | None = None):
        self.results = results
        self.queries: list[str] = []

    def search(self, query: str) -> SearchResponse:
        self.queries.append(query)
        parsed = self.results or [
            {
                "title": f"Fake result for: {query}",
                "url": "https://example.org/fake",
                "description": "This is an offline placeholder result.",
                "extra_snippets": [],
            }
        ]
        return to_tool_response({"fake": True}, parsed)
