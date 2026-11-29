"""Brave Search API backend, ported from the official starter notebook.

Brave's terms do not allow storing API results. This module therefore returns the
formatted results only to the agent loop; callers must not persist `tool_content`.
"""

from __future__ import annotations

import logging

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import SearchResponse, to_tool_response

log = logging.getLogger(__name__)


class BraveSearch:
    name = "brave"
    _ENDPOINT = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, api_key: str, num_results: int = 5, timeout: float = 30.0):
        if not api_key:
            raise ValueError("Brave API key is required (set BRAVE_API_KEY in .env).")
        self._client = httpx.Client(
            timeout=timeout,
            headers={"Accept": "application/json", "X-Subscription-Token": api_key},
        )
        self.num_results = num_results

    # Notebook: retry(tries=3, delay=1, backoff=2)
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1), reraise=True)
    def _search(self, query: str) -> dict:
        response = self._client.get(self._ENDPOINT, params={"q": query, "count": self.num_results})
        response.raise_for_status()
        return response.json()

    @staticmethod
    def parse(data: dict) -> list[dict]:
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "extra_snippets": r.get("extra_snippets", []),
                "description": r.get("description", ""),
            }
            for r in data.get("web", {}).get("results", [])
        ]

    def search(self, query: str) -> SearchResponse:
        try:
            raw = self._search(query)
        except Exception as e:  # notebook returns an error string to the model instead of failing
            log.warning("Brave search failed for %r: %s", query, e)
            raw = None
        return to_tool_response(raw, self.parse(raw) if raw else [])
