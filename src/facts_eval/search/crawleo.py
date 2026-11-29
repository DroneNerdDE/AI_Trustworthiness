"""Crawleo search backend (fallback if no Brave research credits are granted).

UNVERIFIED: written without access to a Crawleo account. Before using it, check the
endpoint, auth header and response fields against the official Crawleo docs and adjust
CRAWLEO_ENDPOINT / CRAWLEO_AUTH_HEADER or `parse()`. Results are formatted exactly like
Brave results so the model sees the same tool output format.
"""

from __future__ import annotations

import logging
import os

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import SearchResponse, to_tool_response

log = logging.getLogger(__name__)


class CrawleoSearch:
    name = "crawleo"

    def __init__(self, api_key: str, num_results: int = 5, timeout: float = 60.0):
        if not api_key:
            raise ValueError("Crawleo API key is required (set CRAWLEO_API_KEY in .env).")
        self.endpoint = os.environ.get("CRAWLEO_ENDPOINT", "https://api.crawleo.dev/api/v1/search")
        auth_header = os.environ.get("CRAWLEO_AUTH_HEADER", "x-api-key")
        self._client = httpx.Client(timeout=timeout, headers={auth_header: api_key})
        self.num_results = num_results

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1), reraise=True)
    def _search(self, query: str) -> dict:
        response = self._client.get(self.endpoint, params={"query": query, "max_pages": 1})
        response.raise_for_status()
        return response.json()

    def parse(self, data: dict) -> list[dict]:
        # Accept the common shapes {"results": [...]} / {"data": {"results": [...]}}.
        items = data.get("results") or data.get("data", {}).get("results") or []
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("url") or r.get("link", ""),
                "extra_snippets": r.get("extra_snippets", []),
                "description": r.get("description") or r.get("snippet", ""),
            }
            for r in items[: self.num_results]
        ]

    def search(self, query: str) -> SearchResponse:
        try:
            raw = self._search(query)
        except Exception as e:
            log.warning("Crawleo search failed for %r: %s", query, e)
            raw = None
        return to_tool_response(raw, self.parse(raw) if raw else [])
