"""Shared plumbing for HTTP search APIs: retries, error handling and result formatting.

Every backend maps its own response to the notebook's result fields (title, url,
description, extra_snippets), so the model sees the same tool output format whichever
provider is used. Callers must not persist `tool_content` (provider terms).
"""

from __future__ import annotations

import logging

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import SearchResponse, to_tool_response

log = logging.getLogger(__name__)


class HttpSearch:
    name = "http"
    env_key = ""

    def __init__(self, api_key: str, num_results: int = 5, timeout: float = 30.0):
        if not api_key:
            raise ValueError(f"{self.name} API key is required (set {self.env_key} in .env).")
        self.api_key = api_key
        self.num_results = num_results
        self._client = httpx.Client(timeout=timeout)

    def _request(self, query: str) -> httpx.Response:
        raise NotImplementedError

    def parse(self, data: dict) -> list[dict]:
        raise NotImplementedError

    # Notebook: retry(tries=3, delay=1, backoff=2)
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1), reraise=True)
    def _search(self, query: str) -> dict:
        response = self._request(query)
        response.raise_for_status()
        return response.json()

    def search(self, query: str) -> SearchResponse:
        try:
            raw = self._search(query)
        except Exception as e:  # the notebook returns an error string to the model instead
            log.warning("%s search failed for %r: %s", self.name, query, e)
            raw = None
        return to_tool_response(raw, self.parse(raw)[: self.num_results] if raw else [])
