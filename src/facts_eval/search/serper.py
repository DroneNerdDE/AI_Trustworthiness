"""Serper (Google web search results) backend.

Closest replacement for Brave: plain ranked web results from a general search index,
without an AI-generated answer. Only the organic results are passed to the model, like
`web.results` for Brave; Google's answer box and knowledge graph are dropped on purpose.
Serper returns one snippet per result and no extra snippets, so the model sees less text
per result than with Brave.
"""

from __future__ import annotations

import httpx

from .http import HttpSearch


class SerperSearch(HttpSearch):
    name = "serper"
    env_key = "SERPER_API_KEY"
    _ENDPOINT = "https://google.serper.dev/search"

    def _request(self, query: str) -> httpx.Response:
        return self._client.post(
            self._ENDPOINT,
            json={"q": query, "num": self.num_results},
            headers={"X-API-KEY": self.api_key, "Content-Type": "application/json"},
        )

    @staticmethod
    def parse(data: dict) -> list[dict]:
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("link", ""),
                "extra_snippets": [],
                "description": r.get("snippet", ""),
            }
            for r in data.get("organic", [])
        ]
