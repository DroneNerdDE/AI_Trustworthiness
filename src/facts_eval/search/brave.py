"""Brave Search API backend, ported from the official starter notebook (leaderboard setup)."""

from __future__ import annotations

import httpx

from .http import HttpSearch


class BraveSearch(HttpSearch):
    name = "brave"
    env_key = "BRAVE_API_KEY"
    _ENDPOINT = "https://api.search.brave.com/res/v1/web/search"

    def _request(self, query: str) -> httpx.Response:
        return self._client.get(
            self._ENDPOINT,
            params={"q": query, "count": self.num_results},
            headers={"Accept": "application/json", "X-Subscription-Token": self.api_key},
        )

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
