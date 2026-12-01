"""Tavily search backend (search API built for LLM agents; free student plan).

Runs with `include_answer=false` so the model gets raw results only, never Tavily's
generated answer. Tavily's `content` is an extracted page excerpt, usually longer than a
Brave description, and Tavily re-ranks results for LLM use; both limit comparability.
"""

from __future__ import annotations

import httpx

from .http import HttpSearch


class TavilySearch(HttpSearch):
    name = "tavily"
    env_key = "TAVILY_API_KEY"
    _ENDPOINT = "https://api.tavily.com/search"

    def _request(self, query: str) -> httpx.Response:
        return self._client.post(
            self._ENDPOINT,
            json={
                "query": query,
                "max_results": self.num_results,
                "search_depth": "basic",  # 1 credit per search
                "topic": "general",
                "include_answer": False,
                "include_raw_content": False,
                "include_images": False,
            },
            headers={"Authorization": f"Bearer {self.api_key}"},
        )

    @staticmethod
    def parse(data: dict) -> list[dict]:
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "extra_snippets": [],
                "description": r.get("content", ""),
            }
            for r in data.get("results", [])
        ]
