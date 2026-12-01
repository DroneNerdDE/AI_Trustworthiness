import json

import httpx
import pytest

from facts_eval.search import make_backend
from facts_eval.search.base import create_result_string, to_tool_response
from facts_eval.search.brave import BraveSearch
from facts_eval.search.serper import SerperSearch
from facts_eval.search.tavily import TavilySearch

BRAVE_SAMPLE = {
    "web": {
        "results": [
            {"title": "T1", "url": "https://a", "description": "D1", "extra_snippets": ["s1"]},
            {"title": "T2", "url": "https://b", "description": "D2"},
        ]
    }
}
SERPER_SAMPLE = {
    "answerBox": {"answer": "LEAKED"},
    "knowledgeGraph": {"title": "LEAKED"},
    "organic": [
        {"title": f"T{i}", "link": f"https://s{i}", "snippet": f"S{i}", "position": i}
        for i in range(1, 9)
    ],
}
TAVILY_SAMPLE = {
    "answer": "LEAKED",
    "results": [{"title": "T1", "url": "https://t", "content": "C1", "score": 0.9}],
}


def test_brave_parse_and_format_match_notebook():
    parsed = BraveSearch.parse(BRAVE_SAMPLE)
    assert parsed[1]["extra_snippets"] == []
    text = create_result_string(parsed)
    assert text == (
        "Title: T1\nURL: https://a\nDescription: D1\nExtra Snippets:\n  - s1\n\n"
        "Title: T2\nURL: https://b\nDescription: D2\nExtra Snippets:\n\n"
    )


def test_tool_response_branches():
    error = json.loads(to_tool_response(None, []).tool_content)
    assert error == {"result": "Error: Brave API error."}
    assert json.loads(to_tool_response({"web": {}}, []).tool_content) == {
        "result": "No results returned."
    }
    ok = to_tool_response(BRAVE_SAMPLE, BraveSearch.parse(BRAVE_SAMPLE))
    assert ok.n_results == 2 and ok.error is None


def _mock(backend, payload, seen, status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json=payload)

    backend._client = httpx.Client(transport=httpx.MockTransport(handler))
    return backend


def test_serper_request_and_parsing():
    seen = []
    backend = _mock(SerperSearch("key", num_results=5), SERPER_SAMPLE, seen)
    response = backend.search("dam 1972")
    request = seen[0]
    assert request.method == "POST" and str(request.url) == "https://google.serper.dev/search"
    assert request.headers["X-API-KEY"] == "key"
    assert json.loads(request.content) == {"q": "dam 1972", "num": 5}
    assert response.n_results == 5  # capped to num_results
    text = json.loads(response.tool_content)["result"]
    assert text.startswith("Title: T1\nURL: https://s1\nDescription: S1\nExtra Snippets:\n")
    assert "LEAKED" not in text  # answer box / knowledge graph never reach the model


def test_tavily_request_and_parsing():
    seen = []
    backend = _mock(TavilySearch("tvly-key", num_results=5), TAVILY_SAMPLE, seen)
    response = backend.search("q")
    body = json.loads(seen[0].content)
    assert seen[0].headers["Authorization"] == "Bearer tvly-key"
    assert body["include_answer"] is False and body["max_results"] == 5
    assert body["search_depth"] == "basic"
    text = json.loads(response.tool_content)["result"]
    assert "Description: C1" in text and "LEAKED" not in text


def test_http_error_becomes_notebook_error(monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    seen = []
    backend = _mock(SerperSearch("key"), {}, seen, status=500)
    response = backend.search("q")
    assert len(seen) == 3  # notebook: 3 tries
    assert response.error == "api_error"
    assert json.loads(response.tool_content) == {"result": "Error: Brave API error."}


@pytest.mark.parametrize("name,env", [("serper", "SERPER_API_KEY"), ("tavily", "TAVILY_API_KEY")])
def test_make_backend_needs_key(monkeypatch, name, env):
    monkeypatch.delenv(env, raising=False)
    with pytest.raises(ValueError, match=env):
        make_backend(name)
    monkeypatch.setenv(env, "k")
    assert make_backend(name).name == name
