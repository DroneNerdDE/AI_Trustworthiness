import json

from facts_eval.search.base import create_result_string, to_tool_response
from facts_eval.search.brave import BraveSearch

BRAVE_SAMPLE = {
    "web": {
        "results": [
            {"title": "T1", "url": "https://a", "description": "D1", "extra_snippets": ["s1"]},
            {"title": "T2", "url": "https://b", "description": "D2"},
        ]
    }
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
    assert json.loads(to_tool_response(None, []).tool_content) == {
        "result": "Error: Brave API error."
    }
    assert json.loads(to_tool_response({"web": {}}, []).tool_content) == {
        "result": "No results returned."
    }
    ok = to_tool_response(BRAVE_SAMPLE, BraveSearch.parse(BRAVE_SAMPLE))
    assert ok.n_results == 2 and ok.error is None
