import json

import pytest

from facts_eval.agent import SearchAgent, SearchBudget, extract_final_answer
from facts_eval.prompts import FORCE_FINAL_ANSWER_PROMPT, SYSTEM_PROMPT
from facts_eval.search import FakeSearch, SearchBudgetExceeded

from .conftest import response, tool_call


def test_extract_final_answer():
    assert extract_final_answer("blah\nFinal Answer: Munich") == "Munich"
    assert extract_final_answer("  Munich  ") == "Munich"
    assert extract_final_answer("final answer:   489\n") == "489"


def test_two_hops_then_answer(scripted):
    client = scripted(
        [
            response(tool_calls=[tool_call("q1"), tool_call("q2")]),
            response(tool_calls=[tool_call("q3")]),
            response("Final Answer: Naruko Dam"),
        ]
    )
    search = FakeSearch()
    agent = SearchAgent(client, "m", search, max_hops=7, options={"seed": 0})
    trace = agent.run("question?")

    assert trace.final_answer == "Naruko Dam"
    assert trace.stop_reason == "answered"
    assert trace.n_hops == 2
    assert trace.n_searches == 3
    assert trace.queries == [["q1", "q2"], ["q3"]]
    assert search.queries == ["q1", "q2", "q3"]
    assert trace.prompt_tokens == 30

    first = client.calls[0]
    assert first["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert first["options"] == {"seed": 0}
    assert first["tools"][0]["function"]["name"] == "brave_search"
    # tool results are passed back to the model, one message per call
    tool_msgs = [m for m in client.calls[2]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 3
    assert "Fake result for: q1" in json.loads(tool_msgs[0]["content"])["result"]


def test_trace_contains_no_search_results(scripted):
    client = scripted([response(tool_calls=[tool_call("q1")]), response("x")])
    trace = SearchAgent(client, "m", FakeSearch()).run("q")
    assert "Fake result" not in json.dumps(trace.to_dict())


def test_max_hops_forces_final_answer(scripted):
    client = scripted(
        [response(tool_calls=[tool_call(f"q{i}")]) for i in range(2)]
        + [response("Final Answer: 56")]
    )
    trace = SearchAgent(client, "m", FakeSearch(), max_hops=2).run("q")
    assert trace.stop_reason == "max_hops"
    assert trace.final_answer == "56"
    last = client.calls[-1]
    assert "tools" not in last
    assert last["messages"][-1] == {"role": "user", "content": FORCE_FINAL_ANSWER_PROMPT}


def test_llm_error_is_recorded(scripted):
    trace = SearchAgent(scripted([RuntimeError("boom")]), "m", FakeSearch()).run("q")
    assert trace.stop_reason == "llm_error"
    assert trace.final_answer.startswith("Error: LLM call failed.")


def test_bad_tool_calls(scripted):
    client = scripted(
        [
            response(tool_calls=[tool_call("x", name="web_search")]),
            response(tool_calls=[{"function": {"name": "brave_search", "arguments": "{not json"}}]),
            response("done"),
        ]
    )
    search = FakeSearch()
    trace = SearchAgent(client, "m", search).run("q")
    assert len(trace.tool_errors) == 2
    assert trace.n_searches == 0 and search.queries == []


def test_budget_stops_run(scripted):
    client = scripted([response(tool_calls=[tool_call("q1"), tool_call("q2")])])
    agent = SearchAgent(client, "m", FakeSearch(), budget=SearchBudget(limit=1))
    with pytest.raises(SearchBudgetExceeded):
        agent.run("q")
