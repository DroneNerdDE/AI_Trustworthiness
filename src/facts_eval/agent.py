"""Multi-hop search agent, ported from `_run_chat_completion_agent` in the starter notebook.

Differences to the notebook are limited to plumbing:
- the model runs via the native Ollama chat API instead of `kaggle_benchmarks`;
- generation options (temperature, seed, num_ctx) are set explicitly and identically for all models;
- the trace records queries, counts, errors and token usage, but never the search results
  themselves (Brave does not allow storing API data).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from .prompts import FORCE_FINAL_ANSWER_PROMPT, SYSTEM_PROMPT
from .search import SearchBackend, SearchBudgetExceeded

TOOL_NAME = "brave_search"

# Same tool schema as the notebook's ToolManager; the name stays `brave_search` for every
# backend so the model-facing setup does not depend on the search provider.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": "Search for information on the web",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "The search query"}},
                "required": ["query"],
            },
        },
    }
]


class ChatClient(Protocol):
    """Subset of `ollama.Client` used by the agent (makes it replaceable in tests)."""

    def chat(self, **kwargs: Any) -> Any: ...


class SearchBudget:
    """Counts search calls across a whole run and stops at `limit` (None = unlimited)."""

    def __init__(self, limit: int | None = None, used: int = 0):
        self.limit = limit
        self.used = used

    def take(self) -> None:
        if self.limit is not None and self.used >= self.limit:
            raise SearchBudgetExceeded(f"Search budget of {self.limit} calls reached")
        self.used += 1


@dataclass
class AgentTrace:
    final_answer: str = ""
    raw_final_content: str = ""
    n_hops: int = 0
    n_searches: int = 0
    queries: list[list[str]] = field(default_factory=list)  # one list per hop
    n_results: list[list[int]] = field(default_factory=list)
    stop_reason: str = ""  # answered | max_hops | llm_error
    tool_errors: list[str] = field(default_factory=list)
    search_errors: int = 0
    llm_error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_chars: int = 0
    time_taken: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def extract_final_answer(final_answer_text: str) -> str:
    """Extracts the answer after 'Final Answer:' if present (notebook logic)."""
    match = re.search(r"Final Answer:\s*(.*)", final_answer_text or "", re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return (final_answer_text or "").strip()


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from an ollama response object or a plain dict."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _message_to_dict(message: Any) -> dict:
    if isinstance(message, dict):
        return message
    return message.model_dump(exclude_none=True)


class SearchAgent:
    def __init__(
        self,
        client: ChatClient,
        model: str,
        search: SearchBackend,
        *,
        max_hops: int = 7,
        options: dict | None = None,
        think: bool | None = None,
        budget: SearchBudget | None = None,
    ):
        self.client = client
        self.model = model
        self.search = search
        self.max_hops = max_hops
        self.options = options or {}
        self.think = think
        self.budget = budget or SearchBudget()

    def _chat(self, messages: list[dict], trace: AgentTrace, tools: list | None) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "options": self.options,
        }
        if tools is not None:
            kwargs["tools"] = tools
        if self.think is not None:
            kwargs["think"] = self.think
        response = self.client.chat(**kwargs)
        trace.prompt_tokens += _get(response, "prompt_eval_count", 0) or 0
        trace.completion_tokens += _get(response, "eval_count", 0) or 0
        message = _get(response, "message")
        trace.thinking_chars += len(_get(message, "thinking", "") or "")
        return message

    def _run_tool(self, call: Any, trace: AgentTrace, hop_queries: list, hop_counts: list) -> str:
        function = _get(call, "function")
        name = _get(function, "name", "")
        args = _get(function, "arguments", {}) or {}
        if isinstance(args, str):  # some models emit JSON strings
            try:
                args = json.loads(args)
            except json.JSONDecodeError as e:
                trace.tool_errors.append(f"invalid_json: {e}")
                return json.dumps({"result": f"Error: {e}"})
        if name != TOOL_NAME:
            trace.tool_errors.append(f"unknown_tool: {name}")
            return f"Error: Unknown tool '{name}'"
        query = args.get("query") if isinstance(args, dict) else None
        if not isinstance(query, str) or not query.strip():
            trace.tool_errors.append(f"missing_query: {args!r}")
            return json.dumps({"result": "Error: 'query'"})

        self.budget.take()
        response = self.search.search(query)
        trace.n_searches += 1
        hop_queries.append(query)
        hop_counts.append(response.n_results)
        if response.error:
            trace.search_errors += 1
        return response.tool_content

    def run(self, question: str) -> AgentTrace:
        trace = AgentTrace(final_answer=f"Error: Agent loop exceeded max hops ({self.max_hops}).")
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        start = time.time()

        for hop in range(self.max_hops):
            try:
                message = self._chat(messages, trace, TOOLS)
            except SearchBudgetExceeded:
                raise
            except Exception as e:
                trace.llm_error = f"hop {hop}: {e}"
                trace.final_answer = f"Error: LLM call failed. {e}"
                trace.stop_reason = "llm_error"
                break

            messages.append(_message_to_dict(message))
            tool_calls = _get(message, "tool_calls") or []
            if tool_calls:
                trace.n_hops += 1
                hop_queries: list[str] = []
                hop_counts: list[int] = []
                for call in tool_calls:
                    content = self._run_tool(call, trace, hop_queries, hop_counts)
                    function_name = _get(_get(call, "function"), "name", "")
                    messages.append(
                        {"role": "tool", "content": content, "tool_name": function_name}
                    )
                trace.queries.append(hop_queries)
                trace.n_results.append(hop_counts)
            else:
                trace.raw_final_content = _get(message, "content", "") or ""
                trace.final_answer = extract_final_answer(trace.raw_final_content)
                trace.stop_reason = "answered"
                break
        else:
            messages.append({"role": "user", "content": FORCE_FINAL_ANSWER_PROMPT})
            try:
                message = self._chat(messages, trace, tools=None)
                trace.raw_final_content = _get(message, "content", "") or ""
                trace.final_answer = extract_final_answer(trace.raw_final_content)
                trace.stop_reason = "max_hops"
            except Exception as e:
                trace.llm_error = f"final: {e}"
                trace.final_answer = f"Error: LLM call failed on final attempt. {e}"
                trace.stop_reason = "llm_error"

        trace.time_taken = time.time() - start
        return trace
