"""Batch grading with a fake Batch API backend (no network)."""

import json
from pathlib import Path

import pytest

from facts_eval import storage
from facts_eval.batch import (
    BatchGrader,
    Item,
    chunk_items,
    make_key,
    parse_result_line,
    split_key,
)
from facts_eval.judge import build_prompt

GOLD = {"a": ("Q one?", "Munich"), "b": ("Q two?", "489"), "c": ("Q three?", "Paris")}


class FakeBackend:
    """Grades A when the gold answer is in the prompt's predicted answer, else B."""

    def __init__(self, fail_keys=(), finish_after=1):
        self.jobs = {}
        self.fail_keys = set(fail_keys)
        self.finish_after = finish_after
        self.submitted = []

    def count_tokens(self, text):
        return len(text) // 4

    def submit(self, path, display_name):
        name = f"batches/{len(self.jobs) + 1}"
        lines = [json.loads(x) for x in Path(path).read_text().splitlines()]
        self.jobs[name] = {"lines": lines, "polls": 0}
        self.submitted.append(lines)
        return name

    def poll(self, name):
        job = self.jobs[name]
        job["polls"] += 1
        if job["polls"] < self.finish_after:
            return "JOB_STATE_RUNNING", None, None
        return "JOB_STATE_SUCCEEDED", f"files/{name}", None

    def download(self, file_name):
        name = file_name.removeprefix("files/")
        out = []
        for line in self.jobs[name]["lines"]:
            key = line["key"]
            if key in self.fail_keys:
                out.append({"key": key, "error": {"code": 500, "message": "boom"}})
                continue
            prompt = line["request"]["contents"][0]["parts"][0]["text"]
            predicted = prompt.split("Predicted answer: ")[-1].split("\n")[0]
            gold = prompt.split("Gold target: ")[-1].split("\n")[0]
            letter = "A" if gold in predicted else "B"
            out.append(
                {
                    "key": key,
                    "response": {
                        "candidates": [{"content": {"parts": [{"text": letter}]}}],
                        "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 1},
                    },
                }
            )
        return "\n".join(json.dumps(x) for x in out).encode()


@pytest.fixture
def results(tmp_path):
    for tag, answers in {
        "m:1b": {"a": "Munich", "b": "12", "c": "Paris"},
        "n:2b": {"a": "Berlin", "b": "489", "c": "I don't know"},
    }.items():
        for example_id, answer in answers.items():
            storage.append_jsonl(
                storage.answers_path(tag, tmp_path),
                {"example_id": example_id, "model": tag, "final_answer": answer},
            )
    return tmp_path


def grades(root, tag, judge="gemini/test-flash"):
    return {g["example_id"]: g for g in storage.read_jsonl(storage.grades_path(tag, judge, root))}


def make_grader(results, backend, **kw):
    return BatchGrader(
        backend=backend,
        judge_name="gemini/test-flash",
        thinking=False,
        tags=["m:1b", "n:2b"],
        gold=GOLD,
        results_dir=results,
        echo=lambda s: None,
        **kw,
    )


def test_key_roundtrip():
    assert split_key(make_key("qwen3:8b", "a0579c1528")) == ("qwen3:8b", "a0579c1528")


def test_chunks_respect_limit():
    items = [Item(str(i), "m", str(i), "", 40) for i in range(5)]
    chunks = chunk_items(items, 100)
    assert [len(c) for c in chunks] == [2, 2, 1]
    with pytest.raises(ValueError):
        chunk_items([Item("x", "m", "x", "", 101)], 100)


def test_parse_result_line():
    ok = {"key": "k", "response": {"candidates": [{"content": {"parts": [{"text": "B"}]}}]}}
    assert parse_result_line(ok) == ("k", "B", None)
    thought = {
        "key": "k",
        "response": {
            "candidates": [{"content": {"parts": [{"text": "A?", "thought": True}, {"text": "C"}]}}]
        },
    }
    assert parse_result_line(thought) == ("k", "C", None)
    blocked = {"key": "k", "response": {"candidates": [{"finishReason": "SAFETY"}]}}
    assert parse_result_line(blocked)[2] == "empty response (SAFETY)"
    assert "boom" in parse_result_line({"key": "k", "error": {"message": "boom"}})[2]


def test_grades_everything_in_same_format(results):
    backend = FakeBackend(finish_after=1)
    sleeps = []
    assert make_grader(results, backend).run(poll_seconds=7, sleep=sleeps.append)
    assert sleeps == [7]
    m, n = grades(results, "m:1b"), grades(results, "n:2b")
    assert {k: g["grade"] for k, g in m.items()} == {"a": "A", "b": "B", "c": "A"}
    assert {k: g["grade"] for k, g in n.items()} == {"a": "B", "b": "A", "c": "B"}
    g = m["a"]
    assert g["judge"] == "gemini/test-flash" and g["judge_error"] is None
    assert g["judge_thinking"] is False and g["model"] == "m:1b"
    # request = verbatim grader prompt, temperature 0, thinking off, no tools
    request = backend.submitted[0][0]["request"]
    assert request["contents"][0]["parts"][0]["text"] == build_prompt("Q one?", "Munich", "Munich")
    assert request["generation_config"] == {
        "temperature": 0.0,
        "thinking_config": {"thinking_budget": 0},
    }
    assert "tools" not in request


def test_splits_by_enqueued_tokens_and_waits_for_free_slot(results):
    backend = FakeBackend()
    one = len(build_prompt("Q three?", "Paris", "I don't know")) // 4 * 1.1
    grader = make_grader(results, backend, max_enqueued_tokens=int(one * 2.5))
    assert grader.run(poll_seconds=1, sleep=lambda s: None)
    assert [len(x) for x in backend.submitted] == [2, 2, 2]
    assert len(grades(results, "m:1b")) == len(grades(results, "n:2b")) == 3


def test_errors_are_retried_then_given_up(results):
    key = make_key("m:1b", "b")
    backend = FakeBackend(fail_keys={key})
    grader = make_grader(results, backend, max_attempts=2)
    assert grader.run(poll_seconds=1, sleep=lambda s: None)
    assert len(backend.submitted) == 2 and [x["key"] for x in backend.submitted[1]] == [key]
    g = grades(results, "m:1b")["b"]
    assert g["grade"] == "C" and "boom" in g["judge_error"]
    assert grader.state["failed_attempts"][key] == 2


def test_resume_does_not_resubmit_and_replaces_old_errors(results):
    path = storage.grades_path("m:1b", "gemini/test-flash", results)
    storage.append_jsonl(path, {"example_id": "a", "grade": "C", "judge_error": "503"})
    backend = FakeBackend(finish_after=99)
    assert not make_grader(results, backend).run(wait=False)
    assert len(backend.submitted) == 1
    # a new process picks up the active job from state.json
    backend.finish_after = 1
    assert make_grader(results, backend).run(wait=False)
    assert len(backend.submitted) == 1
    rows = list(storage.read_jsonl(path))
    assert len(rows) == 3 and all(r["judge_error"] is None for r in rows)


def test_stops_when_every_request_fails(results):
    keys = {make_key(t, e) for t in ["m:1b", "n:2b"] for e in "abc"}
    with pytest.raises(RuntimeError, match="all 6 requests failed"):
        make_grader(results, FakeBackend(fail_keys=keys)).run(sleep=lambda s: None)
