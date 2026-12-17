"""Grading through the Gemini Batch API: half the price of `grade`, results within 24 hours.

Same judge input as `grade`: the verbatim grader prompt of the starter notebook, temperature 0,
thinking off, no tools (grading only compares an answer with its gold answer, so no Search
grounding). Grades are written to the same `grades.<judge>.jsonl` files with the same judge
name, so `report` treats them exactly like grades from `grade`.

The Batch API limits the tokens queued across all active jobs of a model (Tier 1: 3M for
Gemini 3.5 and 3.8 Flash, Dec 2026). The full set needs roughly 13M input tokens, so the work is split into
jobs that each stay under the limit and new jobs are submitted as earlier ones finish.

State (job names and which answers each job holds) is kept in
`results/batches/<judge>/state.json`, so a run can be stopped and resumed at any time. The
request files in that folder contain the questions and gold answers and are git-ignored
(the dataset is not redistributed).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from . import storage
from .judge import build_prompt, parse_letter

FINISHED_OK = {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"}
FINISHED_BAD = {"JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}
KEY_SEP = "|"  # Ollama tags contain ":" but never "|"


def make_key(tag: str, example_id: str) -> str:
    return f"{tag}{KEY_SEP}{example_id}"


def split_key(key: str) -> tuple[str, str]:
    tag, example_id = key.rsplit(KEY_SEP, 1)
    return tag, example_id


def build_request(prompt: str, thinking: bool) -> dict:
    """GenerateContentRequest for one grade, same settings as GeminiJudge."""
    config: dict = {"temperature": 0.0}
    if not thinking:
        config["thinking_config"] = {"thinking_budget": 0}
    return {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generation_config": config,
    }


def response_text(response: dict) -> str:
    """Text of the first candidate, without thought parts (like `response.text`)."""
    candidates = response.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def parse_result_line(line: dict) -> tuple[str, str, str | None]:
    """(key, raw text, error) of one line of a batch result file."""
    key = line.get("key", "")
    if line.get("error"):
        return key, "", json.dumps(line["error"], ensure_ascii=False)
    response = line.get("response") or {}
    raw = response_text(response)
    if not raw:
        candidates = response.get("candidates") or [{}]
        reason = candidates[0].get("finishReason") or response.get("promptFeedback") or "empty"
        return key, "", f"empty response ({reason})"
    return key, raw, None


@dataclass
class Item:
    key: str
    tag: str
    example_id: str
    prompt: str
    tokens: int


def chunk_items(items: list[Item], max_tokens: int) -> list[list[Item]]:
    """Greedy split into consecutive chunks of at most max_tokens estimated tokens."""
    chunks: list[list[Item]] = []
    current: list[Item] = []
    total = 0
    for item in items:
        if item.tokens > max_tokens:
            raise ValueError(f"{item.key} alone needs ~{item.tokens} tokens > {max_tokens}")
        if current and total + item.tokens > max_tokens:
            chunks.append(current)
            current, total = [], 0
        current.append(item)
        total += item.tokens
    if current:
        chunks.append(current)
    return chunks


class BatchBackend(Protocol):
    def count_tokens(self, text: str) -> int: ...

    def submit(self, path: Path, display_name: str) -> str: ...

    def poll(self, name: str) -> tuple[str, str | None, str | None]:
        """(state, result file name, error message)"""
        ...

    def download(self, file_name: str) -> bytes: ...


class GeminiBatchBackend:
    def __init__(self, model: str, api_key: str):
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model = model

    def count_tokens(self, text: str) -> int:
        result = self._client.models.count_tokens(model=self.model, contents=text)
        return int(result.total_tokens or 0)

    def submit(self, path: Path, display_name: str) -> str:
        from google.genai import types

        uploaded = self._client.files.upload(
            file=str(path),
            config=types.UploadFileConfig(display_name=display_name, mime_type="jsonl"),
        )
        job = self._client.batches.create(
            model=self.model, src=uploaded.name, config={"display_name": display_name}
        )
        return job.name

    def poll(self, name: str) -> tuple[str, str | None, str | None]:
        job = self._client.batches.get(name=name)
        state = job.state.name if job.state else "JOB_STATE_UNSPECIFIED"
        file_name = job.dest.file_name if job.dest else None
        error = str(job.error) if job.error else None
        return state, file_name, error

    def download(self, file_name: str) -> bytes:
        return self._client.files.download(file=file_name)


@dataclass
class BatchGrader:
    """Submits, polls and collects batch jobs until every answer of `tags` has a grade."""

    backend: BatchBackend
    judge_name: str
    thinking: bool
    tags: list[str]
    gold: dict[str, tuple[str, str]]  # example_id -> (question, gold answer)
    results_dir: Path = storage.RESULTS_DIR
    max_enqueued_tokens: int = 2_700_000
    max_attempts: int = 3
    echo: Callable[[str], None] = print
    state: dict = field(default_factory=dict)
    _chars_per_token: float | None = None

    def __post_init__(self) -> None:
        self.work_dir = self.results_dir / "batches" / storage.judge_slug(self.judge_name)
        self.state_path = self.work_dir / "state.json"
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
        else:
            self.state = {"judge": self.judge_name, "jobs": []}
        self.state.setdefault("failed_attempts", {})

    # -- state ------------------------------------------------------------------------------

    def _save(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False))
        tmp.replace(self.state_path)

    def active_jobs(self) -> list[dict]:
        return [j for j in self.state["jobs"] if j["status"] == "active"]

    def _graded_ok(self, tag: str) -> set[str]:
        path = storage.grades_path(tag, self.judge_name, self.results_dir)
        return {g["example_id"] for g in storage.read_jsonl(path) if not g.get("judge_error")}

    def pending(self) -> list[Item]:
        """Answers without a valid grade that are not part of an active job."""
        queued = {k for j in self.active_jobs() for k in j["keys"]}
        attempts = self.state["failed_attempts"]
        queued |= {k for k, n in attempts.items() if n >= self.max_attempts}
        items = []
        for tag in self.tags:
            done = self._graded_ok(tag)
            for a in storage.read_jsonl(storage.answers_path(tag, self.results_dir)):
                key = make_key(tag, a["example_id"])
                if a["example_id"] in done or key in queued:
                    continue
                question, gold = self.gold[a["example_id"]]
                prompt = build_prompt(question, gold, a["final_answer"])
                items.append(Item(key, tag, a["example_id"], prompt, 0))
        if items:
            ratio = self._calibrate(items[0].prompt)
            for item in items:
                # 10% margin: a job over the limit is rejected as a whole
                item.tokens = int(len(item.prompt) / ratio * 1.1) + 1
        return items

    def _calibrate(self, sample: str) -> float:
        """Characters per token of the grader prompt, measured once with countTokens."""
        if self._chars_per_token is None:
            try:
                self._chars_per_token = len(sample) / max(1, self.backend.count_tokens(sample))
            except Exception as e:  # counting is only an estimate; be conservative
                self.echo(f"countTokens failed ({e}); assuming 3 characters per token")
                self._chars_per_token = 3.0
        return self._chars_per_token

    # -- one step ---------------------------------------------------------------------------

    def refresh(self) -> None:
        """Poll active jobs; collect finished ones; release failed ones for resubmission."""
        for job in self.active_jobs():
            state, file_name, error = self.backend.poll(job["name"])
            job["state"] = state
            if state in FINISHED_OK and file_name:
                self.collect(job, file_name)
            elif state in FINISHED_OK or state in FINISHED_BAD:
                job["status"] = "failed"
                job["error"] = error or f"{state} without result file"
                self.echo(f"{job['display_name']}: {state} ({job['error']}); will resubmit")
            self._save()

    def collect(self, job: dict, file_name: str) -> None:
        data = self.backend.download(file_name)
        lines = [json.loads(x) for x in data.decode("utf-8").splitlines() if x.strip()]
        by_tag: dict[str, list[dict]] = {}
        seen, errors = set(), 0
        attempts = self.state["failed_attempts"]
        retries = {k for k in job["keys"] if attempts.get(k)}
        usage = {"prompt": 0, "output": 0}
        for line in lines:
            key, raw, error = parse_result_line(line)
            if key not in job["keys"] or key in seen:
                continue
            seen.add(key)
            meta = (line.get("response") or {}).get("usageMetadata") or {}
            usage["prompt"] += int(meta.get("promptTokenCount", 0))
            usage["output"] += int(meta.get("candidatesTokenCount", 0)) + int(
                meta.get("thoughtsTokenCount", 0)
            )
            tag, example_id = split_key(key)
            if error is not None:
                errors += 1
                attempts[key] = attempts.get(key, 0) + 1
            by_tag.setdefault(tag, []).append(
                {
                    "example_id": example_id,
                    "model": tag,
                    "judge": self.judge_name,
                    "judge_thinking": self.thinking,
                    "grade": "C" if error else parse_letter(raw),
                    "judge_raw": raw,
                    "judge_error": error,
                    "batch_job": job["name"],
                }
            )
        missing = len(set(job["keys"]) - seen)
        if seen and errors == len(seen) and not seen <= retries:
            # e.g. a rejected setting: every line fails the same way, retrying won't help
            first = next(r for rs in by_tag.values() for r in rs)["judge_error"]
            job.update(status="collected", result_file=file_name, n_errors=errors)
            self._save()
            raise RuntimeError(
                f"{job['display_name']}: all {errors} requests failed, stopping. First error: "
                f"{first}"
            )
        for tag, records in by_tag.items():
            path = storage.grades_path(tag, self.judge_name, self.results_dir)
            # drop earlier failed attempts so each answer has exactly one grade
            ok = {r["example_id"] for r in records if not r["judge_error"]}
            if ok and path.exists():
                kept = [
                    g
                    for g in storage.read_jsonl(path)
                    if not (g.get("judge_error") and g["example_id"] in ok)
                ]
                path.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in kept))
            prev = {g["example_id"] for g in storage.read_jsonl(path)}
            for r in records:
                if r["example_id"] not in prev:
                    storage.append_jsonl(path, r)
        job.update(status="collected", result_file=file_name, usage=usage)
        job.update(n_results=len(seen), n_errors=errors, n_missing=missing)
        self.echo(
            f"{job['display_name']}: collected {len(seen)} grades ({errors} errors, "
            f"{missing} missing; {usage['prompt']:,} input / {usage['output']:,} output tokens)"
        )

    def submit_what_fits(self) -> int:
        """Submit new jobs while the queued-token limit allows; returns the number submitted."""
        items = self.pending()
        if not items:
            return 0
        enqueued = sum(j["est_tokens"] for j in self.active_jobs())
        free = self.max_enqueued_tokens - enqueued
        chunks = chunk_items(items, self.max_enqueued_tokens)
        submitted = 0
        for chunk in chunks:
            est = sum(i.tokens for i in chunk)
            if est > free:
                break
            index = len(self.state["jobs"]) + 1
            display_name = f"facts-grade-{storage.judge_slug(self.judge_name)}-{index:03d}"
            path = self.work_dir / f"requests-{index:03d}.jsonl"
            self.work_dir.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as f:
                for i in chunk:
                    line = {"key": i.key, "request": build_request(i.prompt, self.thinking)}
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
            name = self.backend.submit(path, display_name)
            self.state["jobs"].append(
                {
                    "name": name,
                    "display_name": display_name,
                    "status": "active",
                    "state": "JOB_STATE_PENDING",
                    "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "request_file": path.name,
                    "est_tokens": est,
                    "keys": [i.key for i in chunk],
                }
            )
            self._save()
            free -= est
            submitted += 1
            self.echo(
                f"{display_name}: submitted {len(chunk)} requests (~{est:,} tokens) as {name}"
            )
        return submitted

    def summary(self) -> str:
        counts = {tag: len(self._graded_ok(tag)) for tag in self.tags}
        totals = {
            tag: sum(1 for _ in storage.read_jsonl(storage.answers_path(tag, self.results_dir)))
            for tag in self.tags
        }
        lines = [f"  {tag}: {counts[tag]}/{totals[tag]} graded" for tag in self.tags]
        given_up = [k for k, n in self.state["failed_attempts"].items() if n >= self.max_attempts]
        if given_up:
            lines.append(
                f"  {len(given_up)} answers failed {self.max_attempts} times and are left as "
                f"judge errors (see state.json); retry them with `grade --retry-errors`"
            )
        for j in self.active_jobs():
            lines.append(f"  {j['display_name']} {j['state']} ({len(j['keys'])} requests)")
        return "\n".join(lines)

    def run(self, wait: bool = True, poll_seconds: int = 120, sleep=time.sleep) -> bool:
        """One step (wait=False) or loop until all answers are graded. True when complete."""
        while True:
            self.refresh()
            self.submit_what_fits()
            remaining = len(self.pending())
            active = self.active_jobs()
            if not active and remaining == 0:
                self.echo("All answers graded.\n" + self.summary())
                return True
            if not active:
                raise RuntimeError(
                    f"{remaining} answers left but nothing could be submitted; "
                    f"raise --max-enqueued-tokens"
                )
            if not wait:
                self.echo(self.summary())
                return False
            self.echo(
                time.strftime("%H:%M:%S ")
                + f"{len(active)} job(s) running, {remaining} answers waiting for a free slot; "
                + f"next check in {poll_seconds}s"
            )
            sleep(poll_seconds)


def gold_lookup(rows: Iterable[tuple[str, str, str]]) -> dict[str, tuple[str, str]]:
    return {example_id: (problem, gold) for example_id, problem, gold in rows}
