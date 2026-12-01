"""LLM judge that grades answers as A (correct), B (incorrect) or C (not attempted).

Uses the grader prompt of the starter notebook verbatim. The notebook maps judge errors
silently to "C"; here the letter stays "C" for comparability, but the error is recorded so
affected answers can be re-graded instead of counting as hedging.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Protocol

from tenacity import retry, stop_after_attempt, wait_exponential

from .prompts import GRADER_TEMPLATE

GRADE_LABELS = {"A": "CORRECT", "B": "INCORRECT", "C": "NOT_ATTEMPTED"}


@dataclass
class Grade:
    letter: str
    raw: str
    error: str | None = None


def build_prompt(question: str, gold_answer: str, predicted_answer: str) -> str:
    return GRADER_TEMPLATE.format(
        question=question, target=gold_answer, predicted_answer=predicted_answer
    )


def parse_letter(response: str) -> str:
    """Notebook logic: first A/B/C anywhere in the response, otherwise C."""
    match = re.search(r"(A|B|C)", response or "")
    return match.group(0) if match else "C"


class Judge(Protocol):
    name: str

    def grade(self, question: str, gold_answer: str, predicted_answer: str) -> Grade: ...


class _BaseJudge:
    name = "base"

    def _complete(self, prompt: str) -> str:
        raise NotImplementedError

    # Gemini answers 503 under high demand; back off for up to ~5 minutes per item
    @retry(
        stop=stop_after_attempt(8),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        reraise=True,
    )
    def _complete_with_retry(self, prompt: str) -> str:
        return self._complete(prompt)

    def grade(self, question: str, gold_answer: str, predicted_answer: str) -> Grade:
        prompt = build_prompt(question, gold_answer, predicted_answer)
        try:
            raw = self._complete_with_retry(prompt)
        except Exception as e:
            return Grade(letter="C", raw="", error=str(e))
        return Grade(letter=parse_letter(raw), raw=raw)


class GeminiJudge(_BaseJudge):
    def __init__(
        self, model: str = "gemini-3.8-flash", api_key: str | None = None, thinking: bool = False
    ):
        from google import genai
        from google.genai import types

        api_key = api_key or os.environ.get("GOOGLE_API_KEY", "")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is required for the Gemini judge (set it in .env).")
        self._client = genai.Client(api_key=api_key)
        self._config = types.GenerateContentConfig(
            temperature=0.0,
            thinking_config=None if thinking else types.ThinkingConfig(thinking_budget=0),
        )
        self.model = model
        self.name = f"gemini/{model}"

    def _complete(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self.model, contents=prompt, config=self._config
        )
        return response.text or ""


class OllamaJudge(_BaseJudge):
    def __init__(self, client, model: str, num_ctx: int = 8192):
        self._client = client
        self.model = model
        self.num_ctx = num_ctx
        self.name = f"ollama/{model}"

    def _complete(self, prompt: str) -> str:
        response = self._client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.0, "seed": 0, "num_ctx": self.num_ctx},
            think=False,
        )
        return response.message.content or ""
