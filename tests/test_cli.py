"""End-to-end test of run -> grade -> sample-manual -> report with fakes (no network)."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from facts_eval import cli
from facts_eval.judge import Grade

from .conftest import ScriptedClient, response, tool_call

ROOT = Path(__file__).resolve().parents[1]


class FakeJudge:
    name = "fake/judge"

    def grade(self, question, gold_answer, predicted_answer):
        return Grade("A" if gold_answer in predicted_answer else "B", raw="x")


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    csv = tmp_path / "data" / "d.csv"
    csv.write_text('example_id,problem,gold answer\na,"Q one?",Munich\nb,Q two?,489\n')
    exp = (ROOT / "config/experiment.yaml").read_text()
    exp = exp.replace("data/facts_open_filtered.csv", "data/d.csv")
    exp = exp.replace(
        "765d452820870649edf8a918c02ef0feb28296298802a9ded8e270948c47ae04",
        hashlib.sha256(csv.read_bytes()).hexdigest(),
    ).replace("dataset_rows: 890", "dataset_rows: 2")
    (tmp_path / "config/experiment.yaml").write_text(exp)
    (tmp_path / "config/models.yaml").write_text(
        "models:\n  - tag: m:1b\n    family: f\n    region: EU\n    params_b: 1\n"
        '    size_class: small\n    generation: old\n    digest: ""\n'
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MAX_SEARCH_CALLS", raising=False)
    monkeypatch.setattr(cli, "installed_digest", lambda client, tag: "sha-test")
    monkeypatch.setattr(cli, "_make_judge", lambda judge, model: FakeJudge())
    return tmp_path


def test_full_pipeline(workdir, monkeypatch):
    client = ScriptedClient(
        [
            response(tool_calls=[tool_call("q")]),
            response("Final Answer: Munich"),
            response("I don't know, maybe 12"),
        ]
    )
    monkeypatch.setattr(cli, "_ollama_client", lambda: client)
    runner = CliRunner()

    result = runner.invoke(cli.app, ["run", "-m", "m:1b", "--search", "fake"])
    assert result.exit_code == 0, result.output
    answers = [json.loads(x) for x in Path("results/m_1b/answers.jsonl").read_text().splitlines()]
    assert [a["final_answer"] for a in answers] == ["Munich", "I don't know, maybe 12"]
    manifest = json.loads(Path("results/m_1b/manifest.json").read_text())
    assert manifest[0]["installed_digest"] == "sha-test"

    # resuming does nothing and makes no LLM calls
    result = runner.invoke(cli.app, ["run", "-m", "m:1b", "--search", "fake"])
    assert result.exit_code == 0 and "0 to go" in result.output

    assert runner.invoke(cli.app, ["grade", "-m", "m:1b"]).exit_code == 0
    result = runner.invoke(cli.app, ["sample-manual", "--n", "2"])
    assert result.exit_code == 0, result.output
    sample = pd.read_csv("results/manual/sample.csv", dtype=str, keep_default_na=False)
    assert "grade" not in sample.columns  # blind
    sample["human_grade"] = ["A", "B"] if sample.loc[0, "example_id"] == "a" else ["B", "A"]
    sample.to_csv("results/manual/sample.csv", index=False)

    result = runner.invoke(cli.app, ["report"])
    assert result.exit_code == 0, result.output
    summary = pd.read_csv("results/summary.csv")
    assert summary.loc[0, "accuracy"] == 0.5
    assert summary.loc[0, "total_searches"] == 1
    assert "kappa=1.000" in result.output


def test_budget_exit_code(workdir, monkeypatch):
    client = ScriptedClient([response(tool_calls=[tool_call("q1"), tool_call("q2")])])
    monkeypatch.setattr(cli, "_ollama_client", lambda: client)
    result = CliRunner().invoke(
        cli.app, ["run", "-m", "m:1b", "--search", "fake", "--max-search-calls", "1"]
    )
    assert result.exit_code == 2
    assert not Path("results/m_1b/answers.jsonl").exists()


def test_resume_refuses_changed_config(workdir, monkeypatch):
    monkeypatch.setattr(cli, "_ollama_client", lambda: ScriptedClient([response("x")] * 2))
    runner = CliRunner()
    assert (
        runner.invoke(cli.app, ["run", "-m", "m:1b", "--search", "fake", "--limit", "1"]).exit_code
        == 0
    )
    cfg = Path("config/experiment.yaml")
    cfg.write_text(cfg.read_text().replace("num_ctx: 32768", "num_ctx: 4096"))
    result = runner.invoke(cli.app, ["run", "-m", "m:1b", "--search", "fake"])
    assert result.exit_code != 0


def test_pin_models_writes_digest(workdir, monkeypatch):
    monkeypatch.setattr(cli, "_ollama_client", lambda: None)
    result = CliRunner().invoke(cli.app, ["pin-models", "--write"])
    assert result.exit_code == 0, result.output
    assert 'digest: "sha-test"' in Path("config/models.yaml").read_text()


def test_sample_then_full_run_answers_each_question_once(workdir, monkeypatch):
    monkeypatch.setattr(cli, "_ollama_client", lambda: ScriptedClient([response("x")] * 2))
    runner = CliRunner()
    args = ["run", "-m", "m:1b", "--search", "fake"]
    assert runner.invoke(cli.app, [*args, "--sample", "1"]).exit_code == 0
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0 and "1 done, 1 to go" in result.output
    lines = Path("results/m_1b/answers.jsonl").read_text().splitlines()
    ids = [json.loads(x)["example_id"] for x in lines]
    assert sorted(ids) == ["a", "b"]
