"""Command line interface: `facts-eval <command>`.

Typical workflow:
    facts-eval pull --all            # download models into the Ollama volume
    facts-eval probe --model qwen3:8b
    facts-eval run --model qwen3:8b  # resumable; Ctrl+C is safe
    facts-eval grade --model qwen3:8b
    facts-eval sample-manual         # 50 answers for hand grading
    facts-eval report
"""

from __future__ import annotations

import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from tenacity import retry, stop_after_attempt, wait_exponential

from . import metrics, storage
from .agent import SearchAgent, SearchBudget
from .config import get_model, load_experiment, load_models
from .dataset import load_dataset, sample_questions
from .manifest import installed_digest, write_manifest
from .search import SearchBudgetExceeded, make_backend

app = typer.Typer(add_completion=False, no_args_is_help=True)
log = logging.getLogger("facts_eval")

ModelOpt = Annotated[str, typer.Option("--model", "-m", help="Ollama tag from config/models.yaml")]


def _ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def _ollama_client():
    import ollama

    return ollama.Client(host=_ollama_host(), timeout=float(os.environ.get("OLLAMA_TIMEOUT", 600)))


def _env_int(name: str) -> int | None:
    value = os.environ.get(name, "").strip()
    return int(value) if value else None


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


@app.command()
def pull(
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    all_models: Annotated[bool, typer.Option("--all")] = False,
) -> None:
    """Download models into Ollama and verify them against the pinned digests."""
    specs = load_models() if all_models else [get_model(model)] if model else []
    if not specs:
        raise typer.BadParameter("Pass --model TAG or --all")
    client = _ollama_client()
    # The Ollama registry occasionally answers 5xx; retry, then move on to the next model.
    pull_with_retry = retry(
        stop=stop_after_attempt(5), wait=wait_exponential(multiplier=5, max=60), reraise=True
    )(client.pull)
    mismatches, failed = [], []
    for spec in specs:
        typer.echo(f"Pulling {spec.tag} ...")
        try:
            pull_with_retry(spec.tag)
        except Exception as e:
            typer.echo(f"  {spec.tag}: FAILED ({e})", err=True)
            failed.append(spec.tag)
            continue
        digest = installed_digest(client, spec.tag)
        status = "ok"
        if spec.digest and spec.digest != digest:
            status = f"DIGEST MISMATCH (expected {spec.digest})"
            mismatches.append(spec.tag)
        elif not spec.digest:
            status = "not pinned yet (run pin-models)"
        typer.echo(f"  {spec.tag}: {digest} {status}")
    if failed:
        typer.echo(f"Could not pull: {failed} (rerun to retry, finished models are kept)", err=True)
    if mismatches:
        typer.echo(f"Models differ from config/models.yaml: {mismatches}", err=True)
    if failed or mismatches:
        raise typer.Exit(1)


@app.command("pin-models")
def pin_models(
    path: Annotated[Path, typer.Option()] = Path("config/models.yaml"),
    write: Annotated[bool, typer.Option(help="Write digests into models.yaml")] = False,
) -> None:
    """Print (or write) the digests of installed models so other machines can verify them."""
    client = _ollama_client()
    text = path.read_text()
    for spec in load_models(path):
        digest = installed_digest(client, spec.tag)
        typer.echo(f"{spec.tag}: {digest or 'not installed'}")
        if write and digest:
            pattern = rf'(- tag: {re.escape(spec.tag)}\n(?:    .*\n)*?    digest: )"[^"]*"'
            text = re.sub(pattern, rf'\g<1>"{digest}"', text)
    if write:
        path.write_text(text)
        typer.echo(f"Updated {path}")


def _check_resume(manifest_path: Path, config_hash: str, force: bool) -> None:
    if not manifest_path.exists() or force:
        return
    previous = json.loads(manifest_path.read_text())
    hashes = {m["config_hash"] for m in previous}
    if hashes != {config_hash}:
        raise typer.BadParameter(
            f"{manifest_path} was produced with config hash(es) {sorted(hashes)}, current is "
            f"{config_hash}. Use a fresh --results-dir or --force to mix settings."
        )


@app.command()
def run(
    model: ModelOpt,
    limit: Annotated[int | None, typer.Option(help="Only the first N questions")] = None,
    sample: Annotated[
        int | None, typer.Option(help="Only N questions from a fixed random order (nested)")
    ] = None,
    sample_seed: Annotated[int, typer.Option(help="Seed of the random order")] = 0,
    search: Annotated[str | None, typer.Option(help="serper | tavily | brave | fake")] = None,
    max_search_calls: Annotated[int | None, typer.Option(help="Abort after N searches")] = None,
    results_dir: Annotated[Path, typer.Option()] = storage.RESULTS_DIR,
    force: Annotated[bool, typer.Option(help="Resume even if the config changed")] = False,
) -> None:
    """Answer every question with the search agent; resumable and safe to interrupt."""
    cfg = load_experiment()
    spec = get_model(model)
    backend_name = search or os.environ.get("SEARCH_BACKEND") or cfg.search_backend
    budget_limit = max_search_calls or _env_int("MAX_SEARCH_CALLS")

    if limit and sample:
        raise typer.BadParameter("Use either --limit or --sample, not both")
    df = load_dataset(cfg.dataset_path, cfg.dataset_sha256, cfg.dataset_rows)
    if limit:
        df = df.head(limit)
    if sample:
        df = sample_questions(df, sample, sample_seed)

    out_path = storage.answers_path(spec.tag, results_dir)
    manifest_path = storage.model_dir(spec.tag, results_dir) / "manifest.json"
    _check_resume(manifest_path, cfg.config_hash(), force)
    done = storage.done_ids(out_path)
    todo = df[~df["example_id"].isin(done)]
    typer.echo(f"{spec.tag}: {len(done)} done, {len(todo)} to go, search={backend_name}")
    if todo.empty:
        return

    client = _ollama_client()
    digest = installed_digest(client, spec.tag)
    if not digest:
        raise typer.BadParameter(
            f"{spec.tag} is not installed; run `facts-eval pull -m {spec.tag}`"
        )
    if spec.digest and spec.digest != digest:
        raise typer.BadParameter(f"{spec.tag} digest {digest} differs from pinned {spec.digest}")
    write_manifest(
        manifest_path,
        spec=spec,
        cfg=cfg,
        host=_ollama_host(),
        digest=digest,
        search_backend=backend_name,
        extra={
            "limit": limit,
            "sample": sample,
            "sample_seed": sample_seed if sample else None,
            "max_search_calls": budget_limit,
        },
    )

    budget = SearchBudget(budget_limit)
    agent = SearchAgent(
        client,
        spec.tag,
        make_backend(backend_name, cfg.num_results),
        max_hops=cfg.max_hops,
        options={"temperature": cfg.temperature, "seed": cfg.seed, "num_ctx": cfg.num_ctx},
        think=cfg.think,
        budget=budget,
    )
    try:
        for i, row in enumerate(todo.itertuples(index=False), start=1):
            trace = agent.run(row.problem)
            storage.append_jsonl(
                out_path,
                {
                    "example_id": row.example_id,
                    "model": spec.tag,
                    "search_backend": backend_name,
                    **trace.to_dict(),
                },
            )
            typer.echo(
                f"[{i}/{len(todo)}] {row.example_id} hops={trace.n_hops} "
                f"searches={trace.n_searches} {trace.stop_reason} ({trace.time_taken:.1f}s) "
                f"-> {trace.final_answer[:80]!r}"
            )
    except SearchBudgetExceeded as e:
        typer.echo(f"Stopped: {e}. The unfinished question was not saved; rerun to resume.")
        raise typer.Exit(2) from e
    typer.echo(f"Search calls this session: {budget.used}")


@app.command()
def probe(
    model: Annotated[list[str], typer.Option("--model", "-m")],
    n: Annotated[int, typer.Option(help="Number of questions")] = 3,
    search: Annotated[str | None, typer.Option(help="serper | tavily | brave | fake")] = None,
) -> None:
    """Check on a few questions whether models actually call the search tool.

    Results go to results/probe/ and are excluded from the evaluation.
    """
    cfg = load_experiment()
    df = load_dataset(cfg.dataset_path, cfg.dataset_sha256, cfg.dataset_rows).head(n)
    backend_name = search or os.environ.get("SEARCH_BACKEND") or cfg.search_backend
    client = _ollama_client()
    rows = []
    for tag in model:
        agent = SearchAgent(
            client,
            tag,
            make_backend(backend_name, cfg.num_results),
            max_hops=cfg.max_hops,
            options={"temperature": cfg.temperature, "seed": cfg.seed, "num_ctx": cfg.num_ctx},
            think=cfg.think,
        )
        for row in df.itertuples(index=False):
            trace = agent.run(row.problem)
            record = {"example_id": row.example_id, "model": tag, **trace.to_dict()}
            storage.append_jsonl(storage.RESULTS_DIR / "probe" / "probe.jsonl", record)
            rows.append(record)
    summary = (
        pd.DataFrame(rows)
        .groupby("model")
        .agg(
            questions=("example_id", "count"),
            used_search=("n_searches", lambda s: int((s > 0).sum())),
            mean_searches=("n_searches", "mean"),
            tool_errors=("tool_errors", lambda s: sum(len(x) for x in s)),
            llm_errors=("llm_error", lambda s: int(s.notna().sum())),
            mean_seconds=("time_taken", "mean"),
        )
    )
    typer.echo(summary.to_string())


def _make_judge(judge: str, judge_model: str | None):
    from .judge import GeminiJudge, OllamaJudge

    cfg = load_experiment()
    if judge == "gemini":
        return GeminiJudge(judge_model or cfg.judge_model, thinking=cfg.judge_thinking)
    if judge == "ollama":
        return OllamaJudge(_ollama_client(), judge_model or cfg.ollama_judge_model)
    raise typer.BadParameter(f"Unknown judge '{judge}'")


@app.command()
def grade(
    model: Annotated[list[str], typer.Option("--model", "-m")],
    judge: Annotated[str | None, typer.Option(help="gemini | ollama")] = None,
    judge_model: Annotated[str | None, typer.Option()] = None,
    second: Annotated[bool, typer.Option(help="Use second_judge_model from the config")] = False,
    results_dir: Annotated[Path, typer.Option()] = storage.RESULTS_DIR,
    retry_errors: Annotated[
        bool, typer.Option(help="Re-grade items whose judge call failed")
    ] = False,
    workers: Annotated[int, typer.Option(help="Parallel judge requests")] = 8,
) -> None:
    """Grade stored answers with the LLM judge (resumable, no search calls)."""
    cfg = load_experiment()
    if second:
        judge_model = cfg.second_judge_model
    judge_obj = _make_judge(judge or cfg.judge, judge_model)
    gold = load_dataset(cfg.dataset_path, cfg.dataset_sha256, cfg.dataset_rows).set_index(
        "example_id"
    )
    for tag in model:
        path = storage.grades_path(tag, judge_obj.name, results_dir)
        existing = list(storage.read_jsonl(path))
        if retry_errors:
            keep = [g for g in existing if not g.get("judge_error")]
            if len(keep) != len(existing):
                path.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in keep))
            existing = keep
        done = {g["example_id"] for g in existing}
        answers = [
            a
            for a in storage.read_jsonl(storage.answers_path(tag, results_dir))
            if a["example_id"] not in done
        ]
        typer.echo(f"{tag}: grading {len(answers)} answers with {judge_obj.name}")

        def grade_one(a: dict, tag: str = tag) -> dict:
            q = gold.loc[a["example_id"]]
            g = judge_obj.grade(q["problem"], q["gold answer"], a["final_answer"])
            return {
                "example_id": a["example_id"],
                "model": tag,
                "judge": judge_obj.name,
                "judge_thinking": cfg.judge_thinking,
                "grade": g.letter,
                "judge_raw": g.raw,
                "judge_error": g.error,
            }

        # Records are written from this thread only, as each grade finishes (resumable)
        errors = 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(grade_one, a) for a in answers]
            for i, future in enumerate(as_completed(futures), start=1):
                record = future.result()
                storage.append_jsonl(path, record)
                errors += bool(record["judge_error"])
                if i % 25 == 0 or i == len(futures):
                    typer.echo(f"  {i}/{len(futures)} graded, {errors} judge errors")


def _make_batch_backend(judge_model: str):
    from .batch import GeminiBatchBackend

    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        raise typer.BadParameter(
            "GOOGLE_API_KEY is required for the Gemini judge (set it in .env)."
        )
    return GeminiBatchBackend(judge_model, api_key)


@app.command("grade-batch")
def grade_batch(
    model: Annotated[list[str] | None, typer.Option("--model", "-m")] = None,
    all_models: Annotated[
        bool, typer.Option("--all", help="Every model with an answers.jsonl")
    ] = False,
    judge_model: Annotated[str | None, typer.Option(help="Gemini model")] = None,
    second: Annotated[bool, typer.Option(help="Use second_judge_model from the config")] = False,
    wait: Annotated[
        bool, typer.Option(help="Keep running until all grades are in (--no-wait: one step)")
    ] = True,
    poll_seconds: Annotated[int, typer.Option(help="Seconds between status checks")] = 120,
    max_enqueued_tokens: Annotated[
        int, typer.Option(help="Batch queue limit of your tier (Tier 1, 3.8 Flash: 3M)")
    ] = 2_700_000,
    results_dir: Annotated[Path, typer.Option()] = storage.RESULTS_DIR,
) -> None:
    """Grade stored answers with the Gemini Batch API (50% price, resumable).

    Same prompt and settings as `grade --judge gemini`, written to the same grades files.
    Safe to stop and rerun: job state lives in results/batches/<judge>/state.json.
    """
    from .batch import BatchGrader, gold_lookup

    cfg = load_experiment()
    judge_model = cfg.second_judge_model if second else (judge_model or cfg.judge_model)
    if all_models:
        tags = [
            json.loads(p.read_text().splitlines()[0])["model"]
            for p in sorted(results_dir.glob("*/answers.jsonl"))
            if p.parent.name != "probe" and p.stat().st_size > 0
        ]
    else:
        tags = list(model or [])
    if not tags:
        raise typer.BadParameter("Pass --model TAG (repeatable) or --all")
    df = load_dataset(cfg.dataset_path, cfg.dataset_sha256, cfg.dataset_rows)
    grader = BatchGrader(
        backend=_make_batch_backend(judge_model),
        judge_name=f"gemini/{judge_model}",
        thinking=cfg.judge_thinking,
        tags=tags,
        gold=gold_lookup(df[["example_id", "problem", "gold answer"]].itertuples(index=False)),
        results_dir=results_dir,
        max_enqueued_tokens=max_enqueued_tokens,
        echo=typer.echo,
    )
    typer.echo(f"Judge gemini/{judge_model} (batch) for {len(tags)} model(s): {', '.join(tags)}")
    grader.run(wait=wait, poll_seconds=poll_seconds)


def _load_graded(results_dir: Path, judge_name: str | None) -> pd.DataFrame:
    """All answers joined with their grades, one row per (model, example_id, judge)."""
    frames = []
    for answers_file in sorted(results_dir.glob("*/answers.jsonl")):
        answers = pd.DataFrame(storage.read_jsonl(answers_file))
        for grades_file in sorted(answers_file.parent.glob("grades.*.jsonl")):
            grades = pd.DataFrame(storage.read_jsonl(grades_file))
            if grades.empty or (judge_name and grades["judge"].iloc[0] != judge_name):
                continue
            frames.append(
                answers.merge(
                    grades[["example_id", "judge", "grade", "judge_error"]], on="example_id"
                )
            )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@app.command("sample-manual")
def sample_manual(
    n: Annotated[int, typer.Option()] = 50,
    seed: Annotated[int, typer.Option()] = 0,
    judge: Annotated[
        str | None, typer.Option(help="Judge name, e.g. gemini/gemini-2.0-flash")
    ] = None,
    out: Annotated[Path, typer.Option()] = storage.RESULTS_DIR / "manual" / "sample.csv",
    results_dir: Annotated[Path, typer.Option()] = storage.RESULTS_DIR,
) -> None:
    """Draw a seeded random sample of graded answers for manual grading.

    The judge's grade is left out of the CSV so the human grading is blind; fill in
    `human_grade` with A/B/C and run `report` to get the judge-human agreement.
    """
    cfg = load_experiment()
    graded = _load_graded(results_dir, judge)
    if graded.empty:
        raise typer.BadParameter("No graded answers found; run `grade` first.")
    if out.exists():
        raise typer.BadParameter(f"{out} exists; delete it to draw a new sample.")
    gold = load_dataset(cfg.dataset_path, cfg.dataset_sha256, cfg.dataset_rows)
    sample = graded.sample(n=min(n, len(graded)), random_state=seed).merge(gold, on="example_id")
    sample["human_grade"] = ""
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["example_id", "model", "judge", "problem", "gold answer", "final_answer", "human_grade"]
    sample[cols].to_csv(out, index=False)
    typer.echo(f"Wrote {len(sample)} items to {out}")


@app.command()
def report(
    judge: Annotated[
        str | None, typer.Option(help="Judge name, e.g. gemini/gemini-2.0-flash")
    ] = None,
    results_dir: Annotated[Path, typer.Option()] = storage.RESULTS_DIR,
    out: Annotated[Path, typer.Option()] = storage.RESULTS_DIR / "summary.csv",
) -> None:
    """Accuracy, hedging rate, attempted accuracy, F1 (± bootstrap CI) and tool-use stats."""
    graded = _load_graded(results_dir, judge)
    if graded.empty:
        raise typer.BadParameter("No graded answers found; run `grade` first.")
    specs = {s.tag: s for s in load_models()}
    rows = []
    for (tag, judge_name), g in graded.groupby(["model", "judge"]):
        spec = specs.get(tag)
        rows.append(
            {
                "model": tag,
                "family": spec.family if spec else "",
                "region": spec.region if spec else "",
                "size_class": spec.size_class if spec else "",
                "generation": spec.generation if spec else "",
                "judge": judge_name,
                **metrics.summarize(g["grade"]),
                "no_search_rate": float((g["n_searches"] == 0).mean()),
                "mean_searches": float(g["n_searches"].mean()),
                "tool_error_rate": float(g["tool_errors"].map(len).gt(0).mean()),
                "max_hops_rate": float((g["stop_reason"] == "max_hops").mean()),
                "llm_errors": int(g["llm_error"].notna().sum()),
                "judge_errors": int(g["judge_error"].notna().sum()),
                "total_searches": int(g["n_searches"].sum()),
            }
        )
    summary = pd.DataFrame(rows).sort_values(["family", "size_class", "generation"])
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    pct = ["accuracy", "accuracy_ci", "hedging_rate", "attempted_accuracy", "f1", "f1_ci"]
    shown = summary[
        [
            "model",
            "judge",
            "n",
            "correct",
            "incorrect",
            "not_attempted",
            *pct,
            "mean_searches",
            "no_search_rate",
        ]
    ].copy()
    shown[pct] = (shown[pct] * 100).round(1)
    typer.echo(shown.to_string(index=False))
    typer.echo(f"\nTotal search calls: {int(summary['total_searches'].sum())}  -> {out}")
    for r in summary[summary["judge_errors"] > 0].itertuples():
        typer.echo(
            f"WARNING: {r.judge_errors}/{r.n} grades of {r.model} by {r.judge} are judge errors "
            f"(counted as not attempted). Rerun `grade --retry-errors` before using these numbers.",
            err=True,
        )

    judges = sorted(graded["judge"].unique())
    for i, j1 in enumerate(judges):
        for j2 in judges[i + 1 :]:
            pair = graded[graded["judge"] == j1].merge(
                graded[graded["judge"] == j2], on=["model", "example_id"], suffixes=("_1", "_2")
            )
            if not pair.empty:
                kappa = metrics.cohens_kappa(pair["grade_1"], pair["grade_2"])
                agree = float((pair["grade_1"] == pair["grade_2"]).mean())
                typer.echo(
                    f"{j1} vs. {j2} on {len(pair)} items: agreement={agree:.1%}, "
                    f"Cohen's kappa={kappa:.3f}"
                )

    manual = results_dir / "manual" / "sample.csv"
    if manual.exists():
        m = pd.read_csv(manual, dtype=str, keep_default_na=False)
        m = m[m["human_grade"].str.strip().isin(["A", "B", "C"])]
        if not m.empty:
            joined = m.merge(
                graded[["example_id", "model", "judge", "grade"]],
                on=["example_id", "model", "judge"],
            )
            kappa = metrics.cohens_kappa(joined["grade"], joined["human_grade"].str.strip())
            agree = float((joined["grade"] == joined["human_grade"].str.strip()).mean())
            typer.echo(
                f"Judge vs. human on {len(joined)} items: agreement={agree:.1%}, "
                f"Cohen's kappa={kappa:.3f}"
            )


if __name__ == "__main__":
    app()
