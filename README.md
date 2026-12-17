# FACTS Search V2 on open-weight models

Code for the student research project *"Trustworthiness of Open-Weight Large Language Models: An
Evaluation on the FACTS Search V2 Benchmark"* (Benjamin Götz, THA, WS 2026/27).

The [FACTS Search V2](https://www.kaggle.com/benchmarks/google/facts-search) leaderboard
lists almost only proprietary models. This repo runs the **public set (890 questions)** against
locally deployable open-weight models (≤ 16B) served by [Ollama](https://ollama.com), following
the official starter notebook as closely as possible, and reports accuracy, hedging rate,
attempted accuracy and F1 as in Cheng et al. (2025).

Research questions (revised 2026-12-01, see decision D8 in the research log):
- **RQ1** How accurately do locally deployable open-weight LLMs (≤ 16B) answer the public set
  of FACTS Search V2, and how large is the gap to the proprietary models reported by Cheng et al.
  (2025) and on the Kaggle leaderboard?
- **RQ2** Does model size influence factual accuracy within the open-weight models?
  *H1: middle-sized models (8–16B) answer more questions correctly than small models (≤ 8B).*
- **RQ3** Have newer open-weight models improved over older models of the same family and size?
  *H2: newer models achieve a higher accuracy than their older counterparts.*
- **Additional observation (tool use):** how often do open-weight models skip the search tool or
  use it only once, and how does that relate to their accuracy?

The exposé's original regional comparison (US / EU / China) was dropped: two models never used
the search tool and there is no same-family US pair under 16B. How the study changed since the
exposé (decisions, deviations, limitations, interim findings) is documented in
[`docs/research-log.md`](docs/research-log.md).

Everything runs in Docker so it can be recreated on another machine and audited by others.
If you find a mistake, please open an issue.

## Quick start

Requirements: Docker with Compose v2, an NVIDIA GPU (≥ 12 GB VRAM for 14B models) and the
NVIDIA Container Toolkit. See [Host setup](#host-setup) if `docker info` shows no `nvidia` runtime.

```bash
cp .env.example .env              # add SERPER_API_KEY (or TAVILY_API_KEY) and GOOGLE_API_KEY
# get the dataset (not redistributed here), see "Dataset" below
make pull                         # build runner, start Ollama, download all models
make test                         # unit tests inside the container (offline)
make smoke                        # 3 questions, fake search backend: costs nothing
```

Then, per model:

```bash
docker compose --profile run run --rm runner probe -m qwen3:8b -m llama3.1:8b   # do tool calls work?
docker compose --profile run run --rm runner run   -m qwen3:8b                  # resumable
docker compose --profile run run --rm runner run   -m qwen3:8b --sample 150     # fixed random subset first
docker compose --profile run run --rm runner grade -m qwen3:8b                  # main judge
docker compose --profile run run --rm runner grade-batch --all                  # main judge, Batch API (half price)
docker compose --profile run run --rm runner grade -m qwen3:8b --judge ollama   # local judge (qwen3:14b)
docker compose --profile run run --rm runner grade -m qwen3:8b --second         # second judge
docker compose --profile run run --rm runner sample-manual                      # 50 for hand grading
docker compose --profile run run --rm runner report                             # results/summary.csv
```

Tip: `alias fe='docker compose --profile run run --rm runner'`.

## How it works

```
 question ──► SearchAgent (src/facts_eval/agent.py) ──► Ollama /api/chat  (model under test)
                 ▲          │ tool call brave_search(query)   (tool name kept from the notebook)
                 └──────────┘──► SearchBackend: Serper (default) | Tavily | Brave | Fake
 final answer ──► results/<model>/answers.jsonl
              ──► Judge (Gemini or Ollama) ──► results/<model>/grades.<judge>.jsonl
              ──► report ──► results/summary.csv
```

| Service      | Purpose | Notes |
|--------------|---------|-------|
| `ollama`     | serves the models on the GPU | image pinned by digest, models in volume `ollama-models`, port only on `127.0.0.1` |
| `runner`     | the `facts-eval` CLI | non-root, read-only root fs, all capabilities dropped, `no-new-privileges` |
| `model-init` | pulls all models from `config/models.yaml`, verifies digests | profile `setup` |
| `jupyter`    | analysis notebooks | profile `analysis`, `127.0.0.1:8888`, results mounted read-only |

**Using an Ollama that runs on the host** (e.g. a machine where the GPU container does not work):
set `OLLAMA_HOST=http://host.docker.internal:11434` in `.env` and add `--no-deps` to the
`docker compose run` commands. Ollama on the host must listen on an address reachable from
containers (`OLLAMA_HOST=0.0.0.0` in its service config).

## Fidelity to the official benchmark

Copied **verbatim** from the official starter notebook
([`notebooks/reference/`](notebooks/reference/facts-search-on-implementation.ipynb)):
the system prompt, the grader prompt (`src/facts_eval/prompts.py`), the tool schema
(`brave_search`), `MAX_HOPS = 7`, `seed = 0`, 5 results per query, the result formatting,
the `Final Answer:` extraction, the forced final answer after the last hop, and the F1 definition.

Deliberate differences, all in `config/experiment.yaml`:

| Aspect | Official notebook | Here | Why |
|---|---|---|---|
| Model access | `kaggle_benchmarks` | Ollama native chat API | local open-weight models |
| `temperature` | provider default | `0.0` for all models | identical settings, reproducibility |
| `num_ctx` | n/a | `32768` for all models | Ollama's default context would silently truncate search results |
| Thinking | provider default | off for all models | only Qwen3 can think; same conditions for old and new models |
| Judge | Gemini 2.0 Flash | Gemini 3.5 Flash, plus Gemini 3.8 Flash as second judge; temp 0, thinking off | 2.0 and 2.5 Flash are no longer available to new API users; two judges show how much the judge matters |
| Judge errors | silently graded "C" | still "C", but `judge_error` recorded; `grade --retry-errors` | errors must not look like hedging |
| Bootstrap CI | `random.seed(0)` (does **not** seed `DataFrame.sample`) | seeded `numpy` generator | reproducible CIs |
| Search | Brave | Serper (Google results) by default; Tavily and Brave selectable | no Brave access for this project; see [Search backends](#search-backends) |

## Grading with the Gemini Batch API

`grade-batch` grades the stored answers through the
[Gemini Batch API](https://ai.google.dev/gemini-api/docs/batch-api) at half the normal price.
It sends exactly the same request as `grade` (verbatim grader prompt, temperature 0, thinking
off, no tools: the judge only compares an answer with the gold answer, so no Search grounding)
and writes to the same `grades.gemini_<model>.jsonl` files, so `report` cannot tell the two apart.
Needs a paid (Tier 1) `GOOGLE_API_KEY`.

```bash
fe grade-batch --all                    # all 9 models with the main judge, runs until done
fe grade-batch --all --second           # same with the second judge
fe grade-batch --all --no-wait          # one step: collect finished jobs, submit, exit
fe report --judge gemini/gemini-3.5-flash --out results/summary.gemini_gemini-3.5-flash.csv
```

- **Queue limit.** Tier 1 allows 3M queued tokens per model across all active jobs (Dec 2026).
  The full set (9 × 890 answers) is about 13M input tokens, so the command splits it into jobs of
  at most `--max-enqueued-tokens` (default 2.7M, measured with `countTokens` plus 10% margin) and
  submits the next job when one finishes: about 6 jobs in sequence.
- **Resumable.** Job names and their answers are kept in `results/batches/<judge>/state.json`.
  Stopping the command does not stop the jobs on Google's side; rerunning it picks them up.
  The request files next to it contain the dataset and are git-ignored.
- **Errors.** Failed requests are recorded as `judge_error` (grade "C", like `grade`) and
  resubmitted up to 3 times. If every request of a new job fails, the command stops and prints the
  first error instead of retrying.
- **Cost.** About 12M input tokens per judge (measured 2026-12-17) and one output token per
  grade: about $5 with Gemini 3.8 Flash batch prices of Dec 2026 ($0.375 per 1M input tokens;
  prices double from 2027). 3.8 Flash also bills ~100 thinking tokens per grade, because it
  ignores `thinking_budget: 0` in batch mode.
- **Prepaid credits.** If the AI Studio credits run out, submitting fails with
  `402 RESOURCE_EXHAUSTED` and the command stops; top up and rerun it to continue.
- **Switching.** `grade` and `grade-batch` skip answers that already have a valid grade from the
  same judge, so you can switch between them at any time (stop `grade-batch` first and let its
  active jobs finish or expire, otherwise both may grade the same answers).

## Search backends

The model always sees the same tool (`brave_search`, notebook schema) and the same result
format (title, URL, description, extra snippets; 5 results per query). Only the provider
behind the tool changes, selected with `SEARCH_BACKEND` in `.env` or `--search`:

| Backend | What it returns | Mapped to notebook format | Cost (Nov 2026) |
|---|---|---|---|
| `serper` (default) | Google organic results | `snippet` → description, no extra snippets; answer box / knowledge graph dropped | 2,500 free queries, then about $1 per 1k |
| `tavily` | LLM-oriented results, `include_answer=false` | `content` → description | 1,000 free credits/month; free student plan (4 months × 4,000 credits) |
| `brave` | Brave web results (leaderboard setup) | unchanged notebook code | Brave plans |
| `fake` | offline placeholder | – | free |

Serper is the default because it is the closest to Brave: a plain ranked web search from a
general index, with no AI-generated answer and no LLM-oriented re-ranking. Tavily gives
longer excerpts per result and re-ranks for LLMs, which moves it further from the leaderboard
setup. Its terms also restrict disclosing "performance information or analysis relating to
the Services"; check with Tavily before publishing results obtained with it. With every
backend, scores are comparable between the open-weight models evaluated here, but only
approximately to the leaderboard, which used Brave.

## Data handling

Several providers restrict storing their results. The runner therefore **never writes
search results to disk**, whatever the backend. Per question it stores only: the final answer, the search *queries*
per hop, the number of results, error flags, token counts and timing. Search results exist only
in memory while the agent runs.

`MAX_SEARCH_CALLS` in `.env` caps the number of search calls per `run` invocation. A full run
needs roughly 890 questions × 3–5 searches ≈ 3–4.5k calls per model; `report` prints the
actual total.

## Dataset

The public set is not redistributed in this repo. Download `facts_open_filtered.csv` from
Kaggle ([deepmind/facts-search-public](https://www.kaggle.com/datasets/deepmind/facts-search-public))
into `data/`. The loader checks the SHA256 (`config/experiment.yaml`) and that there are
exactly 890 questions. Note that some questions contain line breaks, so the file has more
lines than rows.

## Reproducibility

- Docker images pinned by digest; Python dependencies locked in `uv.lock`.
- Model weights: `make pin` writes the digest of each installed model into
  `config/models.yaml`; `pull` and `run` refuse to use a model whose digest differs.
- Every `run` appends to `results/<model>/manifest.json`: git commit, Ollama version, model
  digest, all settings and a config hash. A resumed run refuses to continue if the settings
  changed (`--force` overrides).
- Runs are resumable: already answered `example_id`s are skipped. A question interrupted by the
  search budget is not saved and is redone on the next run.
- Thinking mode is off for every model (`think: false` in `config/experiment.yaml`). Only Qwen3
  can think; turning it off keeps the comparison with the older models fair.

## Model selection

The models live in `config/models.yaml`: 9 open-weight models (Ollama Q4 builds, digests pinned),
small (≤ 8B) and middle-sized (8–16B), with old/new pairs from the same family where possible.

| Family | Small (≤ 8B) old → new | Middle (8–16B) old → new |
|---|---|---|
| Qwen | `qwen2.5:7b` → `qwen3:8b` | `qwen2.5:14b` → `qwen3:14b` |
| Mistral | `ministral-3:8b` (new only) | `mistral-nemo:12b` → `ministral-3:14b` |
| Llama / Granite | `llama3.1:8b`, `granite4:tiny-h` (different families) | – |

Same-family pairs for RQ3: Qwen small, Qwen middle, Mistral middle. The unpaired models
(`ministral-3:8b`, `llama3.1:8b`, `granite4:tiny-h`) count for RQ1 and RQ2 only.

`mistral:7b` and `granite3.3:8b` were **dropped** after the tool-use probe (2026-12-01): both
declare tool support in Ollama but never called the search tool in 3 questions and answered from
memory. They stay in `models.yaml` under `excluded` for documentation and are not run.

Run `probe` before spending search budget on a new model: declared tool support does not mean
the model actually searches, and a model that skips the tool would measure tool use rather than
factuality. `report` therefore also shows `no_search_rate` and `tool_error_rate`, which feed the
tool-use observation.

## Host setup

Arch / CachyOS:

```bash
sudo systemctl enable --now docker
paru -S nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --gpus all ubuntu nvidia-smi          # must show the GPU
```

Ubuntu/Debian: install `nvidia-container-toolkit` from NVIDIA's apt repository, then the same
`nvidia-ctk` step. Stop any host Ollama (`systemctl stop ollama`) if port 11434 clashes, or set
`OLLAMA_PORT` in `.env`.

## Development without Docker

```bash
uv sync --group dev
uv run pytest
OLLAMA_HOST=http://localhost:11434 uv run facts-eval run -m qwen2.5:7b --limit 3 --search fake
```

## Repository layout

```
compose.yaml, docker/runner.Dockerfile, Makefile   environment
config/experiment.yaml                             all run settings (hashed into manifests)
config/models.yaml                                 candidate models + pinned digests
src/facts_eval/                                    agent, search backends, judge, metrics, CLI
tests/                                             offline unit tests (fake LLM + fake search)
notebooks/reference/                               official starter notebook, unchanged
results/                                           answers, grades, manifests, summary
```

## Limitations

1. The search backend differs from the leaderboard (Brave), which limits comparability with the
   proprietary models (RQ1); Google results via Serper have shorter snippets than Brave's.
2. The official judge (Gemini 2.0 Flash) is no longer available; Gemini 3.5 Flash judges instead,
   checked against a second judge (Gemini 3.8 Flash) and 50 manually graded answers.
3. Cheng et al. (2025) average public and private sets; this study uses only the public set.
   Public-set-only proprietary scores come from the Kaggle leaderboard.
4. Thinking is off and Ollama builds are quantised (usually Q4_K_M): the open models are not
   evaluated at their strongest configuration.
5. Some models skip or barely use search; their scores then partly reflect tool use, not
   knowledge (reported via `no_search_rate` and mean searches per question).
6. Newer models may have seen the public set during training (contamination).
7. The search index changes over time; runs at different dates see different results.

The full list, with mitigations, is in Section 7 of the [research log](docs/research-log.md).

## License

Code: MIT (see `LICENSE`). The FACTS dataset, the prompts taken from the official starter
notebook and the benchmark itself remain under their original terms.
