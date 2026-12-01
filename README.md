# FACTS Search V2 on open-weight models

Code for the student research project *"Trustworthiness of Open-Weight Large Language Models: An
Evaluation on the FACTS Search V2 Benchmark"* (Benjamin Götz, THA, WS 2026/27).

The [FACTS Search V2](https://www.kaggle.com/benchmarks/google/facts-search) leaderboard
lists almost only proprietary models. This repo runs the **public set (890 questions)** against
open-weight models served locally by [Ollama](https://ollama.com), following the official
starter notebook as closely as possible, and reports accuracy, hedging rate, attempted accuracy
and F1 as in Cheng et al. (2025).

Research questions:
- **RQ1** How accurately do open-weight LLMs answer the public set, compared to the proprietary models?
- **RQ2** Does model size influence factual accuracy? (small ≤ 8B vs. middle 8–16B)
- **RQ3** Have newer open-weight models improved over older models of the same family and size?

How the study changed since the exposé (decisions, deviations, limitations, interim findings) is
documented in [`docs/research-log.md`](docs/research-log.md).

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
docker compose --profile run run --rm runner grade -m qwen3:8b                  # main judge
docker compose --profile run run --rm runner grade -m qwen3:8b --second         # second judge
docker compose --profile run run --rm runner sample-manual                      # 50 for hand grading
docker compose --profile run run --rm runner report                             # results/summary.csv
```

Tip: `alias fe='docker compose --profile run run --rm runner'`.

## How it works

```
 question ──► SearchAgent (src/facts_eval/agent.py) ──► Ollama /api/chat  (model under test)
                 ▲          │ tool call brave_search(query)
                 └──────────┘──► SearchBackend: Serper | Tavily | Brave | Fake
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
| Judge | Gemini 2.0 Flash | Gemini 3.8 Flash, plus Gemini 3.5 Flash as second judge; temp 0, thinking off | 2.0 and 2.5 Flash are no longer available to new API users; two judges show how much the judge matters |
| Judge errors | silently graded "C" | still "C", but `judge_error` recorded; `grade --retry-errors` | errors must not look like hedging |
| Bootstrap CI | `random.seed(0)` (does **not** seed `DataFrame.sample`) | seeded `numpy` generator | reproducible CIs |
| Search | Brave | Serper (Google results) by default; Tavily and Brave selectable | no Brave access for this project; see [Search backends](#search-backends) |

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

Candidates live in `config/models.yaml`: pairs of an old and a new model from the same family,
from the US, EU and China, small (≤ 8B) and middle-sized (8–16B). All must support tool calling.
Run `probe` before spending search budget: older small models often fail to call the tool
(e.g. `llama3.2:3b` hallucinated tool calls in an earlier project), which would measure tool
use rather than factuality. `report` therefore also shows `no_search_rate` and `tool_error_rate`.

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
   proprietary models; Google results via Serper have shorter snippets than Brave's.
2. Older small models may fail at tool calling; scores then reflect tool use, not knowledge.
3. Newer models may have seen the public set during training (contamination).
4. Quantised Ollama builds (usually Q4_K_M) can score differently than the original weights.
5. The search index changes over time; runs at different dates see different results.

## License

Code: MIT (see `LICENSE`). The FACTS dataset, the prompts taken from the official starter
notebook and the benchmark itself remain under their original terms.
