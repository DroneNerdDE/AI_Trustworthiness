# Research log: FACTS Search V2 on open-weight models

Running record of how the experiment changed since the exposé, why, and what that means for
the presentation and the final paper. Newest decisions are added to the decision log; the
other sections always describe the current state.

Exposé: *Trustworthiness of Open-Weight Large Language Models: An Evaluation on the FACTS
Search V2 Benchmark* (Nov 2026). Code state: see `git log`; every result file records the
commit it was produced with (`results/<model>/manifest.json`).

---

## 1. Research goal

**Original (exposé):** compare six open-weight models as three old/new pairs from the US, EU and
China, in two size classes, on the public set of FACTS Search V2.

**Revised (2026-12-01):** the regional design cannot be kept (see decision D7): one US model and
one EU model never use the search tool, and there is no same-family US pair under 16B.
The focus moves to **open-weight vs. proprietary models**; size and generation remain as
secondary questions within the open-weight models.

Proposed research questions (to be finalised):

- **RQ1** How accurately do locally deployable open-weight LLMs (≤ 16B) answer the public set
  of FACTS Search V2, and how large is the gap to the proprietary models reported by Cheng et al.
  (2025) and on the Kaggle leaderboard?
- **RQ2** Does model size influence factual accuracy within the open-weight models?
  *H1: middle-sized models (8–16B) answer more questions correctly than small models (≤ 8B).*
- **RQ3** Have newer open-weight models improved over older models of the same family and size?
  *H2: newer models achieve a higher accuracy than their older counterparts.*
- Additional observation (tool use): how often do open-weight models skip the search tool or
  use it only once, and how does that relate to their accuracy?

---

## 2. Decision log

| ID | Date | Decision | Reason | Consequence for the paper |
|---|---|---|---|---|
| D1 | 2026-11-29 | Run everything in Docker (Ollama + runner), pin images, Python dependencies and model digests | Reproducible on workstation and laptop; others can audit the code | Methods: describe environment; repo is the artefact |
| D2 | 2026-11-29 | Port the official Kaggle starter notebook instead of using `kaggle_benchmarks` | Kaggle harness cannot call local models | Prompts, tool schema, hop limit, result format kept verbatim |
| D3 | 2026-11-29 | Never store search results, only queries and counts | Provider terms (Brave, others) forbid storing API data | Search results cannot be published or re-analysed |
| D4 | 2026-11-29 | `temperature = 0`, `seed = 0`, `num_ctx = 32768` for all models | Identical settings; Ollama's default context would truncate search results | Methods |
| D5 | 2026-11-29 | Judge `gemini-3.8-flash`, second judge `gemini-3.5-flash`, thinking off | `gemini-2.0-flash` (official judge), `gemini-2.5-flash` and `-lite` are no longer available to new API users (404) | Limitation; report agreement between the two judges and with 50 manually graded answers |
| D6 | 2026-11-30 | Search via **Serper** (Google organic results) instead of Brave; Tavily kept as alternative; Crawleo removed | Brave support declined the use of their API for this evaluation; Crawleo appears to be out of service (website 404) | Main limitation for RQ1: different search engine than the leaderboard |
| D7 | 2026-12-01 | Drop `mistral:7b` and `granite3.3:8b` | Tool-use probe: 0/3 questions with a search call, answered from memory (wrong) | Fewer models; regional comparison no longer possible |
| D8 | 2026-12-01 | Change focus from regions to open-weight vs. proprietary | Consequence of D7 and no same-family US pair ≤ 16B | Revised RQs (Section 1) |
| D9 | 2026-12-01 | Thinking mode **off** for all models (`think: false`) | Only Qwen3 can think; older models cannot. Thinking also made Qwen3 3–40× slower | Same conditions for all models; Qwen3 is not evaluated at its strongest setting |
| D10 | 2026-12-06 | First run of the 5 small models on a **random sample of 150 questions** (`--sample 150`, seed 0); the remaining 740 are added later | 2,437 Serper credits left, a full run of the small models needs ~6,800 searches; interim results needed for the presentation | Samples are nested (first N of a fixed random order) and every question is answered only once per model; the two batches run at different dates (limitation 9) |
| D11 | 2026-12-06 | **Interim judge: local `qwen3:14b`** via Ollama (thinking off); the Gemini judges grade the same answers later | Gemini free tier fails with 503; paid route not set up yet | Interim accuracies are preliminary and must be labelled with the judge; final numbers come from Gemini; report shows the agreement between judges |
| D12 | 2026-12-10 | Bought a 50,000-credit Serper package; the full-set completion may use at most **9,900 searches (≈ 20% of the package)** | Keep most of the package for later runs | Shared cap across all models (`scripts/run_remaining.sh <budget>`); the last model in the order may stay incomplete |
| D13 | 2026-12-17 | Final grading of all 9 × 890 answers by **both Gemini judges through the Batch API** (`grade-batch`, paid Tier 1 key, AI Studio prepaid credits) | 50% of the normal price; the 503 overload of 2026-12-01 no longer occurs (single calls 1.3–1.7 s) | Same prompt and settings as `grade`; `batch_job` recorded per grade; interim `qwen3:14b` grades are kept for judge agreement |
| D14 | 2026-12-17 | **Main judge switched to `gemini-3.5-flash`**; `gemini-3.8-flash` becomes the second judge (supersedes the order in D5) | 3.8 Flash ignores `thinking_budget: 0` in batch mode (82.8% of grades with thinking); 3.5 Flash really grades without thinking, like the official non-thinking Gemini 2.0 Flash. Both judges agree on 96.5% (κ 0.938), accuracies differ by ≤ 0.3 pp | Main results use 3.5 Flash; 3.8 Flash reported as robustness check; closes O8 |

---

## 3. Current experimental setup

### Models (9, all via Ollama, Q4 builds, digests pinned in `config/models.yaml`)

| Family | Small (≤ 8B) old → new | Middle (8–16B) old → new |
|---|---|---|
| Qwen (Alibaba, CN) | `qwen2.5:7b` → `qwen3:8b` | `qwen2.5:14b` → `qwen3:14b` |
| Mistral (EU) | – (`mistral:7b` dropped) → `ministral-3:8b` | `mistral-nemo:12b` → `ministral-3:14b` |
| Llama / Granite (US) | `llama3.1:8b`, `granite4:tiny-h` (different families) | – |

Same-family old/new pairs for RQ3: Qwen small, Qwen middle, Mistral middle.
Unpaired models (RQ1 and RQ2 only): `ministral-3:8b`, `llama3.1:8b`, `granite4:tiny-h`.

### Agent and data

| Setting | Value | Source |
|---|---|---|
| Questions | 890 (public set, SHA256-checked) | Kaggle `deepmind/facts-search-public` |
| System prompt, grader prompt, tool schema | verbatim | official starter notebook |
| Max hops | 7 | starter notebook (not specified in the paper) |
| Results per query | 5 | starter notebook (not specified in the paper) |
| Search | Serper, Google organic results only (no answer box / knowledge graph) | D6 |
| Generation | temperature 0, seed 0, `num_ctx` 32768, thinking off | D4, D9 |
| Judge | `gemini-3.5-flash` (main), `gemini-3.8-flash` (second), temperature 0, thinking off (`thinking_budget: 0`; ignored by 3.8 Flash in batch mode, see limitation 11), Gemini Batch API | D5, D13, D14 |
| Metrics | accuracy, hedging rate, attempted accuracy, F1, bootstrap 95% CI (seeded) | Cheng et al. (2025), notebook |

---

## 4. Deviations from the official FACTS Search setup

| Aspect | Official (leaderboard) | This study | Effect |
|---|---|---|---|
| Models | proprietary APIs | open-weight, ≤ 16B, quantised (Q4) | quantisation may lower scores slightly |
| Search engine | Brave Search API | Serper (Google results) | different index and ranking; Google snippets are shorter than Brave's description + extra snippets |
| Judge | Gemini 2.0 Flash | Gemini 3.5 Flash (+ 3.8 Flash) | different judge; quantified via judge agreement and manual grading |
| Temperature | provider default | 0 | more deterministic |
| Thinking | provider default (reasoning models think) | off | open models not at their strongest setting |
| Evaluation date | 2025 (paper), 2026 (Kaggle) | Dec 2026 | web content changes over time |
| Bootstrap CI | `random.seed(0)`, which does not seed `DataFrame.sample` (bug) | seeded numpy generator | reproducible CIs |
| Agent loop limit | paper: **no limit stated** (no max. of hops, turns, tool calls or searches; "hops" in Section 5 describes question design). Starter notebook: `MAX_HOPS = 7` | `max_hops: 7`, ported from the notebook | none; note: one hop = one model turn, which may contain several tool calls, each a separate search, so **searches per question are not capped** (full set: `ministral-3:14b` up to 29 searches for one question, 60 of 890 answers with > 7 searches, 42 stopped at 7 hops; `ministral-3:8b` 15 / 13; all other models ≤ 7 searches except `qwen2.5:14b` with 5 answers). After the 7th hop the model must answer without tools |

---

## 5. Findings so far

### Tool-use probe (2026-12-01, first 3 questions, Serper, thinking still **on** for Qwen3)

| Model | Questions with a search | Mean searches | Seconds / question | Correct (by eye, of 3) |
|---|---|---|---|---|
| qwen2.5:7b | 3/3 | 1.0 | 3 | 1 |
| qwen3:8b | 3/3 | 2.3 | 47 | 1 |
| qwen2.5:14b | 3/3 | 4.0 | 29 | 2 |
| qwen3:14b | 3/3 | 1.7 | 146 | 1 |
| mistral:7b | 0/3 | 0 | 2 | 0 |
| ministral-3:8b | 3/3 | 3.0 | 9 | 1 |
| mistral-nemo:12b | 3/3 | 1.3 | 12 | 1 |
| ministral-3:14b | 3/3 | 4.0 | 21 | 1 |
| llama3.1:8b | 3/3 | 1.0 | 4 | 0 |
| granite3.3:8b | 0/3 | 0 | 3 | 0 |
| granite4:tiny-h | 1/3 | 0.3 | 4 | 1 |

Observations worth presenting:
- Declared tool support ≠ actual tool use: `mistral:7b` and `granite3.3:8b` list `tools` as an
  Ollama capability but never called the search tool, and then hallucinated (e.g. population
  1,247 instead of 489; wrong founder).
- `llama3.1:8b` always stops after one search, then answers wrongly: shallow multi-hop behaviour.
- Newer and larger models search more (Ministral 3, Qwen2.5 14B: 3–4 searches per question).
- No malformed tool calls in any model: the Ollama tool-calling path itself is reliable.
- Probe answers are not part of the evaluation (3 questions, not graded by the judge).

### Search API test (2026-12-01, Serper, `qwen2.5:7b`, 5 questions)

Every search returned 4–5 results, no search errors. Search usage so far: **63 Serper requests**
(7 test + 56 probe; plus 1,012 for the interim run on 2026-12-06) and 5 Brave requests on 2026-11-29 (before Brave declined; not used).

### Judge availability (2026-12-01)

All 5 grades by `gemini-3.8-flash` failed with `503 UNAVAILABLE` ("high demand") after 8 retries
each; `gemini-3.5-flash` had not returned a grade after several minutes either. On 2026-11-29
single test calls took 15–26 s (3.5 / 3.6 Flash) and 196–237 s (3.8 Flash). Failed grades are
recorded as `judge_error` and can be repeated with `grade --retry-errors`. See open issue O1.

### Gemini grading through the Batch API (2026-12-17)

**Availability.** Before submitting, one synchronous test grade per judge (thinking off) worked
at once: `gemini-3.8-flash` 1.7 s, `gemini-3.5-flash` 1.3 s, no 503. The overload of 2026-12-01
is gone; the paid key also accepts Batch API jobs.

**Run.** `grade-batch --all` (main) and `grade-batch --all --second` started in parallel at
16:52 UTC. The Tier 1 queue limit (3M enqueued tokens per model) splits each judge's 8,010
requests into 5 jobs of ~1,600 requests (~2.42M input tokens each, measured). Jobs finished in
minutes rather than the promised 24 h; 3.5 Flash had 4 of 5 jobs collected after ~30 min.
**Both judges completed on 2026-12-17:** 890 / 890 grades for each of the 9 models, 0 judge
errors, 0 duplicates, 0 resubmissions. Usage per judge: 11,985,107 input tokens in 5 jobs;
output 8,010 tokens (3.5 Flash, exactly one per grade) vs. 802,068 (3.8 Flash, incl. thinking).

**Problem 1: prepaid credits depleted.** After 3 jobs of `gemini-3.8-flash` (then the main judge; 4,844 / 8,010 grades),
submitting job 4 failed with `402 RESOURCE_EXHAUSTED` ("Your prepayment credits are depleted").
The command stopped; collected grades and the job state (`results/batches/<judge>/state.json`)
were intact. The `gemini-3.5-flash` run's last job had already been submitted and kept running. After the
credits were topped up, `grade-batch --all` resumed at 17:33 UTC with job 4 and only the
3,166 missing answers; nothing was graded twice. Lesson: top up before a run; the cost
estimate in the README (~13M input tokens per judge) was confirmed (~2.42M per 1,600 grades).

**Problem 2: `gemini-3.8-flash` thinks although thinking is off.** Requests set
`thinking_budget: 0` (as in `grade`). Over all 5 batch result files, **6,635 of 8,010 responses
(82.8%)** report `thoughtsTokenCount` > 0 (mean 120 tokens when thinking, max 2,202; 99 over all
grades); only 1,375 have none. `gemini-3.5-flash` with the same request reports 0 thinking tokens (exactly 1 output token
per grade). The answer is still a single letter in every case. The synchronous test call of 3.8
Flash showed no thinking, so the budget is apparently not honoured in batch mode (or 3.8 Flash
decides per request). Consequence: 3.8 Flash is not a non-thinking judge as intended (D5),
so 3.5 Flash became the main judge (D14); see limitation 11. Costs are negligible (~160k extra output tokens per
job).

**Quality of the grades.** 0 judge errors, 0 failed requests; every `judge_raw` is exactly one
letter. In 57 of 1,616 lines of job 001 `candidatesTokenCount` is 0 although a letter was returned
(usage reporting quirk, no effect).

**Judge agreement (all 8,010 answers, 3-class A/B/C, Cohen's κ):**

| Pair | Agreement | κ |
|---|---|---|
| `gemini-3.8-flash` vs. `gemini-3.5-flash` | 96.5% | 0.938 |
| `gemini-3.8-flash` vs. `qwen3:14b` (interim) | 92.0% | 0.863 |
| `gemini-3.5-flash` vs. `qwen3:14b` (interim) | 91.6% | 0.856 |

Correct vs. not correct (A vs. B/C), 3.8 vs. 3.5: 98.7% agreement. Most of the 281 disagreements
between the Gemini judges are B ↔ C (127 C→B, 52 B→C, i.e. 3.8 Flash calls more answers *not
attempted*); A ↔ B in 81 cases. Disagreement is 3.8% on grades where 3.8 Flash thought vs. 1.9%
where it did not (O8): thinking slightly changes the grades, but accuracies differ by ≤ 0.3 pp
per model between the two judges.

### Results: all 9 models, full public set, Gemini judges (2026-12-17)

Main judge `gemini-3.5-flash` (D14); second judge `gemini-3.8-flash` in brackets. Batch API,
thinking off. CI = bootstrap 95% radius. Files: `results/summary.gemini_gemini-3.5-flash.csv`,
`results/summary.gemini_gemini-3.8-flash.csv`. These replace the interim `qwen3:14b` numbers.

| Model | Correct | Incorrect | Not att. | Accuracy | Hedging | F1 |
|---|---|---|---|---|---|---|
| ministral-3:14b | 378 | 451 | 61 | **42.5 ± 3.1** (42.2) | 6.9 (7.9) | 44.0 (44.0) |
| ministral-3:8b | 319 | 542 | 29 | 35.8 ± 3.1 (35.8) | 3.3 (3.9) | 36.4 (36.6) |
| qwen2.5:7b | 271 | 489 | 130 | 30.4 ± 3.0 (30.1) | 14.6 (15.7) | 32.8 (32.7) |
| qwen3:8b | 260 | 592 | 38 | 29.2 ± 3.1 (29.0) | 4.3 (5.3) | 29.9 (29.8) |
| qwen3:14b | 249 | 402 | 239 | 28.0 ± 3.1 (27.9) | 26.9 (28.1) | 32.3 (32.4) |
| llama3.1:8b | 244 | 491 | 155 | 27.4 ± 3.1 (27.1) | 17.4 (17.0) | 30.0 (29.6) |
| qwen2.5:14b | 236 | 413 | 241 | 26.5 ± 3.1 (26.3) | 27.1 (31.5) | 30.7 (31.2) |
| mistral-nemo:12b | 189 | 615 | 86 | 21.2 ± 2.8 (21.5) | 9.7 (10.1) | 22.3 (22.6) |
| granite4:tiny-h | 105 | 700 | 85 | 11.8 ± 2.0 (11.9) | 9.6 (10.7) | 12.4 (12.6) |

The ranking is identical under both Gemini judges; the choice of judge moves accuracy by at most
0.3 pp, well inside the CIs. Hedging is the most judge-sensitive metric (up to 4.4 pp for
`qwen2.5:14b`), because the judges mostly disagree on B vs. C. Manual check of 50 answers still
pending (limitation 2).

### Interim results: small models, 150-question sample (2026-12-06)

Sample: first 150 questions of a fixed random order (seed 0), identical for all models; Serper
search; thinking off. **Judge: local `qwen3:14b` (preliminary, D11).** CI = bootstrap 95% radius.

| Model | Accuracy | Hedging | Attempted acc. | F1 | Mean searches | Questions without search |
|---|---|---|---|---|---|---|
| ministral-3:8b | 32.0 ± 7.3 | 7.3 | 34.5 | 33.2 ± 7.3 | 2.74 | 0.7% |
| llama3.1:8b | 29.3 ± 7.3 | 16.0 | 34.9 | 31.9 ± 7.7 | 1.16 | 0% |
| qwen2.5:7b | 28.7 ± 6.7 | 18.7 | 35.2 | 31.6 ± 7.3 | 1.29 | 0% |
| qwen3:8b | 28.7 ± 7.3 | 7.3 | 30.9 | 29.8 ± 7.5 | 1.06 | 2.7% |
| granite4:tiny-h | 16.0 ± 6.0 | 19.3 | 19.8 | 17.7 ± 6.8 | 0.50 | 62.7% |

First observations (preliminary, judge not yet validated):
- All small open-weight models are far below the weakest proprietary model in Cheng et al.
  (Gemini 2.5 Flash, 60.0% accuracy, public + private set): roughly 30 points for the best.
- The four models that search reliably lie within one confidence interval of each other
  (29–32%); with 150 questions, differences of a few points are not significant.
- `granite4:tiny-h` answers 63% of the questions without searching and is clearly worst, which
  supports the tool-use observation from the probe.
- Generation (RQ3, small Qwen pair): `qwen3:8b` is not better than `qwen2.5:7b` (both 28.7%), but
  hedges far less (7.3% vs. 18.7%), so its attempted accuracy is lower: more confident, not more
  correct.
- With thinking off, `qwen3:8b` searches less (1.06 per question) than in the probe with
  thinking on (2.3).
- All models search far less than the proprietary models (3.2–4.7 searches per question,
  Table 8); `ministral-3:8b`, the most active searcher, is the most accurate.
- One `ministral-3:8b` answer failed because the model called a misspelled tool (`brase_search`);
  Ollama rejected the request and the answer counts as failed, as in the official notebook.
- Spot check of 12 random judge grades: all plausible.

Search usage: 1,012 Serper requests for 750 answers (about 1,425 of 2,500 free credits left).

### Interim results: middle-sized models, same 150-question sample (2026-12-06)

Same sample, settings and interim judge as above. **`qwen3:14b` graded its own answers**
(self-preference bias, limitation 10), so its row is the least reliable.

| Model | Accuracy | Hedging | Attempted acc. | F1 | Mean searches | Questions without search | s/question (mean) |
|---|---|---|---|---|---|---|---|
| ministral-3:14b | **43.3 ± 8.0** | 14.0 | 50.4 | 46.6 ± 8.1 | 3.73 | 2.0% | 13.7 |
| qwen3:14b *(self-graded)* | 28.7 ± 6.7 | 25.3 | 38.4 | 32.8 ± 7.3 | 1.30 | 0% | 8.3 |
| mistral-nemo:12b | 23.3 ± 6.7 | 16.7 | 28.0 | 25.5 ± 7.2 | 1.12 | 0% | 6.5 |
| qwen2.5:14b | 19.3 ± 6.0 | 42.0 | 33.3 | 24.5 ± 7.2 | 1.67 | 24.7% | 23.1 |

First observations (preliminary):
- `ministral-3:14b` is the best open-weight model so far (43.3%), clearly above every other
  model (non-overlapping CIs with all but `ministral-3:8b`), yet still ~17 points below the weakest
  proprietary model in Cheng et al. (60.0%). It is also the most active searcher (3.73 per
  question, close to the proprietary range 3.2–4.7).
- **Search activity tracks accuracy across all 9 models:** the two Ministral 3 models search
  most and score best; models with ~1 search per question cluster around 20–30%.
- **Size alone does not help:** `qwen3:14b` = `qwen3:8b` (28.7%), and `qwen2.5:14b` (19.3%) is
  *worse* than `qwen2.5:7b` (28.7%); `mistral-nemo:12b` (23.3%) is below `ministral-3:8b`.
- **Generation (RQ3), middle pairs:** Mistral improves strongly (nemo 23.3% → ministral-3:14b
  43.3%); Qwen improves (19.3% → 28.7%), mainly because `qwen2.5:14b` fails at tool use.
- **New failure mode, tool call emitted as text:** instead of a structured tool call, the model
  writes the call into its answer (e.g. `{"name": "brave_search", "arguments": …}` or
  `brave_search[ARGS]{…}`), which then counts as its final answer. Counts: `qwen2.5:14b` 14,
  `ministral-3:14b` 3, `mistral-nemo:12b` 3, `qwen3:14b` 0. This explains most of the 24.7%
  "without search" and the high hedging of `qwen2.5:14b`. The official notebook would treat
  these the same way (no parsing of free-text tool calls), so the behaviour is kept, but it is
  reported as a tool-use failure.
- LLM errors: `qwen2.5:14b` 4 (2 × Ollama "token repeat limit", 2 × 600 s timeout),
  `ministral-3:14b` 1 (tool not found on the forced final turn); counted as failed answers.
- With thinking off, Qwen3 is fast (2.5 s and 8.3 s per question), which resolves O2.
- Spot check of 10 random judge grades: 9 plausible; one wrong answer (`ministral-3:14b`,
  "Mammootty" vs. gold "Hareesh Peradi") was graded *not attempted* instead of *incorrect*. This
  does not change accuracy but inflates hedging — another reason to validate the judge.

Search usage: 1,174 Serper requests for 600 answers. Total so far 2,186 for the 9 models on 150
questions (plus 63 for tests and the probe): **about 250 of the 2,500 free credits left.**
Mean ≈ 1.6 searches per question, so the remaining 740 questions × 9 models need ≈ 11k requests
(≈ $11 at $1 per 1,000).

### Search budget ledger (Serper, 50k package, run cap 9,900)

Counted from `n_searches` in the saved answers. Searches of a question interrupted by a stop are
not saved (at most 7 per interruption), so the Serper dashboard may show a few more.

| Date | Step | Searches | Run budget left (of 9,900) |
|---|---|---|---|
| 2026-12-10 | Remaining questions, run paused by the user | 5,673 | ≈ 4,220 |
| 2026-12-12/13 | Resumed: qwen3:14b, qwen2.5:14b, ministral-3:14b (up to 842 answers) | 4,509 | **−282 (cap exceeded)** |
| 2026-12-13 | Last 48 questions of ministral-3:14b with a **second Serper API key** | ≈ 133 | — |
| | **Total for the remaining 740 questions × 9 models** | **10,315** | |

Grand total in the saved answers (all 9 × 890 answers): **12,501 searches** (2,186 for the
150-question sample + 10,315 for the rest), plus 63 for tests/probe. The cap of 9,900 was
exceeded by about 280 searches on the first key before the user switched keys; the exact
per-key numbers are on the Serper dashboard. During the resume a VPN (Surfshark/WireGuard)
temporarily cut the containers' outbound connections (connect timeouts); no answers were
affected, the run simply stalled until the VPN was reconnected.

State at the pause (answers per model, of 890):

| Model | Answers | Searches (all answers) |
|---|---|---|
| qwen2.5:7b | 890 ✔ | 1,114 |
| qwen3:8b | 890 ✔ | 937 |
| llama3.1:8b | 890 ✔ | 1,005 |
| granite4:tiny-h | 890 ✔ | 374 |
| ministral-3:8b | 890 ✔ | 2,235 |
| mistral-nemo:12b | 890 ✔ | 949 |
| qwen3:14b | 301 | 434 |
| qwen2.5:14b | 150 | 251 |
| ministral-3:14b | 150 | 560 |

Estimated need for the rest: ≈ 4,300–4,800 searches (589 + 740 + 740 questions), slightly more
than the ≈ 4,220 left, so `ministral-3:14b` will probably stay a few hundred questions short.
Resume with `scripts/run_remaining.sh 4220` (finished models are skipped without searching).

### Results: all 9 models, full public set (890 questions, 2026-12-13)

**Judge: local `qwen3:14b`, preliminary (D11)**; `qwen3:14b` graded its own answers. Grader
prompt and A/B/C mapping exactly as in the starter notebook (A = correct, B = incorrect,
C = not attempted); metrics as in Cheng et al. / the notebook. CI = bootstrap 95% radius.
Source: `results/summary.csv`.

| Model | Size | Gen. | Correct | Incorrect | Not att. | Accuracy | Hedging | Att. acc. | F1 | Searches/q | No search |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ministral-3:14b | middle | new | 378 | 401 | 111 | **42.5 ± 3.1** | 12.5 | 48.5 | **45.3 ± 3.3** | 3.54 | 3.7% |
| ministral-3:8b | small | new | 329 | 497 | 64 | 37.0 ± 3.3 | 7.2 | 39.8 | 38.3 ± 3.4 | 2.51 | 1.1% |
| qwen2.5:7b | small | old | 278 | 464 | 148 | 31.2 ± 3.1 | 16.6 | 37.5 | 34.1 ± 3.2 | 1.25 | 0.1% |
| qwen3:8b | small | new | 263 | 570 | 57 | 29.6 ± 3.1 | 6.4 | 31.6 | 30.5 ± 3.2 | 1.05 | 1.9% |
| qwen3:14b *(self-graded)* | middle | new | 255 | 366 | 269 | 28.7 ± 3.1 | 30.2 | 41.1 | 33.8 ± 3.4 | 1.25 | 0.3% |
| llama3.1:8b | small | old | 249 | 471 | 170 | 28.0 ± 3.0 | 19.1 | 34.6 | 30.9 ± 3.4 | 1.13 | 0% |
| qwen2.5:14b | middle | old | 234 | 326 | 330 | 26.3 ± 3.0 | 37.1 | 41.8 | 32.3 ± 3.4 | 1.82 | 17.4% |
| mistral-nemo:12b | middle | old | 197 | 542 | 151 | 22.1 ± 2.7 | 17.0 | 26.7 | 24.2 ± 2.9 | 1.07 | 0.1% |
| granite4:tiny-h | small | new | 128 | 605 | 157 | 14.4 ± 2.5 | 17.6 | 17.5 | 15.8 ± 2.6 | 0.42 | 64.9% |

Failure modes per model (of 890): free-text tool calls (call written into the answer) /
LLM errors / stopped at 7 hops / mean seconds per question:
qwen2.5:7b 0/2/0/3.1 · qwen3:8b 0/0/0/2.7 · llama3.1:8b 13/0/1/2.6 · granite4:tiny-h 12/1/1/1.6 ·
ministral-3:8b 1/16/13/5.7 · mistral-nemo:12b 10/2/0/7.5 · qwen3:14b 0/0/0/8.3 ·
qwen2.5:14b 70/18/0/22.6 · ministral-3:14b 31/4/42/15.1. LLM errors: `ministral-3:8b` 13 × the
misspelled tool `brase_search`, 3 × malformed tool-call JSON; `qwen2.5:14b` 8 × "token repeat
limit", 10 × 600 s timeout; `ministral-3:14b` 2 × tool call on the forced final turn, 2 × malformed
JSON.

Observations (preliminary until the Gemini judge and the manual check):
- **Gap to proprietary models:** the best open-weight model (`ministral-3:14b`, 42.5%) is
  ~17.5 points below the weakest proprietary model in Cheng et al. (Gemini 2.5 Flash, 60.0%,
  public + private) and far below the best (Gemini 3 Pro); see Section 6 for the caveats.
- **Search activity is the strongest predictor of accuracy:** the two Ministral 3 models search
  2.5–3.5 times per question and lead; models with ~1 search per question reach 22–31%;
  `granite4:tiny-h` skips search for 65% of the questions and is last.
- **Size (RQ2):** helps only for Ministral 3 (8B 37.0% → 14B 42.5%). Qwen3 14B = 8B (28.7 vs.
  29.6%), Qwen2.5 14B < 7B (26.3 vs. 31.2%) because of its tool-use failures.
- **Generation (RQ3):** Mistral improves strongly (nemo 22.1% → ministral-3:14b 42.5%); Qwen does
  not (qwen2.5:7b 31.2% vs. qwen3:8b 29.6%, CIs overlap; qwen2.5:14b 26.3% vs. qwen3:14b 28.7%).
  Qwen3 hedges much less in the small size (6.4% vs. 16.6%): more confident, not more correct.
- **Hedging differs strongly between models** (6–37%); attempted accuracy therefore ranks the
  models differently from accuracy (e.g. qwen2.5:14b 41.8% when it answers).
- **Batch check (limitation 9):** accuracy on the first 150 vs. the remaining 740 questions
  differs by ≤ 2 points for 7 models; `ministral-3:8b` (32.0 → 38.0) and `qwen2.5:14b`
  (19.3 → 27.7) differ more, both within what 150-question CIs (±7–8) allow.
- With 890 questions the CIs shrink to about ±3 points, so differences of ≥ 6–7 points are
  meaningful; the 150-question interim tables above are superseded by this one.

### Expected effort for the full evaluation

- Searches: ≈ 9 models × 890 questions × ~2 searches ≈ 16–17k Serper requests
  (2,500 free, then about $1 per 1,000).
- Runtime (with thinking on, from the probe): ≤ 30 s/question for most models (≤ 7.5 h per
  model); Qwen3 must be re-measured with thinking off.
- Judge calls: 9 × 890 × 2 judges ≈ 16k Gemini calls.

---

## 6. Reference numbers: proprietary models

Cheng et al. (2025), arXiv:2512.10791, **Table 8** (FACTS Search). Important: these values are
**averaged over the public and private set** (Table 1 caption); the paper does **not** report
public-set-only numbers. *The exposé (Section 4.1) states that Cheng et al. report the public set
separately: this must be corrected.* Public-set scores are only shown on the Kaggle leaderboard
(open issue O3).

| Model | F1 | Accuracy | Attempted acc. | Hedging | Avg. searches |
|---|---|---|---|---|---|
| Gemini 3 Pro | 85.6 | 83.8 | 87.6 | 4.4 | 3.39 |
| GPT-5 | 81.4 | 77.7 | 85.5 | 9.1 | 4.28 |
| Claude 4.5 Opus | 80.0 | 73.2 | 88.2 | 16.9 | 3.98 |
| Claude 4.5 Sonnet | 78.5 | 69.8 | 89.7 | 22.2 | 4.02 |
| o3 | 77.6 | 74.8 | 80.7 | 7.3 | 4.64 |
| Grok 4 | 77.4 | 75.3 | 79.6 | 5.4 | 4.50 |
| GPT-5 mini | 76.5 | 67.9 | 87.5 | 22.5 | 3.97 |
| Grok 4 Fast | 75.1 | 67.3 | 85.0 | 20.9 | 4.74 |
| Claude 4.1 Opus | 75.1 | 65.0 | 88.9 | 26.9 | 4.66 |
| Claude 4 Sonnet | 74.7 | 66.3 | 85.7 | 22.6 | 4.49 |
| o4 mini | 68.7 | 66.2 | 71.4 | 7.2 | 4.66 |
| Gemini 2.5 Pro | 68.2 | 63.9 | 73.1 | 12.6 | 3.64 |
| Gemini 2.5 Flash | 67.2 | 60.0 | 76.5 | 21.5 | 3.38 |
| GPT-5.1 | 66.7 | 62.4 | 71.7 | 13.0 | 3.34 |
| GPT-4.1 | 65.8 | 64.6 | 67.1 | 3.7 | 3.17 |

Notes: Table 1 of the same paper lists "Claude 4.5 Sonnet Thinking" with 74.5 accuracy while
Table 8 lists "Claude 4.5 Sonnet" with 69.8; the paper does not explain the difference. The paper
names Brave as search tool and Gemini 2.0 Flash as judge, but does not specify the maximum
number of hops or results per query. Average searches per question are a useful comparison
point for the open-weight models' tool use.

---

## 7. Limitations (threats to validity)

1. **Search engine:** Serper/Google instead of Brave; the comparison with proprietary models
   (RQ1) is therefore approximate.
2. **Judge:** the official judge is no longer available; a newer Gemini judges the answers.
   Mitigation: second judge + 50 manually graded answers (agreement, Cohen's κ).
3. **Public vs. combined split:** the paper's proprietary numbers average public and private
   sets; this study only uses the public set.
4. **Thinking off and quantisation:** open models are not evaluated at their strongest
   configuration.
5. **Tool use confound:** some models skip search; their scores partly measure tool use.
   Mitigation: report `no_search_rate` and mean searches per model.
6. **Contamination:** newer models may have seen the public questions during training.
7. **Time:** search results change; all runs should happen in a short time window and are dated
   in the manifests.
8. **Model selection:** reduced from the planned 3 regional pairs to 3 same-family pairs (two
   families) plus 3 unpaired models.
9. **Two batches:** the first 150 questions per model and the remaining 740 are answered at
   different dates, so search results may differ slightly between batches. Settings, Ollama
   version and model weights are identical (enforced by config hash and pinned digests).
10. **Interim judge:** grades by the local `qwen3:14b` are preliminary; `qwen3:14b` is also one
    of the evaluated models, so it must not be the final judge (self-preference bias).
11. **Second judge thinks:** `gemini-3.8-flash` used thinking tokens in 82.8% of batch grades
    despite `thinking_budget: 0`, unlike the non-thinking official judge (Gemini 2.0 Flash).
    Mitigation: the main judge is `gemini-3.5-flash`, which did not think (D14); 3.8 Flash only
    serves as robustness check (96.5% agreement).

---

## 8. Open issues

| ID | Issue | Next step |
|---|---|---|
| O1 | ~~Gemini judges overloaded (503)~~ | Resolved 2026-12-17: no more 503; both judges grade through the Batch API (D13) with AI Studio prepaid credits |
| O2 | ~~Qwen3 speed with thinking off unknown~~ | Resolved 2026-12-06: 2.5 s (`qwen3:8b`) and 8.3 s (`qwen3:14b`) per question |
| O3 | Public-set-only scores of proprietary (and newly added open-weight) models | Read off the Kaggle leaderboard in a browser, note date of access |
| O4 | Exposé statement on public-set numbers in Cheng et al. is wrong | Correct in paper (Section 6 above) |
| O5 | Serper request format verified only empirically (docs site unreachable) | Fine for now: 5/5 test questions returned results |
| O6 | ~~Complete the full set for all models~~ | Done 2026-12-13: all 9 models × 890 answers, graded by the interim judge |
| O7 | Free-text tool calls (tool call written into the answer) | Report as tool-use failure; optionally quantify per model in the paper |
| O8 | ~~`gemini-3.8-flash` ignores `thinking_budget: 0` in batch mode (limitation 11)~~ | Quantified: 82.8% of grades with thinking; disagreement with 3.5 Flash 3.8% (thinking) vs. 1.9% (none); accuracy ±0.3 pp. Resolved 2026-12-17: 3.5 Flash is the main judge (D14) |
| O9 | ~~Gemini grades complete for both judges?~~ | Done 2026-12-17: 9 × 890 grades per judge, reports and agreement in Section 5. Next: 50 manually graded answers (`sample-manual`) |

---

## 9. Material for the presentation

Possible storyline:
1. Motivation: LLMs as search replacement → trustworthiness = factual correctness with search.
2. FACTS Search V2 and the leaderboard gap (almost only proprietary models).
3. Setup: local, reproducible Docker pipeline; what was kept from the official harness.
4. What changed and why (D5–D9) → honest limitations.
5. Early finding: declared tool support ≠ actual tool use (probe table).
6. Results: accuracy / hedging / F1 per model vs. proprietary reference (once available).

Planned figures: accuracy with CI per model next to proprietary references; old vs. new per
family; accuracy vs. mean searches per question; judge agreement.
