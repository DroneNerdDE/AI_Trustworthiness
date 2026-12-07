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
| Judge | `gemini-3.8-flash` (main), `gemini-3.5-flash` (second), temperature 0, thinking off | D5 |
| Metrics | accuracy, hedging rate, attempted accuracy, F1, bootstrap 95% CI (seeded) | Cheng et al. (2025), notebook |

---

## 4. Deviations from the official FACTS Search setup

| Aspect | Official (leaderboard) | This study | Effect |
|---|---|---|---|
| Models | proprietary APIs | open-weight, ≤ 16B, quantised (Q4) | quantisation may lower scores slightly |
| Search engine | Brave Search API | Serper (Google results) | different index and ranking; Google snippets are shorter than Brave's description + extra snippets |
| Judge | Gemini 2.0 Flash | Gemini 3.8 Flash (+ 3.5 Flash) | different judge; quantified via judge agreement and manual grading |
| Temperature | provider default | 0 | more deterministic |
| Thinking | provider default (reasoning models think) | off | open models not at their strongest setting |
| Evaluation date | 2025 (paper), 2026 (Kaggle) | Dec 2026 | web content changes over time |
| Bootstrap CI | `random.seed(0)`, which does not seed `DataFrame.sample` (bug) | seeded numpy generator | reproducible CIs |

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

---

## 8. Open issues

| ID | Issue | Next step |
|---|---|---|
| O1 | Gemini judges overloaded (503) | Interim: local `qwen3:14b` (D11). Final: AI Studio with subscription Cloud credits or Google Cloud; optionally `grade --batch` (Batch API, 50% cheaper) |
| O2 | ~~Qwen3 speed with thinking off unknown~~ | Resolved 2026-12-06: 2.5 s (`qwen3:8b`) and 8.3 s (`qwen3:14b`) per question |
| O3 | Public-set-only scores of proprietary (and newly added open-weight) models | Read off the Kaggle leaderboard in a browser, note date of access |
| O4 | Exposé statement on public-set numbers in Cheng et al. is wrong | Correct in paper (Section 6 above) |
| O5 | Serper request format verified only empirically (docs site unreachable) | Fine for now: 5/5 test questions returned results |
| O6 | Remaining 740 questions per model need ≈ 11k Serper requests; ~250 free credits left | Buy Serper credits (≈ $11–15) or apply for research credits; then `run --sample 890` (resumes, answers each question once) |
| O7 | Free-text tool calls (tool call written into the answer) | Report as tool-use failure; optionally quantify per model in the paper |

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
