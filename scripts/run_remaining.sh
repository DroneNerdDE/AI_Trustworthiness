#!/usr/bin/env bash
# Fill the remaining 740 questions per model (--sample 890 resumes the nested sample).
# One shared search budget (first argument) across all models; each model gets what is left.
# Models that are already complete finish immediately without searching.
cd "$(dirname "$0")/.."
TOTAL=${1:?usage: run_remaining.sh <search budget>}; used=0
docker compose up -d ollama >/dev/null 2>&1
for m in qwen2.5:7b qwen3:8b llama3.1:8b granite4:tiny-h ministral-3:8b mistral-nemo:12b qwen3:14b qwen2.5:14b ministral-3:14b; do
  cap=$((TOTAL-used))
  if [ "$cap" -le 0 ]; then echo "=== skip $m: budget used up"; continue; fi
  echo "=== $(date -Is) $m (cap $cap, $used used so far)"
  out=$(docker compose --profile run run --rm runner run -m "$m" --sample 890 --max-search-calls "$cap" 2>&1 | grep -vE "Container|Network" | tee /dev/stderr)
  n=$(grep -oP 'Search calls this session: \K[0-9]+' <<<"$out")
  if [ -z "$n" ]; then
    if grep -q "Search budget of" <<<"$out"; then n=$cap; echo "=== $m stopped at budget"; else echo "=== $m FAILED (no search count)"; n=0; fi
  fi
  used=$((used+n)); echo "=== $m used $n searches, total $used"
done
echo "=== $(date -Is) all done, $used searches used"
