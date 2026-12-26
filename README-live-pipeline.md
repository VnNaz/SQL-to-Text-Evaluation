# Live SQL-to-Text + NLI pipeline (v0.2 add-on)

This add-on leaves the v0.2 evaluator and the old PostgreSQL functions unchanged.
The dataset contains SQL and focus labels only. Each invocation generates fresh text
using `public.sql_to_text` / `public.sql_to_text_llm`, then passes that exact text and
original SQL to `evaluate.evaluate`. No historical export or reference text is read.

## Windows CMD, from the existing evaluation project

Prerequisites: Ubuntu WSL, running PostgreSQL database `sql_to_text`, old functions,
Ollama reachable from WSL, qwen2.5:7b (as configured by old function), existing Python
venv and cached NLI model. The connector uses the existing local PostgreSQL role via
`wsl.exe -d Ubuntu -u postgres -- psql`, no password or new driver. Local peer
authentication and ability to select the WSL user are assumed. The generator's
normal database writes/logging still happen; the connector does not modify schema.

```
.venv\Scripts\activate.bat
set HF_HOME=D:\AI_Models\huggingface
set HF_HUB_OFFLINE=1
python -m pytest tests/test_live_pipeline.py -v -rs
python -m experiments.run_live_pipeline --validate-only
```

Smoke test (generation only, no NLI):

```
python -m experiments.run_live_pipeline --method llm --generate-only --sql "SELECT name, age FROM employees"
```

Single end-to-end test, both generators:

```
python -m experiments.run_live_pipeline --method both --device cpu --sql "SELECT name, age FROM employees"
```

Full test, 24 queries, 48 fresh descriptions planned:

```
python -m experiments.run_live_pipeline --method both --device cpu
```

Optional `--limit 2` for a short batch, `--lang en` for a separate English run,
`--method llm` for only LLM. Default language is Russian. `--validate-only` checks
all SQL against the unchanged extractor before any generation. The focus is a
sampling design tag, not a gold NLI label. All extracted facts are evaluated.

Each invocation creates a distinct `results/live_pipeline_v02/<run-id>/` folder.
The generated text is preserved verbatim. `experiment_results.json` stores all
attempts including failures; `document_scores.csv` stores metrics and errors;
`fact_predictions.csv` stores predictions; `manual_review.csv` has empty gold
labels for independent manual review; `summary.json` stores micro/macro metrics
and comparisons on complete pairs only, separately from all successful documents.
Results are exported after every attempt. Do not edit the active run's review file
until the run finishes. Generation time includes WSL/psql process overhead.

Generation errors (including the old LLM timeout marker) are never sent to NLI.
An incomplete pair is not used in paired comparisons. NLI predicted coverage is
not measured semantic accuracy; annotate real texts before claiming accuracy.
The 24 queries are designed examples, not a representative random SQL sample.
The old generator may not handle every construct, notably OFFSET; that is a
valid observation, not a reason to change its outputs. Do not silently drop such
cases. The model name used by the generator is controlled by the original SQL
function, not forced by this add-on. Verify its configuration before the run.

Local verification in the development container: 8 unit tests passed, one real
SQLGlot test skipped (dependency unavailable). Live WSL/PostgreSQL and NLI
inference require the user's machine and were not executed here.
