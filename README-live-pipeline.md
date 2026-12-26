# PostgreSQL integration

The integration experiment takes SQL queries as input, calls the PostgreSQL description generator, and sends the newly generated text together with the original SQL to the NLI evaluation module. It does not read a stored reference description.

The generator is available in [Prototype-SQL-to-Text](https://github.com/VnNaz/Prototype-SQL-to-Text). The two functions are `public.sql_to_text` (rule-based generation) and `public.sql_to_text_llm` (LLM generation).

## Requirements

- Windows with Ubuntu in WSL and the running PostgreSQL database `sql_to_text`.
- Both PostgreSQL generation functions installed.
- Ollama reachable from WSL, with the model configured in the generation function (the research prototype used Qwen2.5:7b).
- Python environment and NLI model configured as described in [README.md](README.md).

The connector calls the local PostgreSQL client through WSL and assumes existing local authentication. SQL is passed as text to the generation function, not executed as a user query.

## Run

From the project directory with the environment activated:

```cmd
python -m pytest tests/test_live_pipeline.py -v -rs
python -m experiments.run_live_pipeline --validate-only
```

Test the LLM generator without NLI:

```cmd
python -m experiments.run_live_pipeline --method llm --generate-only --sql "SELECT name, age FROM employees"
```

Test both generation methods on one query:

```cmd
python -m experiments.run_live_pipeline --method both --device cpu --sql "SELECT name, age FROM employees"
```

Run the full integration experiment (24 queries, 48 planned descriptions):

```cmd
python -m experiments.run_live_pipeline --method both --device cpu
```

Optional: `--limit 2` for a short run, `--lang en` for English, or `--distro` and `--database` for a different local environment.

## Results

Each run creates a separate directory under `results/`. The files include `experiment_results.json`, `document_scores.csv`, `fact_predictions.csv`, `manual_review.csv` and `summary.json`.

Generation errors are recorded and are not passed to NLI. Paired comparisons use only queries for which both methods generated a description successfully. Coverage values represent the model's estimates, not independently annotated semantic accuracy.
