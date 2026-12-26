# SQL-to-Text Evaluation

A Python system for evaluating the semantic correctness of natural-language descriptions of SQL queries. The system extracts atomic facts from a query, converts them into Russian or English hypotheses, and checks each hypothesis against the description using natural language inference (NLI).

**Author:** Vu Hoai Nam (SPbPU)

## Workflow

1. Parse the SQL query and extract facts.
2. Convert each fact into a natural-language hypothesis.
3. Classify each hypothesis as entailment, neutral or contradiction with the full description as the premise.
4. Calculate coverage, contradiction rate and unknown rate.

The NLI model is `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`. SQL is parsed as text, not executed. The evaluator can run independently from the database, or receive fresh descriptions from the PostgreSQL generator.

## Installation (Windows CMD)

Clone the repository, open CMD in the project directory and run each command separately:

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements-nli.txt
```

The model is downloaded on first use. To keep the model cache on drive D, set the following variable before running Python:

```cmd
set HF_HOME=D:\AI_Models\huggingface
```

For offline use after the complete model has been cached, set `HF_HUB_OFFLINE=1`.

## Usage

Extract facts without loading the NLI model:

```cmd
python main.py --facts-only
```

Evaluate a description:

```cmd
python main.py --device cpu --sql "SELECT name, salary FROM employees WHERE salary > 50000" --text "Вывести имена и зарплаты сотрудников с зарплатой больше 50000."
```

The Python entry point is `evaluate(sql, text, lang='ru', evaluator=None, vocabulary=None)` in `evaluate.py`.

## Testing and experiments

```cmd
python -m pytest -v -rs
python -m experiments.run_experiments --data data/benchmark_v02.json --validate-only
python -m experiments.run_experiments --device cpu --data data/benchmark_v02.json --out results/benchmark
```

The main benchmark contains 52 SQL–description pairs and 200 reference fact labels. It reports accuracy, class metrics and a confusion matrix.

Additional experiments:

- [Balanced target-fact benchmark](README-balanced.md): 72 target cases across Russian and English.
- [Comparison with BLEU, ROUGE and BERTScore](README-baselines.md): ranking of correct and defective descriptions for the same SQL.
- [PostgreSQL integration](README-live-pipeline.md): generate fresh descriptions with both methods and evaluate them directly.

The test for actual NLI model inference is opt-in. Set `RUN_NLI_TESTS=1` before running pytest to include it.

## Main files

| File | Purpose |
| --- | --- |
| `fact_extractor.py` | SQL fact extraction |
| `fact_verbalizer.py` | Russian and English hypotheses |
| `nli_evaluator.py` | NLI model inference |
| `metrics.py` | Evaluation metrics |
| `evaluate.py` | Main evaluation function |
| `postgres_connector.py` | Connection to the PostgreSQL prototype |
| `experiments/` | Experimental runners |
| `data/` | Benchmarks and reference labels |
| `tests/` | Automated tests |

## PostgreSQL prototype

The previous research stage developed the rule-based and LLM-based description generator: [Prototype-SQL-to-Text](https://github.com/VnNaz/Prototype-SQL-to-Text). The integration runner calls its PostgreSQL functions and passes each newly generated description to the evaluation module unchanged.

Coverage is the proportion of SQL facts confirmed by the model, not ground-truth accuracy. A high score alone does not establish semantic equivalence, especially when the description adds information not present in the SQL.
