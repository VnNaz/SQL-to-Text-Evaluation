# SQL-to-Text Evaluation — prototype v0.2

Standalone Python module. SQL → atomic facts + LOGIC → deterministic RU/EN hypotheses; NLI compares each hypothesis with the full description. No PostgreSQL, WSL or Ollama needed. Same model and `evaluate(sql, text, lang='ru', evaluator=None, vocabulary=None)` interface as v0.1. SQL is parsed, never executed. No graph implementation in this version.

## Windows CMD — existing installation

Back up v0.1 source and any local experiments. Extract this archive into the parent of the existing `SQL-to-Text-Evaluation` folder and allow replacement of matching files. No `.venv` is included, so it remains on disk. Do not copy/move the virtual environment. From the project folder:

```cmd
.venv\Scripts\activate.bat
set HF_HOME=D:\AI_Models\huggingface
python -m pytest -v -rs
python -m experiments.run_experiments --data data/test_cases_v01.json --validate-only
python -m experiments.run_experiments --data data/benchmark_v02.json --validate-only
```

Only if dependencies are missing: `python -m pip install -r requirements-nli.txt`. For a clean installation create the environment with `py -3.11 -m venv .venv`. Keep the existing dependencies/model versions for fair comparison. `python -m pip freeze > results\environment_v02.txt` records the versions. `set HF_HOME=...` applies to the current CMD and points to the previously downloaded model cache.

## Smoke tests

```cmd
python main.py --facts-only --sql "SELECT department, COUNT(*) FROM employees GROUP BY department HAVING COUNT(*) > 5"
python main.py --facts-only --sql "SELECT e.name, d.department_name FROM employees e LEFT JOIN departments d ON e.department_id=d.id"
python main.py --device cpu --sql "SELECT department, COUNT(*) FROM employees GROUP BY department HAVING COUNT(*) > 5" --text "Вывести отделы сотрудников и количество строк в каждом отделе, оставив группы с числом строк больше 5."
```

Real-model smoke test (not a semantic quality test):

```cmd
set RUN_NLI_TESTS=1
python -m pytest -v -rs
set RUN_NLI_TESTS=
```

## Experiments

Run the original 8 cases with their original labels, then compare to v0.1 (23/32 correct = 71.875% on the user's actual results). Run the new dataset separately:

```cmd
python -m experiments.run_experiments --device cpu --data data/test_cases_v01.json
python -m experiments.compare_versions
python -m experiments.run_experiments --device cpu --data data/benchmark_v02.json
```

- `results/v0.1/` contains the user's actual original JSON and CSV and the summary recalculated from them. The runner refuses to write into that directory. The old dataset is preserved verbatim in `data/test_cases_v01.json` (also `data/test_cases.json` for compatibility).
- `results/v0.2/test_cases_v01/` contains the new outputs for the same 8 cases.
- `results/v0.2/benchmark_v02/` will contain the outputs for 52 new pairs (13 SQL templates × 4 text variants; 200 proposed fact labels). The runner checks fact count and, for new cases, fact type sequence before inference.
- Each run outputs `experiment_results.json`, `experiment_results.csv`, `summary.json`. The summary reports micro accuracy (correct fact labels / all fact labels), confusion matrix (expected rows, predicted columns), precision/recall/F1 per class, macro average of defined values, accuracy by fact type and language. Undefined divisions are JSON null. The comparison script verifies identical case inputs, model ID, facts and reference labels before calculating the accuracy change in percentage points.

All benchmark descriptions and reference labels are authored examples, not LLM outputs or independently adjudicated ground truth. Review annotations, especially logical relations and implied source tables, before formal reporting. The 8 old cases are development/regression data because template changes were motivated by them; their new score is not independent validation. The 52 new cases are a separate preliminary benchmark, not an independently sampled test set. Original T06 uses Neutral for AND/OR mismatch; this label is preserved for comparable v0.1 results, whereas new B13 explicitly says either is sufficient and uses Contradiction. Report this annotation convention. No v0.2 NLI predictions are bundled.

## Supported subset

- One PostgreSQL SELECT; one simple table, or one explicit INNER/LEFT/RIGHT/FULL equi-JOIN between two different simple tables. Table aliases resolved; qualify columns when joining. No schema validation. JOIN is represented as one composite fact (type, target and equality). Self joins, multi-join chains, CROSS/NATURAL/USING and composite ON predicates are rejected.
- SELECT column or `*`; COUNT(*) and COUNT/SUM/AVG/MIN/MAX of a single simple column. Projection aliases retained as metadata but not graded; alias references in GROUP/ORDER BY rejected. DISTINCT of projected rows; not DISTINCT ON or DISTINCT inside aggregates.
- WHERE: simple column compared to numeric/string literal; =, !=, >, >=, <, <=; nested AND/OR represented as LOGIC facts (same as v0.1). GROUP BY simple columns as one fact; HAVING aggregate compared to literal, with nested AND/OR.
- ORDER BY columns or supported aggregate expressions with default NULL ordering; each key includes its priority for multi-key order. Non-negative integer LIMIT/OFFSET.
- No CTE, subqueries, window functions, UNION, arithmetic expressions, NOT, IN, arbitrary expressions, schema-qualified tables, or explicit NULLS FIRST/LAST. Unsupported structures raise `UnsupportedSQL` where recognized. No database/catalog semantic validation. No guarantee that every unsupported dialect construct is caught until broader testing.

## Methodological limits

SOURCE hypotheses now refer to business entities for a small explicit vocabulary (employees, clients, departments, orders); unknown or custom names retain table wording. English and Russian name/salary projections are verbalized more naturally. These are hypotheses for evaluation, not claims of improved accuracy. For a database where multiple tables denote the same entity, this looser representation cannot guarantee exact table identity. Aliases, qualified identifiers and domain vocabulary warrant review for new schemas.

One-way evaluation checks facts present in SQL; it cannot reliably detect arbitrary extra conditions in the text (T07). LOGIC is deliberately unchanged, and the known AND/OR failure (T06) and unrelated-number LIMIT failure remain limitations to investigate. Coverage is not accuracy and a 100% score is not proof of equivalence. Fact weights are equal; related facts are not independent. Future work: graph-based representation and relation verification (next NIR), warning thresholds, BLEU/ROUGE/BERTScore comparison, API/PostgreSQL integration. These are not implemented here.

## Verification status

Packaging environment lacks SQLGlot; installing from pip failed, and no real NLI model was available. Non-parser unit tests passed and Python syntax compilation succeeded; real parser, benchmark extraction and NLI tests must be run on the Windows environment before treating v0.2 as validated. See the accompanying test output in the response. No v0.2 experimental accuracy is claimed.
