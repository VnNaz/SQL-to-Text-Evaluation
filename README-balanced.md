# Balanced target-fact benchmark — v0.2

This add-on leaves the SQL parser, fact verbalizer, NLI evaluator and previously saved results unchanged. Extract its contents into the existing project root (not into a nested directory). No new dependencies are required beyond those already installed for v0.2.

## Experimental protocol

`data/benchmark_balanced_v02.json` contains 24 distinct SQL queries (12 Russian and 12 English descriptions groups), covering all 12 fact types currently supported by v0.2: SELECT, SOURCE, FILTER, LOGIC, DISTINCT, AGGREGATE, JOIN, GROUP_BY, HAVING, ORDER_BY, LIMIT, OFFSET. For each type there are two SQL groups, one RU and one EN.

Each group has one designated target fact and three manually authored descriptions:

- E (entailment): the target operation/attribute is correctly expressed;
- N (neutral): the target operation/attribute is missing or underspecified;
- C (contradiction): an explicitly different/incompatible target operation/attribute is expressed.

These are proposed SQL-description fidelity labels, not independently adjudicated NLI gold labels. They use an exact query-operation convention: e.g., a stated maximum of 15 rows is a mismatch against LIMIT 8, even though upper-bound inequalities can be nested in formal logic. The absence of a clause is treated as unknown, not as an explicit negation. Some descriptions deliberately specify that the combination of criteria is unspecified; this is a controlled diagnostic benchmark, not a random sample of real generated text. Check the annotations before final publication.

The evaluator receives the complete SQL and complete description; it produces predictions for **all** extracted facts using the existing pipeline. Only the designated target fact contributes to the balanced score; other predictions are retained for inspection but have no reference labels. There are exactly 72 scored target cases (24 E, 24 N, 24 C). Each language contributes 36 cases and each fact type contributes six. This is not a dataset with all extracted facts annotated or all text descriptions independently judged.

A classifier that always predicts one label gets 24/72 = 33.33% accuracy on this benchmark. Report accuracy, macro-F1, per-label precision/recall/F1 and confusion matrix; the 72 cases share 24 SQL groups, so do not treat them as 72 independent SQL queries. Compare separately with the earlier 87% result on the unbalanced benchmark, without treating differences as improvement or degradation on identical data. This dataset includes known failure families and is a diagnostic set, not a blinded external validation set.

## Windows CMD

With the existing `.venv` active and the previously downloaded NLI model available:

```cmd
set HF_HOME=D:\AI_Models\huggingface
set HF_HUB_OFFLINE=1
python -m pytest tests/test_balanced.py -v -rs
python -m experiments.run_balanced --validate-only
python -m experiments.run_balanced --device cpu
```

Run each line separately. If the cached model lives elsewhere, use its actual HF_HOME; offline mode assumes the complete tokenizer and model are cached. The validation command checks the exact target facts against the actual parser and stops before loading any NLI model.

Expected validation counts: 24 SQL groups, 72 target cases, 24 per label. These are dataset counts, not measured inference results.

## Outputs

`results/v0.2/benchmark_balanced_v02/`:

- `summary.json`: agreement metrics, confusion matrix, per-type and per-language scores, majority baseline and binary target-warning metrics;
- `target_predictions.csv`: target hypothesis, expected and actual labels, probabilities, SQL and text;
- `experiment_results.json`: full pipeline predictions for every fact in each case and designated target.

The warning statistics treat a target as flagged when the prediction is Neutral or Contradiction. They measure detection of problems in **target facts**, not document-level warning performance. Confusing Neutral and Contradiction is a classification error but can still be a successful generic warning. The three-class metrics and warning metrics must be reported separately. Always predicting a warning would have recall 100% and precision 2/3 on this deliberately balanced three-class benchmark; false-positive rate is therefore also reported.

The runner refuses to overwrite a previous result. To repeat an experiment choose a new output directory, e.g.:

```cmd
python -m experiments.run_balanced --device cpu --out results/v0.2/benchmark_balanced_v02_repeat
```

The add-on does not modify previous baseline comparison runs or the existing model. It does not implement Fact Graph or a new alert subsystem.
