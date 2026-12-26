# Balanced target-fact benchmark

This experiment evaluates the classification of individual SQL facts. It contains 24 SQL groups and 72 target cases, equally distributed across entailment, neutral and contradiction. Each of the 12 fact types is represented in Russian and English.

The evaluator checks all facts extracted from each SQL query, but only the designated target fact is counted in the balanced score. The descriptions and target labels are authored diagnostic examples, not independent random samples of generated texts.

## Run

Activate the Python environment described in [README.md](README.md), then run:

```cmd
python -m experiments.run_balanced --validate-only
python -m experiments.run_balanced --device cpu --out results/balanced
```

The validation command checks the dataset and target facts without loading the NLI model. Expected counts: 24 SQL groups, 72 cases, 24 per label.

For repeat runs choose a new output directory.

## Results

- `summary.json`: accuracy, macro-F1, per-label metrics, confusion matrix, per-type and per-language scores.
- `target_predictions.csv`: target hypothesis, expected and actual classes, probabilities, SQL and description.
- `experiment_results.json`: predictions for all extracted facts.

A missing or underspecified operation is labelled neutral; an explicitly incompatible operation is labelled contradiction. Warning statistics treat both classes as a potential problem. They do not measure document-level warning performance or establish a production threshold.
