# Comparison with BLEU, ROUGE and BERTScore

This experiment compares NLI coverage with text-similarity metrics. It uses 52 descriptions for 13 SQL queries, two correct and two defective descriptions per query, and a separately authored reference for each query.

Each correct candidate is compared with each defective candidate for the same SQL and language (52 comparisons). A win scores 1, a tie 0.5 and a loss 0. Ranking score is the mean of these outcomes.

## Run

Activate the environment described in [README.md](README.md). Generate NLI predictions first:

```cmd
python -m experiments.run_experiments --device cpu --data data/benchmark_v02.json --out results/benchmark
```

For BLEU and ROUGE only:

```cmd
python -m experiments.run_baselines --lexical-only --nli-results results/benchmark/experiment_results.json --out results/baselines_lexical
```

For the complete comparison including BERTScore:

```cmd
python -m pip install -r requirements-baselines.txt
python -m experiments.run_baselines --device cpu --nli-results results/benchmark/experiment_results.json --out results/baselines_full
```

BERTScore uses `bert-base-multilingual-cased`. It downloads the model on first use; set `HF_HOME` to a drive with sufficient space. If necessary, reduce the batch size with `--batch-size 2`.

## Results

- `scores.csv`: candidate, reference and metric scores.
- `ranking_pairs.csv`: each pair and ranking outcome.
- `summary.json`: aggregate ranking, category means, warning statistics and metric settings.

BLEU is sentence-level BLEU-4 with effective order and exponential smoothing. ROUGE-1, ROUGE-2 and ROUGE-L use F1. The lexical metrics use a shared Unicode word/number tokenizer without stemming. BERTScore uses raw F1 at layer 9 without IDF or baseline rescaling.

Ranking performance is distinct from fact-classification accuracy. The authored benchmark is a controlled comparison, not a random sample of generated descriptions.
