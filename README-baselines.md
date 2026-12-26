# Baseline comparison — add-on for v0.2

Copy the contents of this folder into the existing SQL-to-Text-Evaluation project. This add-on does not modify existing extractor, verbalizer, NLI, data, or results. Keep the existing `.venv` and cache. Run commands separately in Windows CMD from the project root.

## 1. Run lexical metrics (no extra dependencies)

```cmd
python -m pytest tests/test_baseline_metrics.py -v
python -m experiments.run_baselines --lexical-only
```

The default NLI input is `results/v0.2/benchmark_v02/experiment_results.json` (existing 52-case run). If it is somewhere else, pass `--nli-results "path/to/experiment_results.json"`. No NLI model is loaded. The old 8-case set is optional:

```cmd
python -m experiments.run_baselines --lexical-only --data data/test_cases_v01.json
```

## 2. BERTScore (one additional model)

Ensure there is sufficient free space on D. Commands below affect the current CMD only. Clearing the offline variables allows downloading the new model; do not clear or move the existing NLI cache. `--no-cache-dir` prevents pip from storing downloaded wheels in its normal cache.

```cmd
set HF_HOME=D:\AI_Models\huggingface
set HF_HUB_CACHE=D:\AI_Models\huggingface\hub
set HF_XET_CACHE=D:\AI_Models\huggingface\xet
set HF_HUB_OFFLINE=
set TRANSFORMERS_OFFLINE=
python -m pip install --no-cache-dir -r requirements-baselines.txt
python -m experiments.run_baselines --device cpu
```

The model is `bert-base-multilingual-cased`, layer 9, same configuration for Russian and English, IDF off, no rescaling. If the Xet download fails, try `set HF_HUB_DISABLE_XET=1` and `set HF_HUB_DOWNLOAD_TIMEOUT=300`, then rerun the last command. If memory is limited, append `--batch-size 2`. The full experiment reuses the NLI JSON; it does not rerun inference for NLI. Optional old set: `python -m experiments.run_baselines --device cpu --data data/test_cases_v01.json`.

## 3. Outputs

`results/baselines/benchmark_v02/lexical/` or `.../full/`:
- `scores.csv`: candidate, independent reference, labels, all metric scores.
- `ranking_pairs.csv`: each within-SQL comparison and per-metric margin/outcome.
- `summary.json`: pairwise ranking, per-category means, NLI warning statistics, settings and input SHA256 hashes.

The supplied lexical results were computed against the actual v0.2 results from the uploaded RAR. Your local rerun will reproduce them if the inputs match.

## 4. Experimental protocol

13 unique SQL queries in the 52-case set, 2 correct variants and 2 defective variants per query, with one separately authored reference description per query. References are drafts created for this experiment, not copied from the candidate texts, and should be checked independently for semantic fidelity before reporting final results. They were written after the candidate dataset was available, so this is not a blind test. All text is manually prepared, not actual output of the previous generator. The old 8 cases are development data and include two groups with no within-query positive/negative comparison.

BLEU is sentence-level BLEU-4 with clipped counts, brevity penalty, exponential smoothing and effective n-gram order. ROUGE-1/2/L are F1 scores using multiset overlap and LCS. Both use a shared Unicode word/number tokenizer, casefold, no punctuation, no stemming. This is a local implementation, not the default SacreBLEU tokenizer or Google ROUGE tokenizer; values depend on this protocol. All lexical scores are fractions; BERTScore is the raw F1 (not rescaled). The eight included unit tests cover arithmetic, Unicode, ranking, warnings, and mismatched input rejection. BERTScore execution has not been tested in the authoring environment.

Each correct candidate is compared with each defective candidate for the same SQL and language (52 comparisons). Higher score is better; win = 1, tie = 0.5, loss = 0. Aggregate ranking score = (wins + 0.5 * ties) / pairs. These comparisons are correlated within SQL groups and are descriptive rather than independent trials. NLI uses its existing coverage score, not fact-classification Accuracy. Do not compare raw BLEU, ROUGE or BERTScore values to NLI classification accuracy. NLI warnings use any non-entailment; binary document labels come from the dataset categories, including extra conditions as defects. The original expected fact labels are not edited. A good ranking does not establish a reliable threshold or prove semantic equivalence. No baseline alert thresholds are fitted here.

Reference implementations/documentation:
- https://github.com/mjpost/sacrebleu
- https://github.com/google-research/google-research/tree/master/rouge
- https://github.com/Tiiiger/bert_score
