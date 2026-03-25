# Task 2 Experiment Setup

This file records the final training strategy used for Problem 1.

## Main Grid

The assignment explicitly asks us to vary:

- embedding dimension
- context window size
- number of negative samples

To satisfy that requirement clearly, the main grid uses:

- embedding dimension: `100`, `200`, `300`
- window size: `2`, `4`, `6`
- negative samples: `3`, `5`, `10`

This gives:

- `27` runs per model
- `54` runs total for `CBOW` and `Skip-gram`

## Fixed During Main Grid

To keep the comparison fair, these settings are fixed during the main grid:

- corpus: `cleaned_corpus.txt`
- epochs: `10`
- batch size: `256`
- learning rate: `0.003`
- optimizer: `Adam`
- random seed: `42`

## Secondary Tuning

After the best main-grid configuration is selected for each model, a smaller tuning study
can be run to study convergence behavior:

- learning rate: `0.001`, `0.003`, `0.005`
- epochs: `6`, `10`, `14`

This tuning phase does not replace the main comparison. It only helps explain model
stability and training sensitivity in the report.

## Artifact Policy

To keep the `prob1` folder clean, the experiment runner is configured to keep only the
best artifacts by default:

- best checkpoint per model from the main grid
- best checkpoint per model from the tuning phase, if tuning is run
- aggregated JSON result files for all runs

## Main Runner

The experiment script is:

- `prob1/run_experiments.py`

Recommended command for the main grid plus tuning:

```powershell
python prob1/run_experiments.py --corpus_path cleaned_corpus.txt --output_dir prob1 --run_tuning --artifact_policy best_only
```
