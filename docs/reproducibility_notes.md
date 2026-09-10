# Reproducibility notes

## Exact split

The current notebook reproduces the existing split logic:

1. sample 80% of systems with `random_state=123` for training
2. split the remaining 20% equally using `random_state=456`

Exporting the exact test runstrings is recommended for the publication release.

## Per-system normalization

The current checkpoint uses per-system z-score normalization before temporal window selection.

This is kept in the repository because it is required for checkpoint compatibility.

For strict causal prefix inference, this preprocessing has a limitation: normalization statistics can depend on trajectory values later than the prediction time.

A future leakage-free release should retrain the model using normalization that depends only on training data or on the observations available at prediction time.

## Random evaluation windows

Earlier experiments randomly sampled 128-step windows for long trajectories, including validation/test evaluation.

The final matched-horizon protocol avoids that source of randomness by using the first observed interval explicitly.

## Data release

The large parquet dataset, trained checkpoints, and experiment tracking files are intentionally excluded from Git.
