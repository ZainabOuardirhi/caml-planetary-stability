# Reproducibility notes

## Split

The current experiment uses the historical deterministic split:

```text
train: sample 80% with random_state = 123
validation/test: split the remaining 20% with random_state = 456
```

The final release should also commit the exact runstring lists for train, validation and test.

## Mass scaling

For compatibility with the existing checkpoint, the current notebook computes the mass mean and standard deviation from the complete filtered metadata table.

This should not be silently changed when reproducing the current checkpoint.

## Temporal normalization

Temporal features are z-score normalized per system before a temporal window is extracted.

For a strict online or causal prefix claim, this is a limitation because normalization statistics can depend on values later in the trajectory.

The current code preserves checkpoint-compatible preprocessing. A future causal retraining experiment should estimate normalization from training data only, or from the observations available at the prediction time.

## Short trajectories

Non-empty trajectories shorter than 128 samples are retained. They are padded to 128 and the artificial positions are masked.

Empty trajectories have no temporal information and are excluded from the matched-horizon evaluation.

## Historical analyses

The development notebook contains superseded threshold experiments. The current protocol is identified explicitly in the README and in the final analysis scripts.
