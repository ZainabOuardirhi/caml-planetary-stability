# Evaluation protocol

## Current decision rule

The Transformer emits `P(stable)`.

```text
P(stable) >= 0.897767 -> stable
otherwise             -> unstable
```

Equivalently:

```text
P(unstable) > 0.102233 -> unstable
```

MEGNO predicts instability when:

```text
MEGNO > 3
```

## Matched observation horizon

Classification uses the same observed interval for both methods.

For trajectories with at least 128 samples, both methods receive the first 128 samples, corresponding to 12,800 years.

For shorter non-empty trajectories, both methods use all available samples. The Transformer pads the remaining positions and masks them.

## ROC-AUC comparison

Continuous scores are used:

```text
Transformer = P(unstable)
MEGNO = maximum MEGNO observed in the matched horizon
```

Unstable is treated as the positive class for this comparison.

## Pairwise timing

The pairwise timing population contains systems that satisfy all of:

```text
true label = unstable
Transformer prediction = unstable
MEGNO eventually crosses 3
```

For these systems:

```text
lead_time = t_MEGNO - t_DL
```

## Cumulative experiment

The cumulative analysis evaluates time points:

```text
12,800, 13,800, 14,800, ..., 99,800, 100,000 years
```

At each time, the Transformer uses the most recent 128 observations ending at the current point. Future timesteps are not included in the window.

MEGNO is counted after the first threshold crossing.

The denominator is the number of non-empty true unstable test systems.
