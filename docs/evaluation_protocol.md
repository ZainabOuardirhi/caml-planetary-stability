# Evaluation protocol

## Labels

- unstable: 0
- stable: 1

The Transformer sigmoid output is `P(stable)`.

The current decision rule is:

```text
P(stable) >= 0.897767  -> stable
P(stable) <  0.897767  -> unstable
```

The equivalent instability probability boundary is:

```text
P(unstable) > 0.102233 -> unstable
```

These are the same decision boundary.

## Matched observation horizon

The principal benchmark gives the Transformer and MEGNO the same observed segment.

For systems with at least 128 observations:

```text
observations 1 ... 128
          |
          +--> Transformer -> final stability prediction
          |
          +--> MEGNO > 3?  -> final stability prediction
```

The physical duration is 12,800 years.

For a shorter non-empty system, both methods use all available observations.

## MEGNO baseline

Within the matched horizon:

- if any observed MEGNO value exceeds 3, predict unstable
- otherwise predict stable

For ROC-AUC comparisons, the continuous MEGNO score is the maximum MEGNO value reached within the matched horizon.

## Timing analysis

Timing is evaluated separately from matched-horizon classification.

For true unstable systems correctly identified by both methods:

```text
lead_time = t_MEGNO - t_DL
```

- positive: Transformer prediction precedes MEGNO crossing
- negative: MEGNO crosses first

## Cumulative detection

The cumulative curve begins at 12,800 years and is evaluated every 1,000 years through 100,000 years.

At time `tau`:

- the Transformer uses only observations available by `tau`
- the evaluated Transformer window contains the latest 128 observations ending at `tau`
- MEGNO is counted after its first threshold crossing
- a detected system remains counted at all subsequent times
