# Short-horizon prediction of long-term planetary stability

This repository contains the evaluation pipeline used to study long-term stability prediction in compact three-planet systems with a temporal Transformer.

The current checkpoint uses orbital evolution, MEGNO, Lyapunov information, and planetary masses. The main evaluation asks whether the final long-term stability label can be predicted from a short observed segment of the dynamical evolution.

## Scientific question

For a compact three-planet system, how much information about the final stability outcome is already present in the early orbital evolution?

The main comparison uses the same observed interval for the learned model and for a MEGNO threshold baseline.

- Ground truth: final label from the long-term N-body simulation
- Stable label: `1`
- Unstable label: `0`
- Temporal sampling: 100 years per timestep
- Transformer window: 128 timesteps, corresponding to 12,800 years
- Transformer output: `P(stable)`
- Final decision boundary: `P(stable) >= 0.897767` predicts stable
- Equivalent instability boundary: `P(unstable) > 0.102233` predicts unstable
- MEGNO baseline: `MEGNO > 3` predicts unstable

The stability and instability values above are one decision boundary written in two equivalent probability conventions.

## Input representation

Each timestep contains the orbital elements of three planets:

`a, e, i, Omega, omega, M`

for each planet, together with:

- MEGNO
- Lyapunov indicator
- three planetary masses appended to every timestep

The current checkpoint therefore uses 23 input features per timestep.

## Model

The current model is an attention-based Transformer with:

- model dimension: 128
- attention heads: 4
- encoder layers: 4
- feed-forward dimension: 256
- dropout: 0.1
- input window: 128 timesteps

The checkpoint used in the current analysis is:

`Megno-Lyapunov_TransformerAttn_best.pt`

The checkpoint itself is not included in this repository.

## Matched-horizon evaluation

For the principal comparison, the Transformer and MEGNO use the same available observation interval.

For trajectories with at least 128 observations:

- Transformer: one prediction from observations 1 to 128
- MEGNO: threshold crossing evaluated only within observations 1 to 128

For shorter non-empty trajectories:

- all available observations are used
- the Transformer input is padded and masked
- MEGNO is evaluated over the same available interval

Both predictions are compared with the final long-term simulation label.

Current matched-horizon test results over 9,999 non-empty systems:

| Method | Accuracy |
|---|---:|
| Transformer | 0.8878 |
| MEGNO threshold | 0.7329 |

Transformer confusion matrix, rows and columns ordered as `[unstable, stable]`:

```text
[[6994,  746],
 [ 376, 1883]]
```

MEGNO confusion matrix under the same observed horizon:

```text
[[5160, 2580],
 [  91, 2168]]
```

These values correspond to the current working analysis and should be regenerated from the released data and checkpoint before the archival publication release.

## Timing analysis

A separate timing analysis is used only after the matched-horizon classification experiment.

For true unstable systems correctly identified as unstable by both methods:

- `t_DL` is the Transformer decision time at the end of the observed interval, at most 12,800 years
- `t_MEGNO` is the first later or earlier crossing of `MEGNO > 3` in the available trajectory
- lead time is `t_MEGNO - t_DL`
- positive lead means the Transformer predicts instability before the MEGNO crossing
- negative lead means MEGNO crosses first

Current pairwise population: 6,707 systems.

- Transformer earlier: 24.06%
- MEGNO earlier: 75.80%
- same time: 9 systems
- median lead: approximately -8,300 years

This timing result and the matched-horizon classification result answer different questions. The first measures when an instability signal appears. The second measures how well the final long-term label can be inferred from the same short observation interval.

## Cumulative detection analysis

The cumulative analysis follows the fraction of true unstable systems detected between 12,800 and 100,000 years.

Evaluation times are spaced by 1,000 years.

For the Transformer, each evaluation after 12,800 years uses the most recent 128 observations ending at the current evaluation time. No timestep after the current evaluation time is included in the model window.

For MEGNO, a system enters the cumulative count after its first `MEGNO > 3` crossing.

The script is available at:

`scripts/run_cumulative_detection.py`

## Important preprocessing note

The current checkpoint was trained with per-system normalization. In the original pipeline, the mean and standard deviation are computed from the available full trajectory before the temporal window is selected.

This keeps evaluation consistent with the trained checkpoint, but it means a strict causal interpretation of a prefix-only experiment requires care because future trajectory statistics can influence normalization.

For a publication-quality causal early-prediction claim, a retrained version should use either:

1. normalization statistics learned from the training set only, or
2. normalization computed only from the observations available at the prediction time.

The repository keeps the current checkpoint-compatible pipeline and documents this point explicitly.

## Repository structure

```text
caml-planetary-stability/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── configs/
│   └── paths.example.json
├── data/
│   └── README.md
├── checkpoints/
│   └── README.md
├── docs/
│   ├── evaluation_protocol.md
│   └── reproducibility_notes.md
├── notebooks/
│   └── final_evaluation.ipynb
├── results/
│   ├── README.md
│   └── matched_horizon_metrics.csv
├── scripts/
│   ├── run_matched_horizon.py
│   └── run_cumulative_detection.py
└── src/
    └── caml_stability/
        ├── __init__.py
        ├── data.py
        ├── evaluation.py
        ├── metrics.py
        └── model.py
```

## Data layout

The data are not included. The expected layout is described in `data/README.md`.

Each system is stored as a parquet trajectory and identified from the numeric part of `runstring`.

## Installation

Create a dedicated environment and install the repository:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Copy the example path configuration:

```bash
cp configs/paths.example.json configs/paths.json
```

Then edit the local paths in `configs/paths.json`.

## Reproducing the main analyses

Matched-horizon classification:

```bash
python scripts/run_matched_horizon.py --config configs/paths.json
```

Cumulative detection:

```bash
python scripts/run_cumulative_detection.py --config configs/paths.json
```

Results are written to the configured results directory.

## Evaluation notebook

`notebooks/final_evaluation.ipynb` is the publication-oriented notebook focused on the matched-horizon and cumulative analyses. Exploratory notebooks with superseded threshold experiments are intentionally not included in the public repository.

## Release note

No software license is included yet. Add a license once the intended publication and reuse terms are decided.
