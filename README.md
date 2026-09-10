# CAML Planetary Stability

Research code and analysis for long-term stability prediction in compact three-planet systems from short segments of N-body orbital evolution.

The current study uses a temporal Transformer to predict the final long-term stability label and compares the learned prediction with MEGNO under matched observation horizons.

## Approach

<p align="center">
  <img src="docs/approach_demo.gif" alt="CAML approach overview" width="900">
</p>

<p align="center">
  <i>Overview of the CAML workflow from orbital trajectories to stability prediction.</i>
</p>

## Scientific questions

1. Can the final long-term stability of a compact three-planet system be predicted from a short observed trajectory?
2. Which temporal architecture gives the strongest predictive performance under the same training protocol?
3. How much observed evolution is required before the prediction becomes reliable?
4. How does a learned stability prediction compare with the first MEGNO instability crossing?
5. Does the relative timing change between early and late instabilities?

## Label and probability convention

```text
0 = unstable
1 = stable
```

The network output is:

```text
P(stable) = sigmoid(logit)
P(unstable) = 1 - P(stable)
```

The final decision threshold used in the current matched-horizon analysis is:

```text
P(stable) >= 0.897767  -> stable
P(stable) <  0.897767  -> unstable
```

The same boundary written as an instability probability is:

```text
P(unstable) > 0.102233 -> unstable
```

This is one threshold, expressed in two equivalent probability conventions.

## Input representation

For each of three planets, the temporal state contains:

```text
a, e, i, Omega, omega, M
```

This gives 18 orbital features. The selected checkpoint additionally uses:

```text
MEGNO
Lyapunov exponent
m1, m2, m3
```

The masses are appended to every timestep after scaling.

Current input dimension:

```text
18 orbital + MEGNO + Lyapunov + 3 masses = 23
```

## Temporal convention

```text
1 timestep = 100 physical years
window size = 128 timesteps
observation horizon = 12,800 years
```

The selected attention Transformer has:

```text
d_model = 128
heads = 4
encoder layers = 4
feed-forward dimension = 256
dropout = 0.1
```

## Current evaluation protocol

### Matched-horizon classification

The main classification comparison uses the same observed information for both methods.

For systems with at least 128 observations:

```text
first 12,800 years
        |
        +--> Transformer -> final stability label
        |
        +--> MEGNO > 3?  -> final stability label
```

For shorter non-empty systems, all available observations are used. The Transformer pads and masks the missing positions. MEGNO is evaluated over the same available interval.

The reference label is always the final long-term simulation label.

### Timing comparison

Timing is treated as a separate question.

For true unstable systems that the Transformer predicts correctly and for which MEGNO eventually crosses 3:

```text
lead time = t_MEGNO - t_DL
```

Positive lead means the Transformer prediction occurs before the MEGNO crossing. Negative lead means MEGNO crosses first.

### Cumulative detection

The cumulative experiment starts at 12,800 years and continues to 100,000 years in 1,000-year increments.

At each evaluation time, the Transformer receives only data available up to that time. Because the checkpoint was trained with 128-step windows, later evaluations use the most recent 128 observations ending at the current time.

A system remains counted after its first detection.

## Main matched-horizon results

Test population: 9,999 non-empty systems.

| Method | Accuracy | ROC-AUC |
|---|---:|---:|
| Transformer | 0.8878 | 0.9431 |
| MEGNO | 0.7329 | 0.8654 |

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

The AUC comparison uses continuous scores on the same horizon:

```text
Transformer score = P(unstable)
MEGNO score = maximum observed MEGNO
```

## Timing result

Pairwise population:

```text
true unstable
AND Transformer correctly predicts unstable
AND MEGNO eventually crosses 3
```

Current result:

| Quantity | Value |
|---|---:|
| Pairwise systems | 6,707 |
| Transformer earlier | 1,614 |
| Transformer earlier | 24.06% |
| MEGNO earlier | 5,084 |
| MEGNO earlier | 75.80% |
| Same time | 9 |
| Median lead | -8,300 years |
| Mean lead | -1,430 years |

The overall timing result does not imply that the Transformer is generally earlier than MEGNO. Its main advantage is predictive classification at a short observation horizon. Timing becomes more interesting for late MEGNO crossings.

## Early and late regimes

Using tertiles of the MEGNO crossing time in the pairwise population:

| Regime | N | Median lead | Transformer earlier | MEGNO earlier |
|---|---:|---:|---:|---:|
| Early | 2,309 | -12,100 years | 0.00% | 99.87% |
| Late | 2,218 | +7,800 years | 72.77% | 27.01% |

This supports a more specific interpretation: MEGNO is dominant for early crossings, while the learned model can precede MEGNO for a substantial fraction of later crossings.

## Temporal architecture benchmark

The development benchmark compares recurrent, convolutional and Transformer-based temporal architectures using the same data split and optimization protocol.

| Model | ROC-AUC | AP | Accuracy |
|---|---:|---:|---:|
| TCN | 0.935 | 0.980 | 0.860 |
| GRU | 0.931 | 0.979 | 0.851 |
| InceptionTime | 0.933 | 0.979 | 0.859 |
| Informer | 0.932 | 0.978 | 0.865 |
| Pyraformer | 0.936 | 0.980 | 0.876 |
| FEDformer | 0.556 | 0.821 | 0.771 |
| Autoformer | 0.930 | 0.737 | 0.863 |
| Transformer | 0.939 | 0.981 | 0.871 |
| Transformer + Attention | 0.943 | 0.982 | 0.875 |

The exact reported table is stored in `results/tables/benchmark_architectures.csv`.

The external model adapters used during development are retained under `src/caml/models/external/`. The upstream Informer, Pyraformer, Autoformer and FEDformer repositories are not copied into this project.

## Chaos-indicator ablation

The analysis also evaluates combinations of orbital features and chaos indicators:

```text
C = orbital features
M = MEGNO
L = Lyapunov
P = PACFI
D = PseudoDiffExpo
```

The reported ablation table is stored in:

`results/tables/chaos_indicator_ablation.csv`

The current downstream checkpoint uses `C + M + L`.

## Repository structure

```text
caml-planetary-stability/
├── configs/
├── data/
├── checkpoints/
├── docs/
├── notebooks/
│   ├── analysis/
│   ├── benchmark/
│   └── legacy/
├── results/
│   ├── figures/
│   └── tables/
├── scripts/
├── src/caml/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── analysis/
│   └── plots/
└── tests/
```


## Public notebooks

The repository contains one focused notebook per analysis task.

```text
notebooks/
├── 00_dataset_overview.ipynb
├── 01_train_transformer.ipynb
├── 02_model_benchmark.ipynb
├── 03_chaos_indicator_ablation.ipynb
├── 04_prefix_reliability.ipynb
├── 05_matched_horizon_comparison.ipynb
├── 06_auc_comparison.ipynb
├── 07_lead_time_analysis.ipynb
├── 08_cumulative_detection.ipynb
└── 09_results_figures.ipynb
```

The notebooks contain only experiment setup, function calls and visualization. The reusable implementation lives under `src/caml/`.

Development notebooks, scratch analyses and server history are intentionally excluded from the public repository.

## Source code

```text
src/caml/
├── data/
├── models/
├── training/
├── evaluation/
├── analysis/
├── plots/
└── workflows.py
```

`src/caml/workflows.py` provides the high-level functions used by both notebooks and command-line scripts.

## Command-line entry points

```text
scripts/00_validate_data.py
scripts/01_export_splits.py
scripts/02_train_transformer.py
scripts/03_benchmark_models.py
scripts/04_chaos_ablation.py
scripts/05_prefix_reliability.py
scripts/06_matched_horizon.py
scripts/07_auc_comparison.py
scripts/08_lead_time_analysis.py
scripts/09_cumulative_detection.py
scripts/10_generate_figures.py
scripts/11_attention_analysis.py
```

## Checkpoint

The current downstream analyses use:

```text
checkpoints/Megno-Lyapunov_TransformerAttn_best.pt
```

The checkpoint is small enough for standard Git tracking in the current project setup.

## Tracked results

The repository includes the numerical summary tables used during manuscript preparation and the current result figures under:

```text
results/tables/
results/figures/
```

Generated intermediate predictions remain under `results/generated/` and are not committed by default.

## Reproducibility note

The selected checkpoint must be evaluated with the preprocessing used during training. The current pipeline preserves the original per-system temporal normalization for checkpoint compatibility. Because those statistics are computed before window selection, a strict causal prefix claim requires a future retraining experiment with causal or training-only normalization.

See `docs/reproducibility_notes.md` for details.

## Publication status

This repository is being prepared to accompany the CAML planetary-stability study. Final numerical tables should be regenerated from the frozen dataset, split and checkpoint before the public release.
