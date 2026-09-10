# CAML Planetary Stability

Research code and analysis for long-term stability prediction in compact three-planet systems from short segments of N-body orbital evolution.

The current study uses a temporal Transformer to predict the final long-term stability label and compares the learned prediction with MEGNO under matched observation horizons.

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

## Analysis entry points

The repository keeps both the current research notebook and reusable scripts.

```text
notebooks/analysis/M_Pacfi_clean_experiments.ipynb
scripts/06_matched_horizon.py
scripts/07_auc_comparison.py
scripts/08_lead_time_analysis.py
scripts/09_cumulative_detection.py
scripts/10_generate_figures.py
```

The direct code export from the analysis notebook is also kept in:

`notebooks/legacy/M_Pacfi_clean_experiments_export.py`

This file is for traceability. The scripts under `scripts/` are the clearer entry points for reproduction.

## Benchmark entry points

```text
scripts/03_benchmark_models.py
results/tables/benchmark_architectures.csv
src/caml/models/baselines.py
src/caml/models/external/
```

The original benchmark notebooks that exist in the CAML working directory can be copied into the repository with:

```bash
bash scripts/import_server_history.sh
```

The import script only copies a fixed list of notebooks, model adapters, result CSVs and figures. It does not copy the parquet dataset or checkpoint directories.

## Checkpoint

Expected file:

```text
checkpoints/Megno-Lyapunov_TransformerAttn_best.pt
```

To stage the checkpoint from the current CAML server layout:

```bash
bash scripts/stage_checkpoint.sh
```

Check its size before pushing:

```bash
ls -lh checkpoints/Megno-Lyapunov_TransformerAttn_best.pt
```

GitHub rejects individual files above 100 MB. If the checkpoint is larger, use Git LFS or attach it to a release instead of committing it directly.

## Data

The full trajectory dataset is not included in this repository.

Expected local inputs:

```text
Dataset/dataset_ALL_CHAOS/paramXXXXXXX.parquet
Dataset/EvolutionParquet/label.csv
CI1 1_fixed.csv
```

See `data/README.md`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Create a local configuration:

```bash
cp configs/paths.example.yaml configs/paths.local.yaml
```

Edit only the local file. It is ignored by Git.

## Reproducing the main analyses

Validate paths and metadata:

```bash
python scripts/00_validate_data.py --config configs/paths.local.yaml
```

Export the deterministic split:

```bash
python scripts/01_export_splits.py --config configs/paths.local.yaml
```

Run the matched-horizon comparison:

```bash
python scripts/06_matched_horizon.py --config configs/paths.local.yaml
```

Compute the AUC comparison:

```bash
python scripts/07_auc_comparison.py --config configs/paths.local.yaml
```

Run the lead-time analysis:

```bash
python scripts/08_lead_time_analysis.py --config configs/paths.local.yaml
```

Run cumulative detection:

```bash
python scripts/09_cumulative_detection.py --config configs/paths.local.yaml
```

Regenerate figures from saved result tables:

```bash
python scripts/10_generate_figures.py
```

## Reproducibility note

The selected checkpoint must be evaluated with the preprocessing used during its training. In the current notebook, temporal features are normalized per system before selecting the temporal window, and mass scaling is computed from the full filtered metadata table.

This reproduces the existing checkpoint, but the temporal normalization is not strictly causal for prefix-only inference because statistics can depend on later trajectory values. This point is documented in `docs/reproducibility_notes.md` and should be addressed before making a strict online-prediction claim.

## Publication status

The repository is intended to accompany the CAML planetary-stability study. Numerical tables marked as reported values should be regenerated from the final frozen dataset, split and checkpoint before public release.

No software license is included yet. Choose a license only after the publication and project IP conditions are settled.
