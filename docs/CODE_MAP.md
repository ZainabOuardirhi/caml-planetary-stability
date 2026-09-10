# Code map

The public notebooks are intentionally thin. Reusable numerical work belongs in `src/caml/`.

## High-level workflows

`src/caml/workflows.py` contains the functions used by the public notebooks and command-line scripts:

- `dataset_overview`
- `train_selected_transformer`
- `run_builtin_benchmark`
- `run_chaos_ablation`
- `run_prefix_reliability`
- `run_matched_horizon`
- `auc_comparison`
- `lead_time_analysis`
- `run_cumulative_detection`

## Core modules

`src/caml/data/`
handles metadata, parquet loading, preprocessing, deterministic splitting and fixed-window datasets.

`src/caml/models/`
contains the selected Transformer, built-in temporal baselines and external benchmark adapters.

`src/caml/training/`
contains losses and the shared training loop.

`src/caml/evaluation/`
contains checkpoint loading, probability conversion, fixed-window inference and classification metrics.

`src/caml/analysis/`
contains prefix summaries, lead-time analysis and cumulative detection utilities.

`src/caml/plots/`
contains reusable plotting functions.

## Notebook mapping

| Notebook | Main workflow |
|---|---|
| `00_dataset_overview.ipynb` | `dataset_overview` |
| `01_train_transformer.ipynb` | `train_selected_transformer` |
| `02_model_benchmark.ipynb` | `run_builtin_benchmark` |
| `03_chaos_indicator_ablation.ipynb` | `run_chaos_ablation` |
| `04_prefix_reliability.ipynb` | `run_prefix_reliability` |
| `05_matched_horizon_comparison.ipynb` | `run_matched_horizon` |
| `06_auc_comparison.ipynb` | `auc_comparison` |
| `07_lead_time_analysis.ipynb` | `lead_time_analysis` |
| `08_cumulative_detection.ipynb` | `run_cumulative_detection` |
| `09_results_figures.ipynb` | tracked result tables and plotting |
