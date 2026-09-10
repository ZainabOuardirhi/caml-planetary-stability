# Code map

## Data

`src/caml/data/io.py`
- labels and masses
- run ID parsing
- parquet path mapping

`src/caml/data/preprocessing.py`
- per-system temporal normalization
- mass scaling
- padding and masks
- physical time axis

`src/caml/data/splits.py`
- deterministic train, validation and test split

`src/caml/data/dataset.py`
- PyTorch parquet window dataset
- fixed-window collation

## Models

`src/caml/models/transformer.py`
- vanilla Transformer
- attention-exposing Transformer used by the selected checkpoint

`src/caml/models/baselines.py`
- TCN
- GRU
- InceptionTime

`src/caml/models/external/`
- development adapters for Informer, Pyraformer, Autoformer and FEDformer

## Training

`src/caml/training/losses.py`
- focal loss
- weighted BCE helper

`src/caml/training/engine.py`
- shared training and validation loop
- AdamW and cosine scheduling
- checkpoint saving

## Evaluation

`src/caml/evaluation/metrics.py`
- accuracy, ROC-AUC, AP and confusion matrix
- explicit stable and unstable probability conventions

`src/caml/evaluation/inference.py`
- first-window inference
- fixed-window inference
- MEGNO threshold prediction

## Analyses

`src/caml/analysis/prefix.py`
- probability by observed duration
- prefix reliability summaries

`src/caml/analysis/lead_time.py`
- MEGNO crossing time
- pairwise lead time
- early and late regimes

`src/caml/analysis/cumulative.py`
- cumulative detection curves

## Main scripts

`00_validate_data.py`
checks paths, columns and metadata.

`01_export_splits.py`
writes exact deterministic split files.

`02_train_transformer.py`
trains the selected architecture with the current report configuration.

`03_benchmark_models.py`
runs the built-in temporal benchmark and exposes hooks for the external adapters.

`04_chaos_ablation.py`
runs feature-set configurations listed in `configs/ablation.yaml`.

`05_prefix_reliability.py`
evaluates model confidence as observed duration increases.

`06_matched_horizon.py`
computes the 12,800-year Transformer vs MEGNO classification comparison.

`07_auc_comparison.py`
computes matched-horizon continuous-score ROC-AUC.

`08_lead_time_analysis.py`
builds the 6,707-system pairwise timing population when the current reported data are reproduced.

`09_cumulative_detection.py`
evaluates cumulative detection between 12,800 and 100,000 years.

`10_generate_figures.py`
replots saved result tables.

`11_attention_analysis.py`
provides the entry point for trajectory-level probability, MEGNO and attention analysis.

`import_server_history.sh`
copies the original benchmark notebooks, analysis notebooks and selected historical figures from the parent CAML working directory when they are present.

`stage_checkpoint.sh`
copies the current selected checkpoint into `checkpoints/`.
