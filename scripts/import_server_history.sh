#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CAML_PARENT="$(cd "$ROOT/.." && pwd)"

mkdir -p "$ROOT/notebooks/benchmark"
mkdir -p "$ROOT/notebooks/legacy"
mkdir -p "$ROOT/results/figures/legacy"
mkdir -p "$ROOT/results/tables/legacy"
mkdir -p "$ROOT/src/caml/models/external/development"

copy_if_exists () {
    local src="$1"
    local dst="$2"
    if [[ -f "$src" ]]; then
        cp "$src" "$dst"
        echo "copied: $(basename "$src")"
    fi
}

copy_if_exists "$CAML_PARENT/benchmark.ipynb" "$ROOT/notebooks/benchmark/benchmark.ipynb"
copy_if_exists "$CAML_PARENT/benchmark_saved.ipynb" "$ROOT/notebooks/benchmark/benchmark_saved.ipynb"
copy_if_exists "$CAML_PARENT/benchmark_saved copy.ipynb" "$ROOT/notebooks/benchmark/benchmark_saved_copy.ipynb"

copy_if_exists "$CAML_PARENT/M_Pacfi.ipynb" "$ROOT/notebooks/legacy/M_Pacfi.ipynb"
copy_if_exists "$CAML_PARENT/M_Pacfi_clean_experiments.ipynb" "$ROOT/notebooks/analysis/M_Pacfi_clean_experiments_server.ipynb"

for f in \
    autoformer_classifier.py \
    fedformer_classifier.py \
    informer_classifier.py \
    informer_embedding.py \
    pyraformer_classifier.py \
    pyraformer_backbone_classifier.py \
    pyraformer_encoder_classifier.py
do
    copy_if_exists "$CAML_PARENT/$f" "$ROOT/src/caml/models/external/development/$f"
done

for f in \
    attention_by_class.png \
    boxplot_p_unstable_by_prefix.png \
    cdf_detection_ml_vs_megno.png \
    lead_time_histogram.png \
    log_hist_detection_ml_vs_megno.png \
    mean_p_unstable_vs_prefix.png \
    ml_vs_megno_detection_histogram.png \
    pr_curve_test.png \
    prefix_error_rates.png \
    prefix_prediction_behavior.png \
    quantile_p_unstable_vs_prefix.png \
    roc_curve_test.png \
    scatter_ml_vs_megno_detection_time.png
do
    copy_if_exists "$CAML_PARENT/$f" "$ROOT/results/figures/legacy/$f"
done

for f in \
    experiment_J_feature_comparison.csv \
    experiment_J_system_descriptors.csv \
    test_runstrings_10000.csv \
    test_systems_10000.csv
do
    copy_if_exists "$CAML_PARENT/$f" "$ROOT/results/tables/legacy/$f"
done

echo
echo "Historical CAML files imported when present."
echo "Review 'git status' before committing."
