# Figures

Main current figures:

```text
transformer_confusion_matrix.png
megno_confusion_matrix.png
matched_horizon_metric_comparison.png
stability_probability_128.png
timing_hexbin.png
lead_time_histogram.png
early_late_boxplot.png
cumulative_instability_detection.png
```

The cumulative plot included here is the latest computed figure. The plotting function in `src/caml/plots/temporal.py` explicitly adds `12,800` as the first x-axis tick when the curve is regenerated.

The `exploratory/` directory contains prefix-analysis figures that were useful during protocol development. They should not be interpreted as the final decision-threshold analysis.
