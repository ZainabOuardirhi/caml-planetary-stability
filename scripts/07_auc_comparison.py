import argparse
from caml.workflows import auc_comparison

p = argparse.ArgumentParser()
p.add_argument(
    "--predictions",
    default="results/generated/matched_horizon/matched_horizon_predictions.csv",
)
a = p.parse_args()

print(auc_comparison(
    a.predictions,
    "results/generated/matched_horizon/auc_comparison.csv",
).to_string(index=False))
