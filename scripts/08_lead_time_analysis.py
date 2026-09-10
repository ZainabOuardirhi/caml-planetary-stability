import argparse
from caml.workflows import lead_time_analysis

p = argparse.ArgumentParser()
p.add_argument(
    "--predictions",
    default="results/generated/matched_horizon/matched_horizon_predictions.csv",
)
a = p.parse_args()

_, summary, regimes, bounds = lead_time_analysis(a.predictions)
print(summary.to_string(index=False))
print()
print(regimes.to_string(index=False))
print(f"\nMEGNO tertile boundaries: {bounds}")
