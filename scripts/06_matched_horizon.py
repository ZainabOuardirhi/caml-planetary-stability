import argparse
from caml.workflows import run_matched_horizon

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
a = p.parse_args()

_, metrics = run_matched_horizon(a.config)
print(metrics.to_string(index=False))
