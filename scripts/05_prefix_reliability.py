import argparse
from caml.workflows import run_prefix_reliability

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
a = p.parse_args()

_, summary = run_prefix_reliability(a.config)
print(summary.to_string(index=False))
