import argparse
from caml.workflows import run_cumulative_detection

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
a = p.parse_args()

_, curve = run_cumulative_detection(a.config)
print(curve.head().to_string(index=False))
print()
print(curve.tail().to_string(index=False))
