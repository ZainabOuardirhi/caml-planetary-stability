import argparse
from caml.workflows import dataset_overview

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
a = p.parse_args()

summary, metadata, missing = dataset_overview(a.config)
print(summary.to_string(index=False))
print(f"\nUsable systems: {len(metadata)}")
print(f"Missing parquet files: {len(missing)}")
