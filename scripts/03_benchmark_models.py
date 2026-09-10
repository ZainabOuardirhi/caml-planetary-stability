import argparse
from caml.workflows import run_builtin_benchmark

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--epochs", type=int, default=150)
a = p.parse_args()

print(run_builtin_benchmark(a.config, epochs=a.epochs).to_string(index=False))
