import argparse
from caml.workflows import run_chaos_ablation

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--ablation-config", default="configs/ablation.yaml")
p.add_argument("--epochs", type=int, default=150)
a = p.parse_args()

print(run_chaos_ablation(
    a.config,
    ablation_config=a.ablation_config,
    epochs=a.epochs,
).to_string(index=False))
