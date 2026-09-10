import argparse
from caml.workflows import train_selected_transformer

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--epochs", type=int, default=150)
a = p.parse_args()

history, checkpoint = train_selected_transformer(a.config, epochs=a.epochs)
print(history.tail().to_string(index=False))
print(f"\nCheckpoint: {checkpoint}")
