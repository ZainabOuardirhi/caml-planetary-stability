import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()

    path = Path(args.checkpoint)
    print("path:", path.resolve())
    print("size MB:", path.stat().st_size / 1024 / 1024)

    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        print("top-level keys:", sorted(obj.keys()))
        state = obj.get("model_state", obj)
    else:
        state = obj

    print("state entries:", len(state))
    for key in list(state.keys())[:10]:
        value = state[key]
        shape = tuple(value.shape) if hasattr(value, "shape") else type(value)
        print(key, shape)


if __name__ == "__main__":
    main()
