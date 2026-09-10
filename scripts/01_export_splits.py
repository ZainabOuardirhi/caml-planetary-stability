import argparse
from pathlib import Path

from _common import load_paths, prepare_metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_paths(args.config)
    _, _, train, val, test, _, _ = prepare_metadata(cfg)

    out = Path("results/generated/splits")
    out.mkdir(parents=True, exist_ok=True)

    train.to_csv(out / "train_systems.csv", index=False)
    val.to_csv(out / "validation_systems.csv", index=False)
    test.to_csv(out / "test_systems.csv", index=False)

    print(out.resolve())


if __name__ == "__main__":
    main()
