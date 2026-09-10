import argparse
from pathlib import Path

from _common import load_paths, prepare_metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_paths(args.config)
    for key in ["parquet_dir", "labels_path", "masses_path", "checkpoint_path"]:
        path = Path(cfg[key])
        print(f"{key}: {path}  exists={path.exists()}")

    metadata, missing, train, val, test, _, _ = prepare_metadata(cfg)
    print(f"filtered systems: {len(metadata)}")
    print(f"missing parquet: {len(missing)}")
    print(f"train: {len(train)}")
    print(f"validation: {len(val)}")
    print(f"test: {len(test)}")


if __name__ == "__main__":
    main()
