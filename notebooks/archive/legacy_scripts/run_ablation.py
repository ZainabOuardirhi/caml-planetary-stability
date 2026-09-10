"""Chaos-indicator feature-ablation entry point."""

import argparse
from itertools import combinations

INDICATORS = {
    "M": "megno",
    "L": "lyapunov",
    "P": "PACFI",
    "D": "PseudoDiffExpo",
}


def configurations():
    yield "C", []
    keys = list(INDICATORS)
    for r in range(1, len(keys) + 1):
        for combo in combinations(keys, r):
            name = "C+" + "+".join(combo)
            yield name, [INDICATORS[k] for k in combo]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    print("Feature configurations:")
    for name, features in configurations():
        print(f"  {name:12s} -> {features}")

    print(
        "\nThis script is intentionally a thin experiment registry. "
        "Call the same training routine for every configuration so that the split, "
        "architecture, optimization, and evaluation protocol remain identical."
    )


if __name__ == "__main__":
    main()
