"""Prefix-analysis entry point.

The reusable prefix probability computation is implemented in caml.lead_time.
This script is a starting point for reproducing Figures 10-11 of the report.
"""

import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    print("Prefix analysis checkpoint:", args.checkpoint)
    print(
        "Evaluate P(unstable) at the configured prefix lengths, then aggregate "
        "median/IQR and class-conditional false-alarm/miss rates."
    )


if __name__ == "__main__":
    main()
