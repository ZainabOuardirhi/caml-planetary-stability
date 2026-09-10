"""ML-vs-MEGNO lead-time analysis entry point."""

import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    print("Lead-time analysis checkpoint:", args.checkpoint)
    print(
        "Use caml.lead_time.compare_ml_megno with the exact MEGNO threshold and "
        "persistence definition recorded for the experiment."
    )


if __name__ == "__main__":
    main()
