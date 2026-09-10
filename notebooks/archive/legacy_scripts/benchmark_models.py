"""Temporal-model benchmark registry.

All models should be trained/evaluated with the same split, feature set, window size,
optimizer and label convention.
"""

import argparse

MODELS = [
    "tcn",
    "gru",
    "inceptiontime",
    "transformerattn",
    "informer",
    "pyraformer",
    "autoformer",
    "fedformer",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODELS,
        choices=MODELS,
    )
    args = parser.parse_args()

    print("Requested benchmark models:")
    for name in args.models:
        print(" -", name)

    print(
        "\nExternal Transformer baselines require the corresponding upstream "
        "repositories. Configure them with CAML_*_ROOT variables or place them under "
        "third_party/repos/. See third_party/README.md."
    )


if __name__ == "__main__":
    main()
