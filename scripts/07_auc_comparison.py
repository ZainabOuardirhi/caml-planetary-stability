import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        default="results/generated/matched_horizon/matched_horizon_predictions.csv",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.predictions)
    y_unstable = (frame["label"] == 0).astype(int)

    auc_dl = roc_auc_score(y_unstable, frame["p_unstable"])
    auc_megno = roc_auc_score(y_unstable, frame["max_megno_observed"])

    out = pd.DataFrame(
        {
            "method": ["Transformer", "MEGNO"],
            "roc_auc_unstable": [auc_dl, auc_megno],
        }
    )

    output = Path("results/generated/matched_horizon/auc_comparison.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
