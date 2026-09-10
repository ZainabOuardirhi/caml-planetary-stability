"""Trajectory-level attention analysis.

The detailed development implementation remains in
notebooks/analysis/M_Pacfi_clean_experiments.ipynb.

This entry point is intentionally small until the final paper definition of
the attention aggregation statistic is frozen.
"""

from pathlib import Path


def main():
    notebook = Path("notebooks/analysis/M_Pacfi_clean_experiments.ipynb")
    print("Attention analysis source:")
    print(notebook.resolve())
    print("Freeze the final aggregation rule before moving this analysis into the core package.")


if __name__ == "__main__":
    main()
