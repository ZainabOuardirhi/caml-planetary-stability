import re
from pathlib import Path

import pandas as pd

from caml.constants import LABEL_COL, MASS_COLS, RUNSTRING_COL


def extract_run_id(value):
    stem = Path(str(value)).stem
    digits = re.findall(r"\d+", stem)
    if not digits:
        raise ValueError(f"Cannot extract a numerical run id from {value!r}")
    return int(digits[-1])


def load_labels(path):
    path = Path(path)
    if path.suffix.lower() in {".xls", ".xlsx"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    required = {RUNSTRING_COL, LABEL_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Labels file is missing columns: {sorted(missing)}")

    df = df.dropna(subset=[RUNSTRING_COL, LABEL_COL]).copy()
    values = df[LABEL_COL].astype(int)
    if not set(values.unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected labels: {sorted(values.unique())}")
    df[LABEL_COL] = values
    df["rid"] = df[RUNSTRING_COL].apply(extract_run_id).astype(int)
    return df[[RUNSTRING_COL, LABEL_COL, "rid"]].reset_index(drop=True)


def load_masses(path):
    df = pd.read_csv(path)
    required = {"runstring", *MASS_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Mass file is missing columns: {sorted(missing)}")

    df = df[
        df["runstring"].astype(str).str.match(r"^\d+\.bin$")
    ].copy()
    df["rid"] = df["runstring"].apply(extract_run_id).astype(int)
    return df[["rid", *MASS_COLS]].reset_index(drop=True)


def merge_metadata(labels, masses):
    out = labels.merge(masses, on="rid", how="left")
    return out.dropna(subset=MASS_COLS).reset_index(drop=True)


def runstring_to_parquet_path(runstring, parquet_dir):
    rid = extract_run_id(runstring)
    return Path(parquet_dir) / f"param{rid:07d}.parquet"


def filter_existing_parquets(metadata, parquet_dir):
    metadata = metadata.copy()
    metadata["parquet_file"] = metadata[RUNSTRING_COL].apply(
        lambda r: runstring_to_parquet_path(r, parquet_dir).name
    )
    mask = metadata[RUNSTRING_COL].apply(
        lambda r: runstring_to_parquet_path(r, parquet_dir).exists()
    )
    return metadata[mask].reset_index(drop=True), metadata[~mask].reset_index(drop=True)
