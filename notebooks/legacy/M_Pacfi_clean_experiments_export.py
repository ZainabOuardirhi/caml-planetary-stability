"""Direct code export from M_Pacfi_clean_experiments.ipynb.
Kept for research provenance. It includes historical cells and is not the recommended command-line entry point.
"""


# ===== Notebook code cell 2 =====
import os
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    auc
)

from tqdm.auto import tqdm

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)

# Paths from the current CAML notebook
PARQUET_DIR = "/path/to/CAML/Dataset/dataset_ALL_CHAOS"
LABELS_PATH = "/path/to/CAML/Dataset/EvolutionParquet/label.csv"
MASSES_CSV_PATH = "/path/to/CAML/CI1 1_fixed.csv"
CHECKPOINT_PATH = "/path/to/CAML/ckpts_bench/Megno-Lyapunov_TransformerAttn_best.pt"

RUNSTRING_COL = "runstring"
LABEL_COL = "charline_stability"
MASS_COLS = ["m1", "m2", "m3"]

BASE_FEATURES = [
    "a1","e1","i1","Omega1","omega1","M1",
    "a2","e2","i2","Omega2","omega2","M2",
    "a3","e3","i3","Omega3","omega3","M3",
]
FEATURES_COLS = BASE_FEATURES + ["megno", "lyapunov"]

UNSTABLE = 0
STABLE = 1

WINDOW_SIZE = 128
STRIDE = 1
YEARS_PER_TIMESTEP = 100

# Current report definition
MEGNO_THRESHOLD = 3.0
MEGNO_CONSECUTIVE = 1

PREFIX_LENGTHS = [1, 5, 10, 20, 30, 40, 50, 64, 80, 96, 112, 128]
EARLY_DETECTION_THRESHOLDS = np.arange(0.50, 0.951, 0.05)

# These are selected later from validation
MIN_RELIABLE_PREFIX = None
DL_DETECTION_THRESHOLD = None

RESULT_DIR = Path("./final_consistent_evaluation")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
print("Temporal features:", len(FEATURES_COLS))
print("Total model input:", len(FEATURES_COLS) + len(MASS_COLS))

# ===== Notebook code cell 4 =====
def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_all(42)


def extract_rid_any(value):
    stem = Path(str(value)).stem
    digits = re.findall(r"\d+", stem)
    if not digits:
        raise ValueError(f"Cannot extract run id from {value!r}")
    return int(digits[-1])


def load_labels(path):
    if str(path).lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    keep = [RUNSTRING_COL, LABEL_COL]
    missing = set(keep) - set(df.columns)
    if missing:
        raise ValueError(f"Labels missing columns: {missing}")

    df = df.dropna(subset=keep).copy()
    raw = df[LABEL_COL].astype(int)

    if not set(raw.unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected labels: {sorted(raw.unique())}")

    # Final convention: 1=stable, 0=unstable
    df[LABEL_COL] = raw.astype(np.float32)
    return df[keep].reset_index(drop=True)


def runstring_to_parquet_path(runstring, parquet_dir=PARQUET_DIR):
    rid = extract_rid_any(runstring)
    return Path(parquet_dir) / f"param{rid:07d}.parquet"


labels_df = load_labels(LABELS_PATH)
labels_df["rid"] = labels_df[RUNSTRING_COL].apply(extract_rid_any).astype(int)

raw_mass_df = pd.read_csv(MASSES_CSV_PATH)
raw_mass_df = raw_mass_df[
    raw_mass_df["runstring"].astype(str).str.match(r"^\d+\.bin$")
].copy()
raw_mass_df["rid"] = raw_mass_df["runstring"].apply(extract_rid_any).astype(int)
mass_df = raw_mass_df[["rid"] + MASS_COLS].copy()

metadata_df = labels_df.merge(mass_df, on="rid", how="left")
metadata_df = metadata_df.dropna(subset=MASS_COLS).reset_index(drop=True)

print("Systems before parquet filter:", len(metadata_df))

metadata_df["parquet_file"] = metadata_df[RUNSTRING_COL].apply(
    lambda r: runstring_to_parquet_path(r).name
)
metadata_df["parquet_exists"] = metadata_df[RUNSTRING_COL].apply(
    lambda r: runstring_to_parquet_path(r).exists()
)

missing_parquets = metadata_df[~metadata_df["parquet_exists"]].copy()

metadata_df = (
    metadata_df[metadata_df["parquet_exists"]]
    .drop(columns=["parquet_exists"])
    .reset_index(drop=True)
)

print("Systems after parquet filter:", len(metadata_df))
print("Removed missing parquet:", len(missing_parquets))

if len(missing_parquets):
    display(missing_parquets[[RUNSTRING_COL, LABEL_COL, "parquet_file"]])

# Same mass scaling used by the existing experiment/checkpoint
mass_mean = metadata_df[MASS_COLS].mean().to_numpy(np.float32)
mass_std = metadata_df[MASS_COLS].std().to_numpy(np.float32)
mass_std[mass_std < 1e-12] = 1e-12

# Exact current split
train_df = metadata_df.sample(frac=0.8, random_state=123)
rest_df = metadata_df.drop(train_df.index).reset_index(drop=True)

val_df = rest_df.sample(frac=0.5, random_state=456)
test_df = rest_df.drop(val_df.index).reset_index(drop=True)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print("\nSplit sizes:")
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

print("\nClass counts:")
for name, frame in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
    print(name, frame[LABEL_COL].value_counts().sort_index().to_dict())

# ===== Notebook code cell 6 =====
test_systems = test_df[
    [RUNSTRING_COL, "rid", LABEL_COL, "parquet_file"]
].copy()

print("Test systems:", len(test_systems))
print("Unique runstrings:", test_systems[RUNSTRING_COL].nunique())
print("Duplicates:", test_systems[RUNSTRING_COL].duplicated().sum())

display(test_systems.head(20))

test_systems.to_csv(
    RESULT_DIR / "test_systems_exact.csv",
    index=False
)

# ===== Notebook code cell 8 =====
def prepare_sequence(
    df_raw,
    features_cols=FEATURES_COLS,
    stride=STRIDE,
    mass_vec=None,
):
    df_s = df_raw.iloc[::stride].copy()

    x = df_s[features_cols].to_numpy(np.float32)
    x = np.nan_to_num(x)

    if len(x) == 0:
        raise ValueError("Empty trajectory")

    # Same per-system normalization as current notebook
    mu = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1e-8
    x = (x - mu) / std

    if mass_vec is not None:
        m = np.asarray(mass_vec, dtype=np.float32)
        m = (m - mass_mean) / mass_std
        x = np.concatenate(
            [x, np.repeat(m[None, :], len(x), axis=0)],
            axis=1
        )

    if "temps" in df_s.columns:
        times = df_s["temps"].to_numpy()
    else:
        times = np.arange(len(df_s)) * YEARS_PER_TIMESTEP

    megno = df_s["megno"].to_numpy() if "megno" in df_s.columns else None
    return x, times, megno


def pad_to_window(x_np, window_size=WINDOW_SIZE):
    T, D = x_np.shape
    real_length = min(T, window_size)

    xpad = np.zeros((1, window_size, D), dtype=np.float32)
    mask = np.ones((1, window_size), dtype=np.bool_)

    xpad[0, :real_length] = x_np[:real_length]
    mask[0, :real_length] = False

    return xpad, mask, real_length

# ===== Notebook code cell 10 =====
def count_timesteps(df_split, split_name):
    rows = []

    for _, row in tqdm(
        df_split.iterrows(),
        total=len(df_split),
        desc=f"Length audit — {split_name}"
    ):
        path = runstring_to_parquet_path(row[RUNSTRING_COL])
        n_raw = pq.ParquetFile(path).metadata.num_rows
        n_after_stride = len(range(0, n_raw, STRIDE))

        rows.append({
            "runstring": row[RUNSTRING_COL],
            "label": int(row[LABEL_COL]),
            "split": split_name,
            "n_raw_timesteps": n_raw,
            "n_model_timesteps": n_after_stride,
            "physical_duration_years": n_after_stride * YEARS_PER_TIMESTEP,
            "shorter_than_128": n_after_stride < WINDOW_SIZE,
        })

    return pd.DataFrame(rows)


df_lengths = pd.concat(
    [
        count_timesteps(train_df, "train"),
        count_timesteps(val_df, "validation"),
        count_timesteps(test_df, "test"),
    ],
    ignore_index=True
)

window_audit = (
    df_lengths
    .groupby("split")
    .agg(
        n_systems=("runstring", "count"),
        min_timesteps=("n_model_timesteps", "min"),
        median_timesteps=("n_model_timesteps", "median"),
        max_timesteps=("n_model_timesteps", "max"),
        n_shorter_128=("shorter_than_128", "sum"),
    )
)

window_audit["pct_shorter_128"] = (
    100 * window_audit["n_shorter_128"] / window_audit["n_systems"]
)

display(window_audit)

short_systems = df_lengths[
    df_lengths["shorter_than_128"]
].sort_values("n_model_timesteps")

print("Total systems shorter than 128:", len(short_systems))
display(short_systems.head(30))

df_lengths.to_csv(RESULT_DIR / "trajectory_length_audit.csv", index=False)
window_audit.to_csv(RESULT_DIR / "window_audit_summary.csv")

# ===== Notebook code cell 12 =====
if len(short_systems) == 0:
    print("No filtered system has fewer than 128 timesteps.")
else:
    #example = short_systems.iloc[0]
    nonempty_short_systems = short_systems[
        short_systems["n_model_timesteps"] > 0
    ].copy()

    if len(nonempty_short_systems) == 0:
        print("No non-empty system shorter than 128 timesteps.")
    else:
        example = nonempty_short_systems.iloc[0]
    run = example["runstring"]

    source = {
        "train": train_df,
        "validation": val_df,
        "test": test_df,
    }[example["split"]]

    row = source[source[RUNSTRING_COL] == run].iloc[0]

    raw = pq.read_table(
        runstring_to_parquet_path(run),
        memory_map=True
    ).to_pandas()

    x_np, times, megno = prepare_sequence(
        raw,
        mass_vec=row[MASS_COLS].to_numpy(np.float32)
    )

    xpad, mask, real_length = pad_to_window(x_np)

    print("Run:", run)
    print("Real timesteps:", len(x_np))
    print("Input tensor:", xpad.shape)
    print("Unmasked real positions:", int((~mask[0]).sum()))
    print("Masked padded positions:", int(mask[0].sum()))

    assert real_length == len(x_np)
    assert int((~mask[0]).sum()) == real_length
    assert int(mask[0].sum()) == WINDOW_SIZE - real_length

# ===== Notebook code cell 13 =====
length_categories = pd.DataFrame({
    "category": [
        "Empty (0)",
        "Short (1–127)",
        "Full (>=128)"
    ],
    "N": [
        (df_lengths["n_model_timesteps"] == 0).sum(),
        (
            (df_lengths["n_model_timesteps"] > 0)
            & (df_lengths["n_model_timesteps"] < 128)
        ).sum(),
        (df_lengths["n_model_timesteps"] >= 128).sum()
    ]
})

display(length_categories)

# ===== Notebook code cell 14 =====
audit_detailed = (
    df_lengths
    .assign(
        category=np.select(
            [
                df_lengths["n_model_timesteps"] == 0,
                (
                    (df_lengths["n_model_timesteps"] > 0)
                    & (df_lengths["n_model_timesteps"] < 128)
                )
            ],
            [
                "Empty (0)",
                "Short (1–127)"
            ],
            default="Full (>=128)"
        )
    )
    .groupby(["split", "category"])
    .size()
    .unstack(fill_value=0)
)

display(audit_detailed)

# ===== Notebook code cell 16 =====
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)].unsqueeze(0)


class EncoderLayerWithAttn(nn.Module):
    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=256,
        dropout=0.1,
        activation="gelu",
    ):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.act = F.gelu if activation == "gelu" else F.relu

    def forward(self, src, src_key_padding_mask=None):
        attn_out, attn_w = self.self_attn(
            src,
            src,
            src,
            key_padding_mask=src_key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )

        src = self.norm1(src + self.dropout1(attn_out))
        ffn = self.linear2(self.dropout(self.act(self.linear1(src))))
        src = self.norm2(src + self.dropout2(ffn))

        return src, attn_w


class StabilityTransformerWithAttn(nn.Module):
    def __init__(
        self,
        input_dim=23,
        model_dim=128,
        n_heads=4,
        n_layers=4,
        ff_dim=256,
        p_drop=0.1,
    ):
        super().__init__()

        self.in_proj = nn.Linear(input_dim, model_dim)
        self.pos_enc = PositionalEncoding(model_dim)

        self.layers = nn.ModuleList([
            EncoderLayerWithAttn(
                d_model=model_dim,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                dropout=p_drop,
                activation="gelu",
            )
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(model_dim)
        self.head = nn.Linear(model_dim, 1)

    def forward(self, x, key_padding_mask=None, return_attn=False):
        h = self.pos_enc(self.in_proj(x))
        attn_all = []

        for layer in self.layers:
            h, attn_w = layer(
                h,
                src_key_padding_mask=key_padding_mask,
            )
            if return_attn:
                attn_all.append(attn_w)

        if key_padding_mask is not None:
            valid = (~key_padding_mask).unsqueeze(-1)
            lens = valid.sum(dim=1).clamp(min=1).float()
            h_pool = (h * valid).sum(dim=1) / lens
        else:
            h_pool = h.mean(dim=1)

        h_pool = self.norm(h_pool)
        logit = self.head(h_pool).squeeze(1)

        if not return_attn:
            return logit

        attn_last = attn_all[-1]
        importance = attn_last.mean(dim=1).mean(dim=1)

        if key_padding_mask is not None:
            importance = importance.masked_fill(key_padding_mask, 0.0)

        return logit, attn_all, importance


model = StabilityTransformerWithAttn(
    input_dim=len(FEATURES_COLS) + len(MASS_COLS),
    model_dim=128,
    n_heads=4,
    n_layers=4,
    ff_dim=256,
    p_drop=0.1,
).to(device)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

if isinstance(checkpoint, dict) and "model_state" in checkpoint:
    model.load_state_dict(checkpoint["model_state"])
else:
    model.load_state_dict(checkpoint)

model.eval()

print("Model loaded.")
print("Expected input:", model.in_proj.in_features)
print("Current input:", len(FEATURES_COLS) + len(MASS_COLS))

# ===== Notebook code cell 18 =====
"""@torch.no_grad()
def evaluate_first_window(
    model,
    df_split,
    threshold_stable=0.5,
    desc="evaluation",
):
    model.eval()
    rows = []

    for _, row in tqdm(
        df_split.iterrows(),
        total=len(df_split),
        desc=desc
    ):
        run = row[RUNSTRING_COL]
        y_true = int(row[LABEL_COL])

        try:
            raw = pq.read_table(
                runstring_to_parquet_path(run),
                memory_map=True
            ).to_pandas()

            x_np, times, megno = prepare_sequence(
                raw,
                mass_vec=row[MASS_COLS].to_numpy(np.float32)
            )

            xpad, mask, real_length = pad_to_window(x_np)

            x_t = torch.tensor(xpad, dtype=torch.float32, device=device)
            m_t = torch.tensor(mask, dtype=torch.bool, device=device)

            logit = model(x_t, key_padding_mask=m_t)

            p_stable = float(torch.sigmoid(logit).item())
            p_unstable = 1.0 - p_stable
            pred = int(p_stable >= threshold_stable)

            rows.append({
                "runstring": run,
                "label": y_true,
                "n_available_timesteps": len(x_np),
                "n_used_timesteps": real_length,
                "p_stable": p_stable,
                "p_unstable": p_unstable,
                "pred": pred,
                "correct": int(pred == y_true),
                "bad_reason": None,
            })

        except Exception as exc:
            rows.append({
                "runstring": run,
                "label": y_true,
                "n_available_timesteps": np.nan,
                "n_used_timesteps": np.nan,
                "p_stable": np.nan,
                "p_unstable": np.nan,
                "pred": np.nan,
                "correct": np.nan,
                "bad_reason": str(exc)[:200],
            })

    return pd.DataFrame(rows)


df_val_probs = evaluate_first_window(
    model,
    val_df,
    threshold_stable=0.5,
    desc="Validation probabilities"
)

df_test_probs = evaluate_first_window(
    model,
    test_df,
    threshold_stable=0.5,
    desc="Test probabilities"
)

print("Validation valid:", df_val_probs["p_stable"].notna().sum(), "/", len(df_val_probs))
print("Test valid:", df_test_probs["p_stable"].notna().sum(), "/", len(df_test_probs))"""

# ===== Notebook code cell 19 =====
# ============================================================
# ORIGINAL CLASSIFICATION PIPELINE FROM M_Pacfi.ipynb
# ============================================================

from sklearn.metrics import auc

BATCH_SIZE = 16
NUM_WORKERS = 4


class ParquetSequenceDataset(Dataset):
    def __init__(
        self,
        df,
        parquet_dir,
        features,
        stride=1,
        mass_cols=None,
        mass_mean=None,
        mass_std=None
    ):
        self.df = df.reset_index(drop=True)
        self.parquet_dir = Path(parquet_dir)
        self.features = features
        self.stride = stride
        self.mass_cols = mass_cols or []
        self.mass_mean = mass_mean
        self.mass_std = mass_std

    def __len__(self):
        return len(self.df)

    def _run_to_file(self, runstring):
        rid = int(Path(runstring).stem)
        return self.parquet_dir / f"param{rid:07d}.parquet"

    def __getitem__(self, i):
        row = self.df.iloc[i]
        y = float(row[LABEL_COL])

        df = pq.read_table(
            self._run_to_file(row[RUNSTRING_COL]),
            memory_map=True
        ).to_pandas()

        full = df[self.features].to_numpy(np.float32)

        # KEEP SAME BEHAVIOUR AS ORIGINAL TRAINING
        if full.shape[0] == 0:
            full = np.zeros(
                (WINDOW_SIZE, len(self.features)),
                dtype=np.float32
            )

        full = np.nan_to_num(full)

        # Same per-system normalization
        mu = full.mean(0)
        std = full.std(0)
        std[std < 1e-8] = 1e-8
        full = (full - mu) / std

        # Add masses
        if self.mass_cols:
            m = row[self.mass_cols].to_numpy(np.float32)

            if self.mass_mean is not None:
                m = (m - self.mass_mean) / self.mass_std

            full = np.concatenate(
                [
                    full,
                    np.repeat(m[None], len(full), axis=0)
                ],
                axis=1
            )

        T = len(full)

        # SAME RANDOM 128-WINDOW STRATEGY AS ORIGINAL CODE
        if T <= WINDOW_SIZE:
            x = full
        else:
            max_start = T - WINDOW_SIZE
            start = np.random.randint(0, max_start)
            x = full[start:start + WINDOW_SIZE]

        return (
            torch.tensor(x),
            torch.tensor(y),
            row[RUNSTRING_COL]
        )


def collate_pad(batch):
    xs, ys, runs = zip(*batch)

    T = WINDOW_SIZE
    D = xs[0].shape[1]
    B = len(xs)

    xpad = torch.zeros(B, T, D)
    mask = torch.ones(B, T, dtype=torch.bool)

    for i, x in enumerate(xs):
        xpad[i, :x.shape[0]] = x
        mask[i, :x.shape[0]] = False

    return xpad, torch.stack(ys), mask, list(runs)


def make_loader(
    df,
    split,
    parquet_dir,
    features,
    stride,
    batch_size,
    mass_cols=None,
    mass_mean=None,
    mass_std=None
):
    ds = ParquetSequenceDataset(
        df,
        parquet_dir,
        features,
        stride=stride,
        mass_cols=mass_cols,
        mass_mean=mass_mean,
        mass_std=mass_std
    )

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(split == "train"),
        collate_fn=collate_pad,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )


def find_best_threshold(targets, probs):
    precision, recall, thresholds = precision_recall_curve(
        targets,
        probs
    )

    f1 = (
        2 * precision * recall
        / (precision + recall + 1e-9)
    )

    idx = np.argmax(f1)

    return thresholds[idx]


def evaluate_on_loader(
    model,
    loader,
    device,
    threshold=None
):
    model.eval()

    all_logits = []
    all_targets = []

    with torch.no_grad():
        for x, y, mask, runs in loader:

            x = x.to(device)
            y = y.to(device)
            mask = mask.to(device)

            logit = model(
                x,
                key_padding_mask=mask
            )

            all_logits.append(logit.cpu())
            all_targets.append(y.cpu())

    logits = torch.cat(all_logits).numpy()
    targets = torch.cat(all_targets).numpy()

    probs = 1 / (1 + np.exp(-logits))

    if threshold is None:
        threshold = find_best_threshold(
            targets,
            probs
        )

        print(
            "Optimal threshold selected from validation:",
            threshold
        )

    preds = (
        probs >= threshold
    ).astype(int)

    fpr, tpr, _ = roc_curve(
        targets,
        probs
    )

    roc_auc = auc(fpr, tpr)

    prec, rec, _ = precision_recall_curve(
        targets,
        probs
    )

    return {
        "targets": targets,
        "probs": probs,
        "preds": preds,
        "threshold": threshold,
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": roc_auc,
        "prec": prec,
        "rec": rec,
    }


# ============================================================
# VALIDATION + TEST
# ============================================================

val_loader = make_loader(
    val_df,
    "val",
    PARQUET_DIR,
    FEATURES_COLS,
    STRIDE,
    BATCH_SIZE,
    MASS_COLS,
    mass_mean,
    mass_std
)

test_loader = make_loader(
    test_df,
    "test",
    PARQUET_DIR,
    FEATURES_COLS,
    STRIDE,
    BATCH_SIZE,
    MASS_COLS,
    mass_mean,
    mass_std
)


# 1. Select classification threshold ONLY on validation
val_eval = evaluate_on_loader(
    model,
    val_loader,
    device,
    threshold=None
)

CLASSIFICATION_THRESHOLD = float(
    val_eval["threshold"]
)


# 2. Apply SAME threshold to test
test_eval = evaluate_on_loader(
    model,
    test_loader,
    device,
    threshold=CLASSIFICATION_THRESHOLD
)


# Keep dataframe format expected by the rest of
# the clean notebook
df_val_probs = pd.DataFrame({
    "runstring": val_df[RUNSTRING_COL].values,
    "label": val_eval["targets"].astype(int),
    "p_stable": val_eval["probs"],
    "p_unstable": 1.0 - val_eval["probs"],
})

df_test_probs = pd.DataFrame({
    "runstring": test_df[RUNSTRING_COL].values,
    "label": test_eval["targets"].astype(int),
    "p_stable": test_eval["probs"],
    "p_unstable": 1.0 - test_eval["probs"],
})

print(
    "\nClassification threshold:",
    CLASSIFICATION_THRESHOLD
)

print(
    "Validation systems:",
    len(df_val_probs)
)

print(
    "Test systems:",
    len(df_test_probs)
)

# ===== Notebook code cell 21 =====
def threshold_max_f1(y_true, p_stable):
    precision, recall, thresholds = precision_recall_curve(y_true, p_stable)

    precision = precision[:-1]
    recall = recall[:-1]

    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    idx = int(np.nanargmax(f1))

    return float(thresholds[idx]), pd.DataFrame({
        "threshold": thresholds,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })


def classification_threshold_table(
    df_probs,
    thresholds=np.arange(0.05, 0.951, 0.01),
):
    valid = df_probs.dropna(subset=["p_stable"]).copy()
    y = valid["label"].astype(int).to_numpy()
    p = valid["p_stable"].to_numpy()

    rows = []

    for thr in thresholds:
        pred = (p >= thr).astype(int)
        cm = confusion_matrix(y, pred, labels=[UNSTABLE, STABLE])

        unstable_recall = cm[0, 0] / max(1, cm[0, 0] + cm[0, 1])
        stable_recall = cm[1, 1] / max(1, cm[1, 0] + cm[1, 1])

        rows.append({
            "threshold_p_stable": thr,
            "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "f1_stable": f1_score(y, pred, pos_label=STABLE),
            "unstable_recall": unstable_recall,
            "stable_recall": stable_recall,
        })

    return pd.DataFrame(rows)


valid_val = df_val_probs.dropna(subset=["p_stable"])
y_val = valid_val["label"].astype(int).to_numpy()
p_val = valid_val["p_stable"].to_numpy()

CLASSIFICATION_THRESHOLD, df_f1_curve = threshold_max_f1(y_val, p_val)

print(
    "Validation-selected classification threshold (max stable-class F1):",
    CLASSIFICATION_THRESHOLD
)

df_class_thresholds = classification_threshold_table(df_val_probs)
display(
    df_class_thresholds.iloc[
        (df_class_thresholds["threshold_p_stable"] - CLASSIFICATION_THRESHOLD)
        .abs()
        .argsort()[:10]
    ].sort_values("threshold_p_stable")
)

df_class_thresholds.to_csv(
    RESULT_DIR / "validation_classification_thresholds.csv",
    index=False
)

# ===== Notebook code cell 23 =====
df_test_class = df_test_probs.copy()

df_test_class["dl_prediction"] = np.where(
    df_test_class["p_stable"] >= CLASSIFICATION_THRESHOLD,
    STABLE,
    UNSTABLE,
)

df_test_class["dl_correct"] = (
    df_test_class["dl_prediction"] == df_test_class["label"]
)

valid_test = df_test_class.dropna(subset=["p_stable", "dl_prediction"]).copy()

y_test = valid_test["label"].astype(int).to_numpy()
pred_test = valid_test["dl_prediction"].astype(int).to_numpy()
p_test = valid_test["p_stable"].to_numpy()

cm = confusion_matrix(y_test, pred_test, labels=[UNSTABLE, STABLE])

print("Classification threshold:", CLASSIFICATION_THRESHOLD)
print("\nConfusion matrix [rows=true, cols=pred], order [unstable, stable]:")
print(cm)

print("\nAUC stable:", roc_auc_score(y_test, p_test))
print("AP stable:", average_precision_score(y_test, p_test))
print("Accuracy:", accuracy_score(y_test, pred_test))
print("Balanced accuracy:", balanced_accuracy_score(y_test, pred_test))

print("\nClassification report:")
print(classification_report(
    y_test,
    pred_test,
    target_names=["unstable(0)", "stable(1)"]
))

print("\nTrue unstable:", int((valid_test["label"] == UNSTABLE).sum()))
print(
    "Correctly predicted unstable:",
    int(
        (
            (valid_test["label"] == UNSTABLE)
            &
            (valid_test["dl_prediction"] == UNSTABLE)
        ).sum()
    )
)

df_test_class.to_csv(
    RESULT_DIR / "test_final_classification.csv",
    index=False
)

# ===== Notebook code cell 25 =====
# ============================================================
# FIXED VALIDATION POPULATION FOR PREFIX ANALYSIS
# ============================================================

# For a fair comparison between prefixes 1 ... 128,
# keep only systems that actually contain at least 128 timesteps.

val_runs_ge128 = df_lengths[
    (df_lengths["split"] == "validation")
    & (df_lengths["n_model_timesteps"] >= WINDOW_SIZE)
]["runstring"]

val_df_prefix = val_df[
    val_df[RUNSTRING_COL].isin(val_runs_ge128)
].reset_index(drop=True)

print("Original validation systems:", len(val_df))
print("Validation systems with >=128 timesteps:", len(val_df_prefix))
print("Removed from prefix comparison:", len(val_df) - len(val_df_prefix))

# ===== Notebook code cell 26 =====
@torch.no_grad()
def prefix_probabilities_one_system(
    model,
    x_np,
    device,
    prefix_lengths=PREFIX_LENGTHS,
):
    valid_lengths = [
        int(L) for L in prefix_lengths
        if L <= len(x_np) and L <= WINDOW_SIZE
    ]

    if not valid_lengths:
        return {}

    B = len(valid_lengths)
    D = x_np.shape[1]

    xpad = np.zeros((B, WINDOW_SIZE, D), dtype=np.float32)
    mask = np.ones((B, WINDOW_SIZE), dtype=np.bool_)

    for i, L in enumerate(valid_lengths):
        xpad[i, :L] = x_np[:L]
        mask[i, :L] = False

    x_t = torch.tensor(xpad, dtype=torch.float32, device=device)
    m_t = torch.tensor(mask, dtype=torch.bool, device=device)

    logits = model(x_t, key_padding_mask=m_t)
    p_stable = torch.sigmoid(logits).cpu().numpy()
    p_unstable = 1.0 - p_stable

    return {
        L: float(p)
        for L, p in zip(valid_lengths, p_unstable)
    }


@torch.no_grad()
def collect_prefix_predictions(
    model,
    df_split,
    desc,
    prefix_lengths=PREFIX_LENGTHS,
):
    rows = []

    for _, row in tqdm(
        df_split.iterrows(),
        total=len(df_split),
        desc=desc
    ):
        run = row[RUNSTRING_COL]

        raw = pq.read_table(
            runstring_to_parquet_path(run),
            memory_map=True
        ).to_pandas()

        # Empty parquet = no temporal information, so no prefix can be evaluated
        if len(raw) == 0:
            continue

        x_np, times, megno = prepare_sequence(
            raw,
            mass_vec=row[MASS_COLS].to_numpy(np.float32)
        )

        probs = prefix_probabilities_one_system(
            model,
            x_np,
            device,
            prefix_lengths=prefix_lengths,
        )

        for L, p_unstable in probs.items():
            rows.append({
                "runstring": run,
                "label": int(row[LABEL_COL]),
                "prefix_len": L,
                "prefix_years": L * YEARS_PER_TIMESTEP,
                "physical_time_from_file": (
                    float(times[L-1]) if L-1 < len(times) else np.nan
                ),
                "p_unstable": p_unstable,
                "p_stable": 1.0 - p_unstable,
            })

    return pd.DataFrame(rows)


df_val_prefix = collect_prefix_predictions(
    model,
    val_df_prefix,
    desc="Prefix probabilities — validation"
)

df_val_prefix.to_csv(
    RESULT_DIR / "validation_prefix_predictions.csv",
    index=False
)

print("Prefix rows:", len(df_val_prefix))
display(df_val_prefix.head())

# ===== Notebook code cell 27 =====
def summarize_prefix_reliability(
    df_prefix,
    provisional_unstable_threshold=0.5,
):
    rows = []

    for L, group in df_prefix.groupby("prefix_len", sort=True):
        y = group["label"].astype(int).to_numpy()
        p_stable = group["p_stable"].to_numpy()

        pred_unstable = (
            group["p_unstable"].to_numpy() >= provisional_unstable_threshold
        )
        pred_label = np.where(pred_unstable, UNSTABLE, STABLE)

        stable = group[group["label"] == STABLE]
        unstable = group[group["label"] == UNSTABLE]

        rows.append({
            "prefix_len": int(L),
            "prefix_years": int(L) * YEARS_PER_TIMESTEP,
            "n_systems": len(group),
            "roc_auc_stable": roc_auc_score(y, p_stable),
            "ap_stable": average_precision_score(y, p_stable),
            "accuracy": accuracy_score(y, pred_label),
            "balanced_accuracy": balanced_accuracy_score(y, pred_label),
            "stable_false_alarm_rate": (
                (stable["p_unstable"] >= provisional_unstable_threshold).mean()
                if len(stable) else np.nan
            ),
            "unstable_miss_rate": (
                (unstable["p_unstable"] < provisional_unstable_threshold).mean()
                if len(unstable) else np.nan
            ),
            "stable_median_p_unstable": stable["p_unstable"].median(),
            "stable_q25_p_unstable": stable["p_unstable"].quantile(0.25),
            "stable_q75_p_unstable": stable["p_unstable"].quantile(0.75),
            "unstable_median_p_unstable": unstable["p_unstable"].median(),
            "unstable_q25_p_unstable": unstable["p_unstable"].quantile(0.25),
            "unstable_q75_p_unstable": unstable["p_unstable"].quantile(0.75),
        })

    return pd.DataFrame(rows)


prefix_reliability = summarize_prefix_reliability(
    df_val_prefix,
    provisional_unstable_threshold=0.5,
)

display(prefix_reliability)

prefix_reliability.to_csv(
    RESULT_DIR / "validation_prefix_reliability.csv",
    index=False
)

# ===== Notebook code cell 28 =====
fig, ax = plt.subplots(figsize=(9, 5))

x = prefix_reliability["prefix_len"]

ax.plot(
    x,
    prefix_reliability["unstable_median_p_unstable"],
    marker="o",
    label="True unstable — median P(unstable)",
)
ax.fill_between(
    x,
    prefix_reliability["unstable_q25_p_unstable"],
    prefix_reliability["unstable_q75_p_unstable"],
    alpha=0.2,
)

ax.plot(
    x,
    prefix_reliability["stable_median_p_unstable"],
    marker="o",
    label="True stable — median P(unstable)",
)
ax.fill_between(
    x,
    prefix_reliability["stable_q25_p_unstable"],
    prefix_reliability["stable_q75_p_unstable"],
    alpha=0.2,
)

ax.axhline(0.5, linestyle="--", label="Provisional threshold = 0.5")
ax.set_xlabel("Observed prefix length (timesteps)")
ax.set_ylabel("P(unstable)")
ax.set_title("Validation: instability probability vs observed prefix")
ax.grid(alpha=0.25)
ax.legend()
plt.tight_layout()
fig.savefig(
    RESULT_DIR / "validation_probability_vs_prefix.png",
    dpi=250,
    bbox_inches="tight"
)
plt.show()


fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(
    prefix_reliability["prefix_len"],
    prefix_reliability["stable_false_alarm_rate"],
    marker="o",
    label="Stable → unstable false alarm",
)
ax.plot(
    prefix_reliability["prefix_len"],
    prefix_reliability["unstable_miss_rate"],
    marker="o",
    label="Unstable → stable miss",
)
ax.set_xlabel("Observed prefix length (timesteps)")
ax.set_ylabel("Error rate")
ax.set_title("Validation: prefix error rates")
ax.grid(alpha=0.25)
ax.legend()
plt.tight_layout()
fig.savefig(
    RESULT_DIR / "validation_prefix_error_rates.png",
    dpi=250,
    bbox_inches="tight"
)
plt.show()

# ===== Notebook code cell 30 =====
# Example criteria, not a hidden final choice.
MIN_BALANCED_ACCURACY = 0.75
MAX_STABLE_FALSE_ALARM = 0.10

candidate_prefixes = prefix_reliability[
    (prefix_reliability["balanced_accuracy"] >= MIN_BALANCED_ACCURACY)
    &
    (prefix_reliability["stable_false_alarm_rate"] <= MAX_STABLE_FALSE_ALARM)
].copy()

display(candidate_prefixes)

if len(candidate_prefixes):
    suggested_min_prefix = int(candidate_prefixes["prefix_len"].min())
    print("Suggested minimum reliable prefix:", suggested_min_prefix)
    print(
        "Equivalent observed duration:",
        suggested_min_prefix * YEARS_PER_TIMESTEP,
        "years"
    )
else:
    suggested_min_prefix = None
    print("No tested prefix satisfies the current reliability criteria.")

# Freeze only after inspecting/agreeing on the criterion.
#MIN_RELIABLE_PREFIX = suggested_min_prefix
#print("MIN_RELIABLE_PREFIX =", MIN_RELIABLE_PREFIX)


# Final choice determined ONLY from validation
MIN_RELIABLE_PREFIX = 112
DL_DETECTION_THRESHOLD = 0.90
DL_CONSECUTIVE = 1

print("Final minimum reliable prefix:", MIN_RELIABLE_PREFIX)
print("Equivalent duration:", MIN_RELIABLE_PREFIX * YEARS_PER_TIMESTEP, "years")
print("Final DL early-detection threshold:", DL_DETECTION_THRESHOLD)

# ===== Notebook code cell 32 =====
def first_detection_from_trace(
    trace,
    threshold,
    min_prefix,
    consecutive=1,
):
    trace = trace.sort_values("prefix_len")
    trace = trace[trace["prefix_len"] >= min_prefix]

    run = 0
    first_prefix = None

    for _, row in trace.iterrows():
        if row["p_unstable"] >= threshold:
            if run == 0:
                first_prefix = int(row["prefix_len"])
            run += 1

            if run >= consecutive:
                return first_prefix
        else:
            run = 0
            first_prefix = None

    return None


def evaluate_detection_thresholds(
    df_prefix,
    thresholds,
    min_prefix,
    consecutive=1,
):
    rows = []

    grouped = {
        run: group.copy()
        for run, group in df_prefix.groupby("runstring")
    }

    system_labels = (
        df_prefix[["runstring", "label"]]
        .drop_duplicates("runstring")
        .set_index("runstring")["label"]
        .to_dict()
    )

    for thr in thresholds:
        detections = []

        for run, trace in grouped.items():
            detected_prefix = first_detection_from_trace(
                trace,
                threshold=float(thr),
                min_prefix=min_prefix,
                consecutive=consecutive,
            )

            detections.append({
                "runstring": run,
                "label": int(system_labels[run]),
                "detected": detected_prefix is not None,
                "first_detection_prefix": detected_prefix,
            })

        det = pd.DataFrame(detections)

        unstable = det[det["label"] == UNSTABLE]
        stable = det[det["label"] == STABLE]
        detected_unstable = unstable[unstable["detected"]]

        rows.append({
            "threshold_p_unstable": float(thr),
            "min_prefix": int(min_prefix),
            "consecutive": int(consecutive),
            "unstable_detection_rate": unstable["detected"].mean(),
            "stable_false_alert_rate": stable["detected"].mean(),
            "n_unstable_detected": int(unstable["detected"].sum()),
            "n_stable_false_alerts": int(stable["detected"].sum()),
            "median_detection_prefix_unstable": (
                detected_unstable["first_detection_prefix"].median()
                if len(detected_unstable) else np.nan
            ),
        })

    return pd.DataFrame(rows)


if MIN_RELIABLE_PREFIX is None:
    raise RuntimeError(
        "Set MIN_RELIABLE_PREFIX after inspecting validation prefix reliability."
    )

threshold_scan = evaluate_detection_thresholds(
    df_val_prefix,
    thresholds=EARLY_DETECTION_THRESHOLDS,
    min_prefix=MIN_RELIABLE_PREFIX,
    consecutive=1,
)

display(threshold_scan)

threshold_scan.to_csv(
    RESULT_DIR / "validation_early_detection_threshold_scan.csv",
    index=False
)

# ===== Notebook code cell 33 =====
CANDIDATE_MIN_PREFIXES = [64, 80, 96, 112, 128]

all_threshold_scans = []

for min_prefix in CANDIDATE_MIN_PREFIXES:

    scan = evaluate_detection_thresholds(
        df_val_prefix,
        thresholds=EARLY_DETECTION_THRESHOLDS,
        min_prefix=min_prefix,
        consecutive=1,
    )

    all_threshold_scans.append(scan)

threshold_grid = pd.concat(
    all_threshold_scans,
    ignore_index=True
)

display(threshold_grid)

# ===== Notebook code cell 34 =====
good_configs = threshold_grid[
    threshold_grid["stable_false_alert_rate"] <= 0.05
].copy()

good_configs = good_configs.sort_values(
    [
        "min_prefix",
        "unstable_detection_rate"
    ],
    ascending=[True, False]
)

display(good_configs)

# ===== Notebook code cell 36 =====
MAX_STABLE_FALSE_ALERT_FOR_DETECTION = 0.05

eligible_thresholds = threshold_scan[
    threshold_scan["stable_false_alert_rate"]
    <= MAX_STABLE_FALSE_ALERT_FOR_DETECTION
].copy()

if len(eligible_thresholds):
    selected = (
        eligible_thresholds
        .sort_values(
            ["unstable_detection_rate", "threshold_p_unstable"],
            ascending=[False, True]
        )
        .iloc[0]
    )
    DL_DETECTION_THRESHOLD = float(selected["threshold_p_unstable"])
else:
    DL_DETECTION_THRESHOLD = None

display(eligible_thresholds)
print("Selected DL detection threshold:", DL_DETECTION_THRESHOLD)

# ===== Notebook code cell 38 =====
def first_sustained_crossing(values, threshold, consecutive=1):
    values = np.asarray(values)
    run = 0

    for i, value in enumerate(values):
        above = np.isfinite(value) and value > threshold

        if above:
            run += 1
        else:
            run = 0

        if run >= consecutive:
            return i - consecutive + 1

    return None


def megno_result_for_system(row):
    raw = pq.read_table(
        runstring_to_parquet_path(row[RUNSTRING_COL]),
        memory_map=True
    ).to_pandas()

    df_s = raw.iloc[::STRIDE].copy()

    if "megno" not in df_s.columns:
        return {
            "megno_detected": False,
            "t_megno_idx": np.nan,
            "t_megno_time": np.nan,
            "megno_error": "megno column missing",
        }

    idx = first_sustained_crossing(
        df_s["megno"].to_numpy(),
        threshold=MEGNO_THRESHOLD,
        consecutive=MEGNO_CONSECUTIVE,
    )

    if idx is None:
        return {
            "megno_detected": False,
            "t_megno_idx": np.nan,
            "t_megno_time": np.nan,
            "megno_error": None,
        }

    if "temps" in df_s.columns:
        time = float(df_s["temps"].iloc[idx])
    else:
        time = float(idx * YEARS_PER_TIMESTEP)

    return {
        "megno_detected": True,
        "t_megno_idx": int(idx),
        "t_megno_time": time,
        "megno_error": None,
    }


def add_megno_results(df_systems, desc="MEGNO"):
    rows = []

    for _, row in tqdm(
        df_systems.iterrows(),
        total=len(df_systems),
        desc=desc
    ):
        result = megno_result_for_system(row)
        label = int(row[LABEL_COL])

        megno_correct = (
            result["megno_detected"]
            if label == UNSTABLE
            else not result["megno_detected"]
        )

        rows.append({
            "runstring": row[RUNSTRING_COL],
            "megno_detected": result["megno_detected"],
            "megno_correct": bool(megno_correct),
            "t_megno_idx": result["t_megno_idx"],
            "t_megno_time": result["t_megno_time"],
            "megno_error": result["megno_error"],
        })

    return pd.DataFrame(rows)

# ===== Notebook code cell 40 =====
if MIN_RELIABLE_PREFIX is None:
    raise RuntimeError("MIN_RELIABLE_PREFIX has not been fixed.")

if DL_DETECTION_THRESHOLD is None:
    raise RuntimeError("DL_DETECTION_THRESHOLD has not been fixed.")

# ============================================================
# FINAL DENSE t_DL DETECTION
# ============================================================
# Validation-selected parameters
MIN_RELIABLE_PREFIX = 112
DL_DETECTION_THRESHOLD = 0.90

@torch.no_grad()
def first_dl_detection_dense(
    model,
    x_np,
    device,
    min_prefix=112,
    threshold=0.90,
    window_size=128,
    batch_size=64,
):
    """
    Find the first reliable DL instability detection.

    L = 112 ... 127:
        use the first L observations + padding/mask to 128.

    L >= 128:
        use the rolling 128-step window ending at L.

    Returns
    -------
    detection_index : 0-based index in original trajectory
    p_unstable_at_detection : probability at first detection
    """

    T, D = x_np.shape

    if T < min_prefix:
        return None, None

    lengths = list(range(min_prefix, T + 1))

    # Process candidate times in manageable batches
    for start in range(0, len(lengths), batch_size):

        batch_lengths = lengths[start:start + batch_size]

        B = len(batch_lengths)

        xpad = np.zeros(
            (B, window_size, D),
            dtype=np.float32
        )

        mask = np.ones(
            (B, window_size),
            dtype=np.bool_
        )

        for i, L in enumerate(batch_lengths):

            if L < window_size:
                # Initial incomplete prefix
                seq = x_np[:L]

                xpad[i, :L] = seq
                mask[i, :L] = False

            else:
                # Rolling complete 128-step window
                seq = x_np[L-window_size:L]

                xpad[i] = seq
                mask[i] = False

        x_t = torch.tensor(
            xpad,
            dtype=torch.float32,
            device=device
        )

        m_t = torch.tensor(
            mask,
            dtype=torch.bool,
            device=device
        )

        logits = model(
            x_t,
            key_padding_mask=m_t
        )

        p_unstable = (
            1.0 - torch.sigmoid(logits)
        ).cpu().numpy()

        # First crossing inside this batch
        hits = np.where(
            p_unstable >= threshold
        )[0]

        if len(hits) > 0:
            j = int(hits[0])

            L_detect = batch_lengths[j]

            # L observations correspond to index L-1
            return (
                L_detect - 1,
                float(p_unstable[j])
            )

    return None, None

# ===== Notebook code cell 41 =====
def build_dense_dl_detection_table(
    model,
    df_split,
    device,
):
    rows = []

    for _, row in tqdm(
        df_split.iterrows(),
        total=len(df_split),
        desc="Dense DL detection — test"
    ):

        run = row[RUNSTRING_COL]

        raw = pq.read_table(
            runstring_to_parquet_path(run),
            memory_map=True
        ).to_pandas()

        # No temporal information
        if len(raw) == 0:
            rows.append({
                "runstring": run,
                "dl_temporal_detected": False,
                "t_dl_idx": np.nan,
                "t_dl_time": np.nan,
                "p_unstable_at_detection": np.nan,
            })
            continue

        x_np, times, megno = prepare_sequence(
            raw,
            mass_vec=row[MASS_COLS].to_numpy(np.float32)
        )

        idx, prob = first_dl_detection_dense(
            model,
            x_np,
            device,
            min_prefix=MIN_RELIABLE_PREFIX,
            threshold=DL_DETECTION_THRESHOLD,
            window_size=WINDOW_SIZE,
        )

        if idx is None:
            rows.append({
                "runstring": run,
                "dl_temporal_detected": False,
                "t_dl_idx": np.nan,
                "t_dl_time": np.nan,
                "p_unstable_at_detection": np.nan,
            })

        else:
            rows.append({
                "runstring": run,
                "dl_temporal_detected": True,
                "t_dl_idx": idx,
                "t_dl_time": float(times[idx]),
                "p_unstable_at_detection": prob,
            })

    return pd.DataFrame(rows)

# ===== Notebook code cell 42 =====
df_dl_detection = build_dense_dl_detection_table(
    model,
    test_df,
    device
)

display(df_dl_detection.head())

print(
    "DL detections:",
    df_dl_detection["dl_temporal_detected"].sum()
)

# ===== Notebook code cell 44 =====
df_megno_test = add_megno_results(
    test_df,
    desc="MEGNO audit — test"
)

df_master = (
    df_test_class
    .merge(df_megno_test, on="runstring", how="left")
    .merge(df_dl_detection, on="runstring", how="left")
)

df_master["triple_agreement_unstable"] = (
    (df_master["label"] == UNSTABLE)
    &
    (df_master["dl_prediction"] == UNSTABLE)
    &
    (df_master["megno_detected"] == True)
)

df_master["eligible_for_leadtime"] = (
    df_master["triple_agreement_unstable"]
    &
    (df_master["dl_temporal_detected"] == True)
    &
    df_master["t_megno_time"].notna()
    &
    df_master["t_dl_time"].notna()
)

df_master["lead_time"] = np.where(
    df_master["eligible_for_leadtime"],
    df_master["t_megno_time"] - df_master["t_dl_time"],
    np.nan
)

df_master["lead_time_norm"] = np.where(
    df_master["eligible_for_leadtime"]
    &
    (df_master["t_megno_time"] != 0),
    df_master["lead_time"] / df_master["t_megno_time"],
    np.nan
)

df_master.to_csv(
    RESULT_DIR / "master_test_evaluation.csv",
    index=False
)

display(df_master.head())

# ===== Notebook code cell 46 =====
n_total = len(df_master)
n_true_unstable = int((df_master["label"] == UNSTABLE).sum())

n_dl_correct_unstable = int(
    (
        (df_master["label"] == UNSTABLE)
        &
        (df_master["dl_prediction"] == UNSTABLE)
    ).sum()
)

n_megno_correct_unstable = int(
    (
        (df_master["label"] == UNSTABLE)
        &
        (df_master["megno_detected"] == True)
    ).sum()
)

n_triple = int(df_master["triple_agreement_unstable"].sum())

n_final = int(df_master["eligible_for_leadtime"].sum())

population_audit = pd.DataFrame({
    "Population": [
        "Total test systems",
        "True unstable label",
        "Label unstable + DL correctly predicts unstable",
        "Label unstable + MEGNO detects instability",
        "Label + DL + MEGNO agree on instability",
        "FINAL lead-time population",
    ],
    "N": [
        n_total,
        n_true_unstable,
        n_dl_correct_unstable,
        n_megno_correct_unstable,
        n_triple,
        n_final,
    ]
})

display(population_audit)

assert n_final <= n_dl_correct_unstable, (
    "Lead-time population cannot exceed correctly classified unstable systems."
)

population_audit.to_csv(
    RESULT_DIR / "population_audit.csv",
    index=False
)

# ===== Notebook code cell 48 =====
df_lead = df_master[
    df_master["eligible_for_leadtime"]
].copy()

fig, ax = plt.subplots(figsize=(7, 7))

ax.scatter(
    df_lead["t_dl_time"],
    df_lead["t_megno_time"],
    alpha=0.35,
    s=18,
)

if len(df_lead):
    max_time = float(max(
        df_lead["t_dl_time"].max(),
        df_lead["t_megno_time"].max()
    ))

    ax.plot(
        [0, max_time],
        [0, max_time],
        "--",
        linewidth=1.2,
        label="Same detection time",
    )

ax.set_xlabel(r"$t_{DL}$ — DL instability detection time")
ax.set_ylabel(r"$t_{MEGNO}$ — MEGNO threshold crossing time")
ax.set_title(
    "DL vs MEGNO instability detection time\n"
    "Only systems where label, DL and MEGNO agree on instability"
)
ax.grid(alpha=0.25)
ax.legend()

plt.tight_layout()
fig.savefig(
    RESULT_DIR / "tDL_vs_tMEGNO_scatter.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# ===== Notebook code cell 50 =====
lead = df_lead["lead_time"].dropna()

n = len(lead)
n_dl_earlier = int((lead > 0).sum())
n_megno_earlier = int((lead < 0).sum())
n_same = int((lead == 0).sum())

lead_summary = pd.DataFrame([{
    "n_comparable": n,
    "dl_earlier": n_dl_earlier,
    "dl_earlier_pct": 100 * n_dl_earlier / n if n else np.nan,
    "megno_earlier": n_megno_earlier,
    "megno_earlier_pct": 100 * n_megno_earlier / n if n else np.nan,
    "same_time": n_same,
    "same_time_pct": 100 * n_same / n if n else np.nan,
    "median_lead": lead.median() if n else np.nan,
    "mean_lead": lead.mean() if n else np.nan,
    "q25_lead": lead.quantile(0.25) if n else np.nan,
    "q75_lead": lead.quantile(0.75) if n else np.nan,
    "classification_threshold_p_stable": CLASSIFICATION_THRESHOLD,
    "dl_detection_threshold_p_unstable": DL_DETECTION_THRESHOLD,
    "min_reliable_prefix": MIN_RELIABLE_PREFIX,
    "megno_threshold": MEGNO_THRESHOLD,
    "megno_consecutive": MEGNO_CONSECUTIVE,
}])

display(lead_summary)

lead_summary.to_csv(
    RESULT_DIR / "lead_time_summary.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(9, 5))

ax.hist(
    lead,
    bins=50,
    alpha=0.75,
    edgecolor="black"
)

ax.axvline(
    0,
    linestyle="--",
    linewidth=1.2,
    label="Same detection time"
)

if n:
    ax.axvline(
        lead.median(),
        linewidth=1.2,
        label=f"Median = {lead.median():.0f}"
    )

ax.set_xlabel(
    r"Lead time = $t_{MEGNO} - t_{DL}$"
    "\nPositive = DL earlier"
)
ax.set_ylabel("Number of systems")
ax.set_title(
    "DL lead time relative to MEGNO\n"
    "Label, DL and MEGNO agree on instability"
)
ax.grid(alpha=0.25)
ax.legend()

plt.tight_layout()
fig.savefig(
    RESULT_DIR / "lead_time_histogram.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# ===== Notebook code cell 52 =====
if len(df_lead) == 0:
    print("No eligible systems; group analysis cannot be computed.")
else:
    q1 = float(df_lead["t_megno_time"].quantile(1/3))
    q2 = float(df_lead["t_megno_time"].quantile(2/3))

    def instability_group(t):
        if t <= q1:
            return "Early"
        if t <= q2:
            return "Mid"
        return "Late"

    df_lead["instability_group"] = df_lead["t_megno_time"].map(
        instability_group
    )

    print("Early/Mid boundary:", q1)
    print("Mid/Late boundary:", q2)
    print(df_lead["instability_group"].value_counts())

    order = ["Early", "Mid", "Late"]
    data = [
        df_lead[df_lead["instability_group"] == group]["lead_time"].dropna()
        for group in order
    ]
    labels = [
        f"{group}\n(n={len(values)})"
        for group, values in zip(order, data)
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(data, tick_labels=labels, showfliers=True)
    ax.axhline(0, linestyle="--", label="Same detection time")
    ax.set_ylabel("Lead time")
    ax.set_title(
        "Lead-time distribution by instability regime\n"
        "Final triple-agreement population"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    plt.tight_layout()
    fig.savefig(
        RESULT_DIR / "lead_time_by_instability_group.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()

    df_lead.to_csv(
        RESULT_DIR / "final_lead_time_systems_with_groups.csv",
        index=False
    )

    pd.DataFrame([{
        "early_mid_boundary": q1,
        "mid_late_boundary": q2,
    }]).to_csv(
        RESULT_DIR / "instability_group_boundaries.csv",
        index=False
    )

# ===== Notebook code cell 54 =====
def plot_one_system_detection_trace(runstring):
    trace = df_test_prefix[
        df_test_prefix["runstring"] == runstring
    ].sort_values("prefix_len").copy()

    master_row = df_master[
        df_master["runstring"] == runstring
    ]

    if trace.empty or master_row.empty:
        raise ValueError("System not found in current test analysis.")

    master_row = master_row.iloc[0]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        trace["physical_time_from_file"],
        trace["p_unstable"],
        marker="o",
        label="P(unstable)"
    )

    ax.axhline(
        DL_DETECTION_THRESHOLD,
        linestyle="--",
        label=f"DL threshold = {DL_DETECTION_THRESHOLD:.2f}"
    )

    if np.isfinite(master_row["t_dl_time"]):
        ax.axvline(
            master_row["t_dl_time"],
            linestyle=":",
            label=f"t_DL = {master_row['t_dl_time']:.0f}"
        )

    if np.isfinite(master_row["t_megno_time"]):
        ax.axvline(
            master_row["t_megno_time"],
            linestyle="-.",
            label=f"t_MEGNO = {master_row['t_megno_time']:.0f}"
        )

    ax.set_xlabel("Physical time")
    ax.set_ylabel("P(unstable)")
    ax.set_ylim(0, 1.02)
    ax.set_title(
        f"{runstring} — prefix prediction trace\n"
        f"label={int(master_row['label'])}, "
        f"final DL={int(master_row['dl_prediction'])}"
    )
    ax.grid(alpha=0.25)
    ax.legend()

    plt.tight_layout()
    return fig


if len(df_lead):
    example_run = df_lead.iloc[0]["runstring"]
    print("Example:", example_run)
    plot_one_system_detection_trace(example_run)
    plt.show()

# ===== Notebook code cell 60 =====
# ============================================================
# ONE UNIFIED THRESHOLD — selected on VALIDATION only
# ============================================================

from sklearn.metrics import precision_recall_curve

# Original convention:
# label 0 = unstable
# label 1 = stable
#
# val_eval["probs"] = P(stable)

y_val_stable = val_eval["targets"].astype(int)
p_val_stable = val_eval["probs"]

# Convert everything so that "unstable" is the positive class
y_val_unstable = (y_val_stable == UNSTABLE).astype(int)
p_val_unstable = 1.0 - p_val_stable

precision, recall, thresholds = precision_recall_curve(
    y_val_unstable,
    p_val_unstable
)

# precision_recall_curve returns one more precision/recall value
# than thresholds, so only use the aligned part
f1 = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-9)
)

best_idx = np.argmax(f1)

UNIFIED_THRESHOLD = float(thresholds[best_idx])

print("Unified threshold P(unstable):", UNIFIED_THRESHOLD)
print("Validation precision:", precision[best_idx])
print("Validation recall:", recall[best_idx])
print("Validation F1:", f1[best_idx])

# ===== Notebook code cell 61 =====
# ============================================================
# FINAL CLASSIFICATION USING THE SAME THRESHOLD
# ============================================================

def classification_metrics_unified(eval_dict, threshold):
    y_stable = eval_dict["targets"].astype(int)
    p_stable = eval_dict["probs"]

    y_unstable = (y_stable == UNSTABLE).astype(int)
    p_unstable = 1.0 - p_stable

    pred_unstable = (p_unstable >= threshold).astype(int)

    # Convert back to original labels:
    # pred_unstable = 1 -> original label 0
    # pred_unstable = 0 -> original label 1
    pred_original = np.where(
        pred_unstable == 1,
        UNSTABLE,
        STABLE
    )

    return pd.DataFrame({
        "label": y_stable,
        "p_stable": p_stable,
        "p_unstable": p_unstable,
        "dl_prediction": pred_original,
        "dl_correct": pred_original == y_stable,
    })


df_val_unified = classification_metrics_unified(
    val_eval,
    UNIFIED_THRESHOLD
)

df_test_unified = classification_metrics_unified(
    test_eval,
    UNIFIED_THRESHOLD
)

print("Validation accuracy:",
      df_val_unified["dl_correct"].mean())

print("Test accuracy:",
      df_test_unified["dl_correct"].mean())

display(df_test_unified.head())

# ===== Notebook code cell 62 =====
threshold = UNIFIED_THRESHOLD

# ===== Notebook code cell 63 =====
# ============================================================
# PREFIX SELECTION WITH THE SAME UNIFIED THRESHOLD
# ============================================================

CANDIDATE_MIN_PREFIXES = [
    1, 5, 10, 20, 30, 40, 50,
    64, 80, 96, 112, 128
]

prefix_rows = []

for min_prefix in CANDIDATE_MIN_PREFIXES:

    result = evaluate_detection_thresholds(
        df_val_prefix,
        thresholds=[UNIFIED_THRESHOLD],   # SAME threshold everywhere
        min_prefix=min_prefix,
        consecutive=1,
    )

    prefix_rows.append(result)

prefix_selection = pd.concat(
    prefix_rows,
    ignore_index=True
)

display(
    prefix_selection[
        [
            "min_prefix",
            "threshold_p_unstable",
            "unstable_detection_rate",
            "stable_false_alert_rate",
            "n_unstable_detected",
            "n_stable_false_alerts",
            "median_detection_prefix_unstable",
        ]
    ]
)

# ===== Notebook code cell 64 =====
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

CANDIDATE_THRESHOLDS = np.arange(0.05, 0.951, 0.05)
CANDIDATE_PREFIXES = [64, 80, 96, 112, 128]

rows = []

# Final validation probabilities
y_val_original = val_eval["targets"].astype(int)
p_val_unstable_final = 1.0 - val_eval["probs"]

# Unstable = positive class
y_val_unstable = (y_val_original == UNSTABLE).astype(int)

for thr in CANDIDATE_THRESHOLDS:

    # ----------------------------------------
    # A. FINAL CLASSIFICATION with SAME threshold
    # ----------------------------------------
    pred_unstable = (
        p_val_unstable_final >= thr
    ).astype(int)

    class_acc = accuracy_score(
        y_val_unstable,
        pred_unstable
    )

    class_bal_acc = balanced_accuracy_score(
        y_val_unstable,
        pred_unstable
    )

    class_precision = precision_score(
        y_val_unstable,
        pred_unstable,
        zero_division=0
    )

    class_recall = recall_score(
        y_val_unstable,
        pred_unstable,
        zero_division=0
    )

    class_f1 = f1_score(
        y_val_unstable,
        pred_unstable,
        zero_division=0
    )

    # ----------------------------------------
    # B. TEMPORAL DETECTION with SAME threshold
    # ----------------------------------------
    for min_prefix in CANDIDATE_PREFIXES:

        temporal = evaluate_detection_thresholds(
            df_val_prefix,
            thresholds=[thr],
            min_prefix=min_prefix,
            consecutive=1,
        ).iloc[0]

        rows.append({
            "threshold_p_unstable": thr,
            "min_prefix": min_prefix,

            "classification_accuracy": class_acc,
            "classification_balanced_accuracy": class_bal_acc,
            "classification_precision_unstable": class_precision,
            "classification_recall_unstable": class_recall,
            "classification_f1_unstable": class_f1,

            "temporal_detection_rate": temporal[
                "unstable_detection_rate"
            ],
            "temporal_false_alert_rate": temporal[
                "stable_false_alert_rate"
            ],
        })

unified_grid = pd.DataFrame(rows)

display(unified_grid)

# ===== Notebook code cell 65 =====
candidates = unified_grid[
    (unified_grid["temporal_false_alert_rate"] <= 0.05)
].sort_values(
    [
        "classification_f1_unstable",
        "temporal_detection_rate",
    ],
    ascending=False
)

display(candidates.head(20))

# ===== Notebook code cell 66 =====
UNIFIED_THRESHOLD = 0.75          # P(unstable)
MIN_RELIABLE_PREFIX = 128
MEGNO_THRESHOLD = 3.0
MEGNO_CONSECUTIVE = 1

# ===== Notebook code cell 67 =====
# ============================================================
# FINAL CONFIGURATION — selected on VALIDATION only
# ============================================================

UNIFIED_THRESHOLD = 0.75          # threshold on P(unstable)
MIN_RELIABLE_PREFIX = 128

MEGNO_THRESHOLD = 3.0
MEGNO_CONSECUTIVE = 1

print("Unified P(unstable) threshold:", UNIFIED_THRESHOLD)
print("Minimum reliable prefix:", MIN_RELIABLE_PREFIX)
print(
    "Minimum observed duration:",
    MIN_RELIABLE_PREFIX * YEARS_PER_TIMESTEP,
    "years"
)

# ===== Notebook code cell 68 =====
CLASSIFICATION_THRESHOLD = 0.897767

# ===== Notebook code cell 69 =====
# ============================================================
# FINAL TEST CLASSIFICATION — SAME UNIFIED THRESHOLD
# ============================================================

y_test = test_eval["targets"].astype(int)

p_stable_test = test_eval["probs"]
p_unstable_test = 1.0 - p_stable_test

# Unified rule:
# P(unstable) >= 0.75 => unstable (label 0)
# otherwise => stable (label 1)

pred_test = np.where(
    p_unstable_test >= UNIFIED_THRESHOLD,
    UNSTABLE,
    STABLE
)

df_test_final = pd.DataFrame({
    "runstring": test_df[RUNSTRING_COL].values,
    "label": y_test,
    "p_stable": p_stable_test,
    "p_unstable": p_unstable_test,
    "dl_prediction": pred_test,
})

df_test_final["dl_correct"] = (
    df_test_final["label"] ==
    df_test_final["dl_prediction"]
)

display(df_test_final.head())

print(
    "Test accuracy:",
    df_test_final["dl_correct"].mean()
)

# ===== Notebook code cell 70 =====
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

y_true_unstable = (
    df_test_final["label"] == UNSTABLE
).astype(int)

y_pred_unstable = (
    df_test_final["dl_prediction"] == UNSTABLE
).astype(int)

print(
    "Accuracy:",
    accuracy_score(y_true_unstable, y_pred_unstable)
)

print(
    "Balanced accuracy:",
    balanced_accuracy_score(
        y_true_unstable,
        y_pred_unstable
    )
)

print(
    "Precision unstable:",
    precision_score(
        y_true_unstable,
        y_pred_unstable
    )
)

print(
    "Recall unstable:",
    recall_score(
        y_true_unstable,
        y_pred_unstable
    )
)

print(
    "F1 unstable:",
    f1_score(
        y_true_unstable,
        y_pred_unstable
    )
)

cm = confusion_matrix(
    df_test_final["label"],
    df_test_final["dl_prediction"],
    labels=[UNSTABLE, STABLE]
)

print("\nConfusion matrix:")
print(cm)

# ===== Notebook code cell 71 =====
fig, ax = plt.subplots(figsize=(5, 4))

im = ax.imshow(cm)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(
            j, i,
            int(cm[i, j]),
            ha="center",
            va="center"
        )

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Unstable", "Stable"])
ax.set_yticklabels(["Unstable", "Stable"])

ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title(
    "Test classification — unified threshold "
    f"P(unstable) ≥ {UNIFIED_THRESHOLD:.2f}"
)

plt.tight_layout()
plt.show()

# ===== Notebook code cell 72 =====
min_prefix = 128
threshold = 0.75

# ===== Notebook code cell 73 =====
df_dl_detection = build_dense_dl_detection_table(
    model,
    test_df,
    device
)

# ===== Notebook code cell 75 =====
idx, prob = first_dl_detection_dense(
    model,
    x_np,
    device,
    min_prefix=MIN_RELIABLE_PREFIX,
    threshold=UNIFIED_THRESHOLD,
    window_size=WINDOW_SIZE,
)

# ===== Notebook code cell 76 =====
threshold=0.90
min_prefix=112

# ===== Notebook code cell 77 =====
print(
    "DL temporal detections:",
    df_dl_detection[
        "dl_temporal_detected"
    ].sum()
)

display(df_dl_detection.head())

# ===== Notebook code cell 78 =====
MEGNO_THRESHOLD = 3.0
MEGNO_CONSECUTIVE = 1

# ===== Notebook code cell 79 =====
# ============================================================
# MEGNO DETECTION TABLE — TEST SET
# ============================================================

MEGNO_THRESHOLD = 3.0
MEGNO_CONSECUTIVE = 1


def first_megno_crossing(
    megno,
    threshold=3.0,
    consecutive=1,
):
    """
    Return the first index where MEGNO stays above the threshold
    for `consecutive` points.
    """

    above = np.asarray(megno) > threshold

    run = 0

    for i, flag in enumerate(above):

        if flag:
            run += 1

            if run >= consecutive:
                return i - consecutive + 1

        else:
            run = 0

    return None


def build_megno_detection_table(df_split):

    rows = []

    for _, row in tqdm(
        df_split.iterrows(),
        total=len(df_split),
        desc="MEGNO detection — test"
    ):

        run = row[RUNSTRING_COL]

        raw = pq.read_table(
            runstring_to_parquet_path(run),
            memory_map=True
        ).to_pandas()

        # Empty trajectory
        if len(raw) == 0:

            rows.append({
                "runstring": run,
                "megno_detected": False,
                "t_megno_idx": np.nan,
                "t_megno_time": np.nan,
            })

            continue

        megno = raw["megno"].to_numpy()
        times = raw["temps"].to_numpy()

        idx = first_megno_crossing(
            megno,
            threshold=MEGNO_THRESHOLD,
            consecutive=MEGNO_CONSECUTIVE,
        )

        if idx is None:

            rows.append({
                "runstring": run,
                "megno_detected": False,
                "t_megno_idx": np.nan,
                "t_megno_time": np.nan,
            })

        else:

            rows.append({
                "runstring": run,
                "megno_detected": True,
                "t_megno_idx": int(idx),
                "t_megno_time": float(times[idx]),
            })

    return pd.DataFrame(rows)

# ===== Notebook code cell 80 =====
df_megno_detection = build_megno_detection_table(
    test_df
)

display(df_megno_detection.head())

print(
    "MEGNO detections:",
    df_megno_detection["megno_detected"].sum()
)

# ===== Notebook code cell 81 =====
df_master = (
    df_test_final
    .merge(
        df_megno_detection,
        on="runstring",
        how="left"
    )
    .merge(
        df_dl_detection,
        on="runstring",
        how="left"
    )
)

# ===== Notebook code cell 82 =====
df_master["megno_correct"] = (
    (
        (df_master["label"] == UNSTABLE)
        & (df_master["megno_detected"])
    )
    |
    (
        (df_master["label"] == STABLE)
        & (~df_master["megno_detected"])
    )
)

# ===== Notebook code cell 83 =====
df_master["triple_agreement_unstable"] = (
    (df_master["label"] == UNSTABLE)
    & (df_master["dl_prediction"] == UNSTABLE)
    & (df_master["megno_detected"])
)

# ===== Notebook code cell 84 =====
df_master["eligible_for_leadtime"] = (
    df_master["triple_agreement_unstable"]
    & df_master["dl_temporal_detected"]
    & df_master["t_dl_time"].notna()
    & df_master["t_megno_time"].notna()
)

# ===== Notebook code cell 85 =====
df_master["lead_time"] = np.where(
    df_master["eligible_for_leadtime"],
    df_master["t_megno_time"]
    - df_master["t_dl_time"],
    np.nan
)

# ===== Notebook code cell 86 =====
MEGNO_CONSECUTIVE = 1

# ===== Notebook code cell 87 =====
df_master = (
    df_test_final
    .merge(
        df_megno_detection,
        on="runstring",
        how="left"
    )
    .merge(
        df_dl_detection,
        on="runstring",
        how="left"
    )
)

# ===== Notebook code cell 88 =====
# ============================================================
# AGREEMENT + LEAD-TIME ELIGIBILITY
# ============================================================

# MEGNO correctness
df_master["megno_correct"] = (
    (
        (df_master["label"] == UNSTABLE)
        & (df_master["megno_detected"] == True)
    )
    |
    (
        (df_master["label"] == STABLE)
        & (df_master["megno_detected"] == False)
    )
)

# Label + final DL classification + MEGNO all agree on instability
df_master["triple_agreement_unstable"] = (
    (df_master["label"] == UNSTABLE)
    & (df_master["dl_prediction"] == UNSTABLE)
    & (df_master["megno_detected"] == True)
)

# Valid temporal comparison
df_master["eligible_for_leadtime"] = (
    df_master["triple_agreement_unstable"]
    & (df_master["dl_temporal_detected"] == True)
    & df_master["t_dl_time"].notna()
    & df_master["t_megno_time"].notna()
)

# Lead time:
# positive = DL earlier
# negative = MEGNO earlier
df_master["lead_time"] = np.where(
    df_master["eligible_for_leadtime"],
    df_master["t_megno_time"] - df_master["t_dl_time"],
    np.nan
)

print(df_master.columns.tolist())

display(
    df_master[
        [
            "runstring",
            "label",
            "dl_prediction",
            "megno_detected",
            "dl_temporal_detected",
            "triple_agreement_unstable",
            "eligible_for_leadtime",
            "lead_time",
        ]
    ].head()
)

# ===== Notebook code cell 89 =====
population_audit = pd.DataFrame({
    "Population": [
        "Total test systems",
        "True unstable label",
        "Label unstable + DL correctly predicts unstable",
        "Label unstable + MEGNO detects instability",
        "Label + DL + MEGNO agree on instability",
        "FINAL lead-time population",
    ],
    "N": [
        len(df_master),

        (df_master["label"] == UNSTABLE).sum(),

        (
            (df_master["label"] == UNSTABLE)
            & (df_master["dl_prediction"] == UNSTABLE)
        ).sum(),

        (
            (df_master["label"] == UNSTABLE)
            & df_master["megno_detected"]
        ).sum(),

        df_master[
            "triple_agreement_unstable"
        ].sum(),

        df_master[
            "eligible_for_leadtime"
        ].sum(),
    ]
})

display(population_audit)

# ===== Notebook code cell 90 =====
n_correct_unstable = population_audit.loc[
    population_audit["Population"] ==
    "Label unstable + DL correctly predicts unstable",
    "N"
].iloc[0]

n_leadtime = population_audit.loc[
    population_audit["Population"] ==
    "FINAL lead-time population",
    "N"
].iloc[0]

assert n_leadtime <= n_correct_unstable

print("Population consistency check passed.")

# ===== Notebook code cell 91 =====
df_lead = df_master[
    df_master["eligible_for_leadtime"]
].copy()

n = len(df_lead)

n_dl_earlier = (
    df_lead["lead_time"] > 0
).sum()

n_megno_earlier = (
    df_lead["lead_time"] < 0
).sum()

n_same = (
    df_lead["lead_time"] == 0
).sum()

lead_summary = pd.DataFrame([{
    "n_comparable": n,

    "dl_earlier": n_dl_earlier,
    "dl_earlier_pct": 100 * n_dl_earlier / n,

    "megno_earlier": n_megno_earlier,
    "megno_earlier_pct": 100 * n_megno_earlier / n,

    "same_time": n_same,
    "same_time_pct": 100 * n_same / n,

    "median_lead": df_lead["lead_time"].median(),
    "mean_lead": df_lead["lead_time"].mean(),

    "q25_lead": df_lead["lead_time"].quantile(0.25),
    "q75_lead": df_lead["lead_time"].quantile(0.75),

    "unified_threshold_p_unstable":
        UNIFIED_THRESHOLD,

    "min_reliable_prefix":
        MIN_RELIABLE_PREFIX,

    "megno_threshold":
        MEGNO_THRESHOLD,

    "megno_consecutive":
        MEGNO_CONSECUTIVE,
}])

display(lead_summary)

# ===== Notebook code cell 92 =====
plt.figure(figsize=(8, 5))

plt.hist(
    df_lead["lead_time"].dropna(),
    bins=50
)

plt.axvline(
    0,
    linestyle="--",
    linewidth=1.5
)

plt.xlabel(
    r"Lead time $t_{MEGNO} - t_{DL}$ [years]"
)

plt.ylabel("Number of systems")

plt.title(
    "DL vs MEGNO lead time\n"
    f"P(unstable) ≥ {UNIFIED_THRESHOLD:.2f}, "
    f"minimum prefix = {MIN_RELIABLE_PREFIX}"
)

plt.tight_layout()
plt.show()

# ===== Notebook code cell 93 =====
plt.figure(figsize=(7, 7))

plt.scatter(
    df_lead["t_dl_time"],
    df_lead["t_megno_time"],
    alpha=0.35,
    s=12
)

max_time = max(
    df_lead["t_dl_time"].max(),
    df_lead["t_megno_time"].max()
)

plt.plot(
    [0, max_time],
    [0, max_time],
    linestyle="--",
    linewidth=1.5
)

plt.xlabel(r"$t_{DL}$ [years]")
plt.ylabel(r"$t_{MEGNO}$ [years]")

plt.title(
    "DL detection time vs MEGNO threshold crossing"
)

plt.tight_layout()
plt.show()

# ===== Notebook code cell 94 =====
q1 = df_lead["t_megno_time"].quantile(1/3)
q2 = df_lead["t_megno_time"].quantile(2/3)

print("Early/Mid boundary:", q1)
print("Mid/Late boundary:", q2)

df_lead["instability_group"] = pd.cut(
    df_lead["t_megno_time"],
    bins=[
        -np.inf,
        q1,
        q2,
        np.inf
    ],
    labels=[
        "Early",
        "Mid",
        "Late"
    ],
    include_lowest=True
)

print(
    df_lead["instability_group"]
    .value_counts()
)

# ===== Notebook code cell 95 =====
group_data = [
    df_lead.loc[
        df_lead["instability_group"] == group,
        "lead_time"
    ].dropna().values
    for group in ["Early", "Mid", "Late"]
]

plt.figure(figsize=(7, 5))

plt.boxplot(
    group_data,
    labels=["Early", "Mid", "Late"],
    showfliers=False
)

plt.axhline(
    0,
    linestyle="--",
    linewidth=1.5
)

plt.ylabel(
    r"Lead time $t_{MEGNO} - t_{DL}$ [years]"
)

plt.xlabel("MEGNO instability-onset group")

plt.title(
    "DL–MEGNO lead time by instability regime"
)

plt.tight_layout()
plt.show()

# ===== Notebook code cell 96 =====
# ============================================================
# Reliability of the SINGLE threshold across prefix lengths
# ============================================================

THRESHOLD = 0.75

rows = []

for prefix, g in df_val_prefix.groupby("prefix_len"):

    alerts = g["p_unstable"] >= THRESHOLD

    true_unstable = g["label"] == UNSTABLE
    true_stable = g["label"] == STABLE

    # Among all alerts, how many are actually unstable?
    n_alerts = alerts.sum()

    alert_precision = (
        (alerts & true_unstable).sum() / n_alerts
        if n_alerts > 0 else np.nan
    )

    # Among true unstable systems, how many cross 0.75 here?
    unstable_detection_rate = (
        (alerts & true_unstable).sum()
        / true_unstable.sum()
    )

    # Among true stable systems, how many wrongly cross 0.75 here?
    stable_false_alert_rate = (
        (alerts & true_stable).sum()
        / true_stable.sum()
    )

    rows.append({
        "prefix_len": int(prefix),
        "years": int(prefix * YEARS_PER_TIMESTEP),
        "n_alerts": int(n_alerts),
        "alert_precision": alert_precision,
        "unstable_detection_rate": unstable_detection_rate,
        "stable_false_alert_rate": stable_false_alert_rate,
    })

threshold_reliability = pd.DataFrame(rows).sort_values("prefix_len")

display(threshold_reliability)

# ===== Notebook code cell 97 =====
plt.figure(figsize=(8, 5))

plt.plot(
    threshold_reliability["prefix_len"],
    100 * threshold_reliability["alert_precision"],
    marker="o",
    label="Precision of P(unstable) ≥ 0.75"
)

plt.plot(
    threshold_reliability["prefix_len"],
    100 * threshold_reliability["stable_false_alert_rate"],
    marker="o",
    label="Stable false-alert rate"
)

plt.xlabel("Observed prefix length [timesteps]")
plt.ylabel("Rate [%]")

plt.title(
    "Reliability of instability predictions above the unified threshold"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===== Notebook code cell 98 =====
summary_prob = (
    df_val_prefix
    .groupby(["prefix_len", "label"])["p_unstable"]
    .agg(["median", "quantile"])
)

# ===== Notebook code cell 99 =====
@torch.no_grad()
def first_dl_detection_threshold_only(
    model,
    x_np,
    device,
    threshold=0.75,
    window_size=128,
    batch_size=64,
):

    T, D = x_np.shape

    if T == 0:
        return None, None

    # Start from the earliest possible observation
    lengths = list(range(1, T + 1))

    for start in range(0, len(lengths), batch_size):

        batch_lengths = lengths[start:start + batch_size]

        B = len(batch_lengths)

        xpad = np.zeros(
            (B, window_size, D),
            dtype=np.float32
        )

        mask = np.ones(
            (B, window_size),
            dtype=np.bool_
        )

        for i, L in enumerate(batch_lengths):

            if L < window_size:

                seq = x_np[:L]

                xpad[i, :L] = seq
                mask[i, :L] = False

            else:

                # 128-step rolling window
                seq = x_np[L-window_size:L]

                xpad[i] = seq
                mask[i] = False

        x_t = torch.tensor(
            xpad,
            dtype=torch.float32,
            device=device
        )

        m_t = torch.tensor(
            mask,
            dtype=torch.bool,
            device=device
        )

        logits = model(
            x_t,
            key_padding_mask=m_t
        )

        p_unstable = (
            1.0 - torch.sigmoid(logits)
        ).cpu().numpy()

        hits = np.where(
            p_unstable >= threshold
        )[0]

        if len(hits):

            j = int(hits[0])

            L_detect = batch_lengths[j]

            return (
                L_detect - 1,
                float(p_unstable[j])
            )

    return None, None

# ===== Notebook code cell 100 =====
def first_detection_from_trace_no_minprefix(trace, threshold=0.75):
    trace = trace.sort_values("prefix_len")

    hit = trace[trace["p_unstable"] >= threshold]
    if len(hit) == 0:
        return pd.Series({
            "dl_temporal_detected": False,
            "t_dl_idx": np.nan,
            "t_dl_time": np.nan,
            "p_unstable_at_detection": np.nan,
        })

    first = hit.iloc[0]

    return pd.Series({
        "dl_temporal_detected": True,
        "t_dl_idx": int(first["prefix_len"]) - 1,   # optional: keep idx convention
        "t_dl_time": float(first["prefix_years"]),
        "p_unstable_at_detection": float(first["p_unstable"]),
    })

# ===== Notebook code cell 101 =====
DL_THRESHOLD = 0.75

@torch.no_grad()
def first_dl_detection_threshold_only(
    model,
    x_np,
    device,
    threshold=0.75,
    window_size=128,
    batch_size=64,
):
    T, D = x_np.shape

    if T == 0:
        return None, None

    # Test EVERY possible detection time
    lengths = list(range(1, T + 1))

    for start in range(0, len(lengths), batch_size):

        batch_lengths = lengths[start:start + batch_size]

        B = len(batch_lengths)

        xpad = np.zeros(
            (B, window_size, D),
            dtype=np.float32
        )

        mask = np.ones(
            (B, window_size),
            dtype=np.bool_
        )

        for i, L in enumerate(batch_lengths):

            if L < window_size:
                # prefix 1 ... 127
                xpad[i, :L] = x_np[:L]
                mask[i, :L] = False

            else:
                # from 128 onward: rolling 128-step window
                xpad[i] = x_np[L-window_size:L]
                mask[i] = False

        x_t = torch.tensor(
            xpad,
            dtype=torch.float32,
            device=device
        )

        m_t = torch.tensor(
            mask,
            dtype=torch.bool,
            device=device
        )

        logits = model(
            x_t,
            key_padding_mask=m_t
        )

        p_unstable = (
            1.0 - torch.sigmoid(logits)
        ).cpu().numpy()

        hits = np.where(
            p_unstable >= threshold
        )[0]

        if len(hits) > 0:
            j = int(hits[0])

            L_detect = batch_lengths[j]

            return (
                L_detect - 1,
                float(p_unstable[j])
            )

    return None, None

# ===== Notebook code cell 102 =====
def build_threshold_only_dl_detection_table(
    model,
    df_split,
    device,
):
    rows = []

    for _, row in tqdm(
        df_split.iterrows(),
        total=len(df_split),
        desc="DL detection — threshold only"
    ):

        run = row[RUNSTRING_COL]

        raw = pq.read_table(
            runstring_to_parquet_path(run),
            memory_map=True
        ).to_pandas()

        if len(raw) == 0:
            rows.append({
                "runstring": run,
                "dl_temporal_detected": False,
                "t_dl_idx": np.nan,
                "t_dl_time": np.nan,
                "p_unstable_at_detection": np.nan,
            })
            continue

        x_np, times, megno = prepare_sequence(
            raw,
            mass_vec=row[MASS_COLS].to_numpy(np.float32)
        )

        idx, prob = first_dl_detection_threshold_only(
            model,
            x_np,
            device,
            threshold=DL_THRESHOLD,
            window_size=WINDOW_SIZE,
        )

        if idx is None:
            rows.append({
                "runstring": run,
                "dl_temporal_detected": False,
                "t_dl_idx": np.nan,
                "t_dl_time": np.nan,
                "p_unstable_at_detection": np.nan,
            })

        else:
            rows.append({
                "runstring": run,
                "dl_temporal_detected": True,
                "t_dl_idx": int(idx),
                "t_dl_time": float(times[idx]),
                "p_unstable_at_detection": prob,
            })

    return pd.DataFrame(rows)

# ===== Notebook code cell 103 =====
df_dl_detection = build_threshold_only_dl_detection_table(
    model,
    test_df,
    device
)

display(df_dl_detection.head())

print(
    "DL temporal detections:",
    df_dl_detection["dl_temporal_detected"].sum()
)

print(
    "Detections before 128 timesteps:",
    (df_dl_detection["t_dl_idx"] < 127).sum()
)

# ===== Notebook code cell 104 =====
print("Total temporal DL detections:",
      df_dl_detection["dl_temporal_detected"].sum())

print("Detections before 128 timesteps:",
      (df_dl_detection["t_dl_idx"] < 127).sum())

print("Detections at/after 128 timesteps:",
      (df_dl_detection["t_dl_idx"] >= 127).sum())

display(
    df_dl_detection[
        df_dl_detection["t_dl_idx"] < 127
    ].head(10)
)

# ===== Notebook code cell 105 =====
df_master = (
    df_test_final
    .merge(
        df_megno_detection,
        on="runstring",
        how="left"
    )
    .merge(
        df_dl_detection,
        on="runstring",
        how="left"
    )
)

# ===== Notebook code cell 106 =====
# True unstable + final DL says unstable + MEGNO detects instability
df_master["triple_agreement_unstable"] = (
    (df_master["label"] == UNSTABLE)
    & (df_master["dl_prediction"] == UNSTABLE)
    & (df_master["megno_detected"] == True)
)

# Both temporal detection times available
df_master["eligible_for_leadtime"] = (
    df_master["triple_agreement_unstable"]
    & (df_master["dl_temporal_detected"] == True)
    & df_master["t_dl_time"].notna()
    & df_master["t_megno_time"].notna()
)

# Positive = DL earlier
df_master["lead_time"] = np.where(
    df_master["eligible_for_leadtime"],
    df_master["t_megno_time"] - df_master["t_dl_time"],
    np.nan
)

# ===== Notebook code cell 107 =====
correct_early = df_master[
    (df_master["label"] == UNSTABLE)
    & (df_master["dl_prediction"] == UNSTABLE)
    & (df_master["dl_temporal_detected"] == True)
    & (df_master["t_dl_idx"] < 127)
].copy()

print("Correct unstable DL detections before 128:",
      len(correct_early))

print(
    "Percentage among correctly classified unstable systems:",
    100 * len(correct_early)
    / (
        (df_master["label"] == UNSTABLE)
        & (df_master["dl_prediction"] == UNSTABLE)
    ).sum()
)

# ===== Notebook code cell 108 =====
population_audit = pd.DataFrame({
    "Population": [
        "Total test systems",
        "True unstable label",
        "Label unstable + DL predicts unstable",
        "Label unstable + MEGNO detects instability",
        "Label + DL + MEGNO agree on instability",
        "FINAL lead-time population",
    ],
    "N": [
        len(df_master),

        int((df_master["label"] == UNSTABLE).sum()),

        int((
            (df_master["label"] == UNSTABLE)
            & (df_master["dl_prediction"] == UNSTABLE)
        ).sum()),

        int((
            (df_master["label"] == UNSTABLE)
            & (df_master["megno_detected"] == True)
        ).sum()),

        int(df_master["triple_agreement_unstable"].sum()),

        int(df_master["eligible_for_leadtime"].sum()),
    ]
})

display(population_audit)

# ===== Notebook code cell 109 =====
df_lead = df_master[
    df_master["eligible_for_leadtime"]
].copy()

n = len(df_lead)

lead_summary = pd.DataFrame([{
    "n_comparable": n,

    "dl_earlier": int((df_lead["lead_time"] > 0).sum()),
    "dl_earlier_pct":
        100 * (df_lead["lead_time"] > 0).mean(),

    "megno_earlier":
        int((df_lead["lead_time"] < 0).sum()),
    "megno_earlier_pct":
        100 * (df_lead["lead_time"] < 0).mean(),

    "same_time":
        int((df_lead["lead_time"] == 0).sum()),
    "same_time_pct":
        100 * (df_lead["lead_time"] == 0).mean(),

    "median_lead":
        df_lead["lead_time"].median(),

    "mean_lead":
        df_lead["lead_time"].mean(),

    "q25_lead":
        df_lead["lead_time"].quantile(.25),

    "q75_lead":
        df_lead["lead_time"].quantile(.75),

    "threshold_p_unstable": DL_THRESHOLD,
}])

display(lead_summary)

# ===== Notebook code cell 110 =====
plt.figure(figsize=(8, 8))

plt.scatter(
    df_lead["t_dl_time"],
    df_lead["t_megno_time"],
    alpha=0.35,
    s=18
)

mx = max(
    df_lead["t_dl_time"].max(),
    df_lead["t_megno_time"].max()
)

plt.plot(
    [0, mx],
    [0, mx],
    "--",
    label="Same detection time"
)

plt.xlabel(r"$t_{DL}$ [years]")
plt.ylabel(r"$t_{MEGNO}$ [years]")

plt.title(
    "DL detection time vs MEGNO threshold crossing\n"
    r"First time $P(\mathrm{unstable}) \geq 0.75$"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===== Notebook code cell 111 =====
# First-crossing distribution by TRUE class
df_cross = df_master[
    df_master["dl_temporal_detected"] == True
].copy()

print("Median first DL detection prefix:")

display(
    df_cross.groupby("label")["t_dl_idx"]
    .agg(["count", "median", "mean", "min", "max"])
)

# How many detections occur extremely early?
for L in [1, 5, 10, 20, 50, 128]:
    print(
        f"Before/equal prefix {L}:",
        (
            df_cross["t_dl_idx"] <= (L - 1)
        ).sum()
    )

# ===== Notebook code cell 112 =====
# Early crossings separated by true class
rows = []

for L in [1, 5, 10, 20, 50, 128]:

    detected_by_L = (
        df_master["dl_temporal_detected"]
        & (df_master["t_dl_idx"] <= L - 1)
    )

    unstable = df_master["label"] == UNSTABLE
    stable = df_master["label"] == STABLE

    rows.append({
        "prefix": L,

        "unstable_detected_pct":
            100 * (detected_by_L & unstable).sum()
            / unstable.sum(),

        "stable_false_alert_pct":
            100 * (detected_by_L & stable).sum()
            / stable.sum(),
    })

early_detection_check = pd.DataFrame(rows)

display(early_detection_check)

# ===== Notebook code cell 115 =====
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from tqdm.auto import tqdm
from sklearn.metrics import confusion_matrix, classification_report

DL_THRESHOLD = 0.75
MEGNO_THRESHOLD = 3.0
FIXED_PREFIX = 128

UNSTABLE = 0
STABLE = 1

# ===== Notebook code cell 116 =====
@torch.no_grad()
def predict_dl_first128(
    model,
    x_np,
    device,
    window_size=128,
):
    """
    ONE prediction using observations 1...128.

    If T < 128:
        use all available observations + padding/mask.

    Returns P(unstable).
    """

    T, D = x_np.shape

    if T == 0:
        return np.nan

    L = min(T, window_size)

    xpad = np.zeros(
        (1, window_size, D),
        dtype=np.float32
    )

    mask = np.ones(
        (1, window_size),
        dtype=np.bool_
    )

    # IMPORTANT:
    # always FIRST observations, not random window
    xpad[0, :L] = x_np[:L]
    mask[0, :L] = False

    x_t = torch.tensor(
        xpad,
        dtype=torch.float32,
        device=device
    )

    mask_t = torch.tensor(
        mask,
        dtype=torch.bool,
        device=device
    )

    logits = model(
        x_t,
        key_padding_mask=mask_t
    )

    logits = logits.squeeze()

    p_stable = torch.sigmoid(logits).item()
    p_unstable = 1.0 - p_stable

    return float(p_unstable)

# ===== Notebook code cell 118 =====
rows = []

model.eval()

for _, row in tqdm(
    test_df.iterrows(),
    total=len(test_df),
    desc="First-128 comparison"
):

    run = row[RUNSTRING_COL]
    label = int(row[LABEL_COL])

    raw = pq.read_table(
        runstring_to_parquet_path(run),
        memory_map=True
    ).to_pandas()

    T = len(raw)

    # --------------------------------------------------------
    # Empty trajectory
    # --------------------------------------------------------
    if T == 0:

        rows.append({
            "runstring": run,
            "label": label,
            "T": 0,

            "p_unstable_128": np.nan,
            "dl_prediction_128": np.nan,

            "megno_prediction_128": STABLE,
            "megno_detected_128": False,

            "t_dl_time": np.nan,
            "t_megno_time_full": np.nan,
        })

        continue

    # --------------------------------------------------------
    # SAME preprocessing as checkpoint
    # --------------------------------------------------------
    x_np, times, megno = prepare_sequence(
        raw,
        mass_vec=row[MASS_COLS].to_numpy(np.float32)
    )

    # ========================================================
    # DL: ONE prediction after first 128 observations
    # ========================================================

    p_unstable = predict_dl_first128(
        model,
        x_np,
        device,
        window_size=FIXED_PREFIX
    )

    dl_pred = (
        UNSTABLE
        if p_unstable >= DL_THRESHOLD
        else STABLE
    )

    # ========================================================
    # Decision time for DL
    # ========================================================

    if T >= FIXED_PREFIX:
        t_dl = float(times[FIXED_PREFIX - 1])
    else:
        t_dl = float(times[T - 1])

    # ========================================================
    # MEGNO CLASSIFICATION WITH SAME FIRST-128 HORIZON
    # ========================================================

    megno_first128 = megno[:FIXED_PREFIX]

    megno_detected_128 = np.any(
        megno_first128 > MEGNO_THRESHOLD
    )

    megno_pred_128 = (
        UNSTABLE
        if megno_detected_128
        else STABLE
    )

    # ========================================================
    # MEGNO ACTUAL FIRST CROSSING — full trajectory
    # Used later only for "who detects first?"
    # ========================================================

    hits = np.where(
        megno > MEGNO_THRESHOLD
    )[0]

    if len(hits) > 0:

        first_idx = int(hits[0])

        t_megno_full = float(
            times[first_idx]
        )

    else:
        t_megno_full = np.nan

    rows.append({
        "runstring": run,
        "label": label,
        "T": T,

        "p_unstable_128": p_unstable,
        "dl_prediction_128": dl_pred,

        "megno_prediction_128": megno_pred_128,
        "megno_detected_128": megno_detected_128,

        "t_dl_time": t_dl,
        "t_megno_time_full": t_megno_full,
    })


df_first128 = pd.DataFrame(rows)

print(df_first128.shape)
display(df_first128.head())

# ===== Notebook code cell 120 =====
print("Total systems:", len(df_first128))

print(
    "T >= 128:",
    (df_first128["T"] >= 128).sum()
)

print(
    "T < 128:",
    (df_first128["T"] < 128).sum()
)

print(
    "T = 0:",
    (df_first128["T"] == 0).sum()
)

# ===== Notebook code cell 121 =====
df_128_complete = df_first128[
    df_first128["T"] >= 128
].copy()

print("Complete first-128 systems:",
      len(df_128_complete))

# ===== Notebook code cell 123 =====
cm_dl_128 = confusion_matrix(
    df_128_complete["label"],
    df_128_complete["dl_prediction_128"].astype(int),
    labels=[UNSTABLE, STABLE]
)

print("DL — FIRST 128")
print(cm_dl_128)

# ===== Notebook code cell 124 =====
print(
    classification_report(
        df_128_complete["label"],
        df_128_complete["dl_prediction_128"].astype(int),
        labels=[UNSTABLE, STABLE],
        target_names=["Unstable", "Stable"],
        digits=4
    )
)

# ===== Notebook code cell 125 =====
# ============================================================
# MEGNO confusion matrix — SAME 9210 systems, SAME first 128
# ============================================================

cm_megno_128 = confusion_matrix(
    df_128_complete["label"],
    df_128_complete["megno_prediction_128"].astype(int),
    labels=[UNSTABLE, STABLE]
)

print("MEGNO — FIRST 128")
print(cm_megno_128)

print(
    classification_report(
        df_128_complete["label"],
        df_128_complete["megno_prediction_128"].astype(int),
        labels=[UNSTABLE, STABLE],
        target_names=["Unstable", "Stable"],
        digits=4
    )
)

# ===== Notebook code cell 127 =====
# ============================================================
# ALL systems with at least ONE real observation
# Same available horizon, capped at 128
# ============================================================

df_matched = df_first128[
    (df_first128["T"] > 0)
    & (df_first128["p_unstable_128"].notna())
].copy()

print("Systems included:", len(df_matched))
print("T < 128:", (df_matched["T"] < 128).sum())
print("T >= 128:", (df_matched["T"] >= 128).sum())

# ===== Notebook code cell 128 =====
cm_dl_matched = confusion_matrix(
    df_matched["label"],
    df_matched["dl_prediction_128"].astype(int),
    labels=[UNSTABLE, STABLE]
)

print("DL — MATCHED HORIZON, MAX 128")
print(cm_dl_matched)

print(
    classification_report(
        df_matched["label"],
        df_matched["dl_prediction_128"].astype(int),
        labels=[UNSTABLE, STABLE],
        target_names=["Unstable", "Stable"],
        digits=4
    )
)

# ===== Notebook code cell 129 =====
cm_megno_matched = confusion_matrix(
    df_matched["label"],
    df_matched["megno_prediction_128"].astype(int),
    labels=[UNSTABLE, STABLE]
)

print("MEGNO — MATCHED HORIZON, MAX 128")
print(cm_megno_matched)

print(
    classification_report(
        df_matched["label"],
        df_matched["megno_prediction_128"].astype(int),
        labels=[UNSTABLE, STABLE],
        target_names=["Unstable", "Stable"],
        digits=4
    )
)

# ===== Notebook code cell 131 =====
# ============================================================
# EARLY-PREDICTION COMPARISON
# All true unstable systems
# ============================================================

df_early = df_matched[
    df_matched["label"] == UNSTABLE
].copy()

# Was DL correct at its matched decision horizon?
df_early["dl_correct_unstable"] = (
    df_early["dl_prediction_128"] == UNSTABLE
)

# Did MEGNO ever cross > 3 in the available full trajectory?
df_early["megno_ever_detected"] = (
    df_early["t_megno_time_full"].notna()
)

print("True unstable systems:", len(df_early))
print("DL correctly predicts unstable:", df_early["dl_correct_unstable"].sum())
print("MEGNO eventually detects:", df_early["megno_ever_detected"].sum())

# ===== Notebook code cell 132 =====
df_early["winner"] = "Neither / DL incorrect"

# MEGNO crossing exists + DL is correct
both = (
    df_early["dl_correct_unstable"]
    & df_early["megno_ever_detected"]
)

# DL prediction happens before MEGNO crossing
df_early.loc[
    both
    & (df_early["t_dl_time"] < df_early["t_megno_time_full"]),
    "winner"
] = "DL earlier"

# MEGNO crosses before DL decision
df_early.loc[
    both
    & (df_early["t_megno_time_full"] < df_early["t_dl_time"]),
    "winner"
] = "MEGNO earlier"

# Exact same time
df_early.loc[
    both
    & np.isclose(
        df_early["t_dl_time"],
        df_early["t_megno_time_full"]
    ),
    "winner"
] = "Same time"

# DL correct but MEGNO never crosses
df_early.loc[
    df_early["dl_correct_unstable"]
    & ~df_early["megno_ever_detected"],
    "winner"
] = "DL correct / MEGNO never detects"

# ===== Notebook code cell 133 =====
winner_summary = (
    df_early["winner"]
    .value_counts()
    .rename_axis("Outcome")
    .reset_index(name="N")
)

winner_summary["Percentage_all_unstable"] = (
    100 * winner_summary["N"] / len(df_early)
)

display(winner_summary)

# ===== Notebook code cell 134 =====
df_pairwise = df_early[
    df_early["dl_correct_unstable"]
    & df_early["megno_ever_detected"]
].copy()

df_pairwise["lead_time"] = (
    df_pairwise["t_megno_time_full"]
    - df_pairwise["t_dl_time"]
)

# ===== Notebook code cell 135 =====
lead_summary = pd.DataFrame([{
    "n_pairwise": len(df_pairwise),

    "DL earlier":
        int((df_pairwise["lead_time"] > 0).sum()),

    "DL earlier %":
        100 * (df_pairwise["lead_time"] > 0).mean(),

    "MEGNO earlier":
        int((df_pairwise["lead_time"] < 0).sum()),

    "MEGNO earlier %":
        100 * (df_pairwise["lead_time"] < 0).mean(),

    "Same time":
        int(np.isclose(df_pairwise["lead_time"], 0).sum()),

    "Median lead [years]":
        df_pairwise["lead_time"].median(),

    "Mean lead [years]":
        df_pairwise["lead_time"].mean(),

    "Q25":
        df_pairwise["lead_time"].quantile(.25),

    "Q75":
        df_pairwise["lead_time"].quantile(.75),
}])

display(lead_summary)

# ===== Notebook code cell 136 =====
plt.figure(figsize=(9, 5))

plt.hist(
    df_pairwise["lead_time"],
    bins=50
)

plt.axvline(
    0,
    linestyle="--",
    linewidth=2,
    label="Same prediction time"
)

plt.axvline(
    df_pairwise["lead_time"].median(),
    linestyle="-",
    linewidth=2,
    label=f'Median = {df_pairwise["lead_time"].median():.0f} yr'
)

plt.xlabel(r"$t_{MEGNO} - t_{DL}$ [years]")
plt.ylabel("Number of systems")

plt.title(
    "DL prediction time vs first MEGNO instability detection"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===== Notebook code cell 138 =====
STABILITY_THRESHOLD = 0.897767
UNSTABILITY_BOUNDARY = 1.0 - STABILITY_THRESHOLD

print("P(stable) threshold   =", STABILITY_THRESHOLD)
print("Equivalent P(unstable) =", UNSTABILITY_BOUNDARY)

# ===== Notebook code cell 139 =====
df_first128 = df_first128.copy()

# Model output semantics
df_first128["p_stable_128"] = (
    1.0 - df_first128["p_unstable_128"]
)

# ONE decision rule:
# P(stable) >= 0.897767  -> stable (1)
# otherwise              -> unstable (0)

df_first128["dl_prediction_stability_thr"] = np.where(
    df_first128["p_stable_128"] >= STABILITY_THRESHOLD,
    STABLE,
    UNSTABLE
)

# ===== Notebook code cell 140 =====
df_first128["dl_prediction_check"] = np.where(
    df_first128["p_unstable_128"] <= UNSTABILITY_BOUNDARY,
    STABLE,
    UNSTABLE
)

print(
    "Predictions identical:",
    (
        df_first128["dl_prediction_stability_thr"]
        == df_first128["dl_prediction_check"]
    ).all()
)

# ===== Notebook code cell 141 =====
df_matched_stability = df_first128[
    (df_first128["T"] > 0)
    & df_first128["p_stable_128"].notna()
].copy()

print("Systems included:", len(df_matched_stability))
print("T < 128:", (df_matched_stability["T"] < 128).sum())
print("T >= 128:", (df_matched_stability["T"] >= 128).sum())

# ===== Notebook code cell 142 =====
from sklearn.metrics import confusion_matrix, classification_report

cm_dl_stability = confusion_matrix(
    df_matched_stability["label"],
    df_matched_stability["dl_prediction_stability_thr"].astype(int),
    labels=[UNSTABLE, STABLE]
)

print("DL — MATCHED HORIZON")
print(f"Single threshold: P(stable) >= {STABILITY_THRESHOLD:.6f}")
print(cm_dl_stability)

print(
    classification_report(
        df_matched_stability["label"],
        df_matched_stability[
            "dl_prediction_stability_thr"
        ].astype(int),
        labels=[UNSTABLE, STABLE],
        target_names=["Unstable", "Stable"],
        digits=4
    )
)

# ===== Notebook code cell 143 =====
cm_megno_matched = confusion_matrix(
    df_matched_stability["label"],
    df_matched_stability["megno_prediction_128"].astype(int),
    labels=[UNSTABLE, STABLE]
)

print("MEGNO — MATCHED HORIZON")
print(cm_megno_matched)

print(
    classification_report(
        df_matched_stability["label"],
        df_matched_stability["megno_prediction_128"].astype(int),
        labels=[UNSTABLE, STABLE],
        target_names=["Unstable", "Stable"],
        digits=4
    )
)

# ===== Notebook code cell 144 =====
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def get_metrics(y_true, y_pred):

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[UNSTABLE, STABLE],
        zero_division=0
    )

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Unstable precision": precision[0],
        "Unstable recall": recall[0],
        "Unstable F1": f1[0],
        "Stable precision": precision[1],
        "Stable recall": recall[1],
        "Stable F1": f1[1],
    }


comparison = pd.DataFrame({
    "DL": get_metrics(
        df_matched_stability["label"],
        df_matched_stability[
            "dl_prediction_stability_thr"
        ].astype(int)
    ),

    "MEGNO": get_metrics(
        df_matched_stability["label"],
        df_matched_stability[
            "megno_prediction_128"
        ].astype(int)
    )
}).T

display(comparison)

# ===== Notebook code cell 145 =====
# ============================================================
# WHO IS EARLIER?
# Using the NEW single stability threshold
# ============================================================

df_early = df_matched_stability[
    df_matched_stability["label"] == UNSTABLE
].copy()

# DL correctly predicts eventual instability
df_early["dl_correct_unstable"] = (
    df_early["dl_prediction_stability_thr"] == UNSTABLE
)

# MEGNO eventually crosses threshold somewhere in trajectory
df_early["megno_ever_detected"] = (
    df_early["t_megno_time_full"].notna()
)

# Pairwise population: true unstable + DL correct + MEGNO eventually detects
df_pairwise = df_early[
    df_early["dl_correct_unstable"]
    & df_early["megno_ever_detected"]
].copy()

df_pairwise["lead_time"] = (
    df_pairwise["t_megno_time_full"]
    - df_pairwise["t_dl_time"]
)

summary = pd.DataFrame([{
    "True unstable": len(df_early),

    "DL correctly predicts unstable":
        int(df_early["dl_correct_unstable"].sum()),

    "MEGNO eventually detects":
        int(df_early["megno_ever_detected"].sum()),

    "Pairwise comparable":
        len(df_pairwise),

    "DL earlier":
        int((df_pairwise["lead_time"] > 0).sum()),

    "DL earlier %":
        100 * (df_pairwise["lead_time"] > 0).mean(),

    "MEGNO earlier":
        int((df_pairwise["lead_time"] < 0).sum()),

    "MEGNO earlier %":
        100 * (df_pairwise["lead_time"] < 0).mean(),

    "Same time":
        int(np.isclose(df_pairwise["lead_time"], 0).sum()),

    "Median lead [years]":
        df_pairwise["lead_time"].median(),

    "Mean lead [years]":
        df_pairwise["lead_time"].mean(),
}])

display(summary)

# ===== Notebook code cell 146 =====
dl_only = df_early[
    df_early["dl_correct_unstable"]
    & ~df_early["megno_ever_detected"]
]

print(
    "True unstable systems correctly predicted by DL "
    "but never detected by MEGNO:",
    len(dl_only)
)

# ===== Notebook code cell 148 =====
DL_UNSTABLE_THRESHOLD = 1.0 - 0.897767   # 0.102233
MEGNO_THRESHOLD = 3.0
WINDOW_SIZE = 128

UNSTABLE = 0
STABLE = 1

# ===== Notebook code cell 149 =====
@torch.no_grad()
def predict_dl_window(model, x_np, L, device, window_size=128):
    """
    Prediction at observation L using the most recent 128 observations.
    Requires L >= 128.
    """
    seq = x_np[L-window_size:L]

    x_t = torch.tensor(
        seq[None],
        dtype=torch.float32,
        device=device
    )

    mask_t = torch.zeros(
        (1, window_size),
        dtype=torch.bool,
        device=device
    )

    logits = model(
        x_t,
        key_padding_mask=mask_t
    ).squeeze()

    p_stable = torch.sigmoid(logits).item()
    p_unstable = 1.0 - p_stable

    return float(p_unstable)

# ===== Notebook code cell 150 =====
rows = []

model.eval()

for _, row in tqdm(
    test_df.iterrows(),
    total=len(test_df),
    desc="Whole trajectory DL vs MEGNO"
):

    run = row[RUNSTRING_COL]
    label = int(row[LABEL_COL])

    raw = pq.read_table(
        runstring_to_parquet_path(run),
        memory_map=True
    ).to_pandas()

    if len(raw) == 0:
        continue

    x_np, times, megno = prepare_sequence(
        raw,
        mass_vec=row[MASS_COLS].to_numpy(np.float32)
    )

    T = len(x_np)

    # ========================================================
    # MEGNO: first crossing over complete available trajectory
    # ========================================================

    megno_hits = np.where(
        megno > MEGNO_THRESHOLD
    )[0]

    if len(megno_hits):
        megno_idx = int(megno_hits[0])
        t_megno = float(times[megno_idx])
        megno_detected = True
    else:
        megno_idx = np.nan
        t_megno = np.nan
        megno_detected = False

    # ========================================================
    # DL temporal analysis: start ONLY once 128 obs are present
    # ========================================================

    dl_detected = False
    t_dl = np.nan
    dl_idx = np.nan
    p_at_detection = np.nan

    if T >= WINDOW_SIZE:

        for L in range(WINDOW_SIZE, T + 1):

            p_unstable = predict_dl_window(
                model,
                x_np,
                L,
                device,
                window_size=WINDOW_SIZE
            )

            if p_unstable > DL_UNSTABLE_THRESHOLD:

                dl_detected = True
                dl_idx = L - 1
                t_dl = float(times[L - 1])
                p_at_detection = p_unstable

                break

    rows.append({
        "runstring": run,
        "label": label,
        "T": T,

        "dl_detected": dl_detected,
        "t_dl_idx": dl_idx,
        "t_dl_time": t_dl,
        "p_unstable_at_detection": p_at_detection,

        "megno_detected": megno_detected,
        "t_megno_idx": megno_idx,
        "t_megno_time": t_megno,
    })

df_whole_temporal = pd.DataFrame(rows)

# ===== Notebook code cell 151 =====
df_correct_both = df_whole_temporal[
    (df_whole_temporal["label"] == UNSTABLE)
    & (df_whole_temporal["dl_detected"])
    & (df_whole_temporal["megno_detected"])
].copy()

df_correct_both["lead_time"] = (
    df_correct_both["t_megno_time"]
    - df_correct_both["t_dl_time"]
)

print("Both correctly detect unstable:", len(df_correct_both))

print(
    "DL earlier:",
    (df_correct_both["lead_time"] > 0).sum(),
    f"({100*(df_correct_both['lead_time'] > 0).mean():.2f}%)"
)

print(
    "MEGNO earlier:",
    (df_correct_both["lead_time"] < 0).sum(),
    f"({100*(df_correct_both['lead_time'] < 0).mean():.2f}%)"
)

print(
    "Same:",
    np.isclose(df_correct_both["lead_time"], 0).sum()
)

print(
    "Median lead:",
    df_correct_both["lead_time"].median()
)

# ===== Notebook code cell 152 =====
dl_only = df_whole_temporal[
    (df_whole_temporal["label"] == UNSTABLE)
    & (df_whole_temporal["dl_detected"])
    & (~df_whole_temporal["megno_detected"])
]

print(
    "True unstable detected by DL but never crossed by MEGNO:",
    len(dl_only)
)

# ===== Notebook code cell 153 =====
import matplotlib.pyplot as plt
import pandas as pd

# Results
plot_data = pd.DataFrame({
    "Outcome": [
        "DL earlier",
        "MEGNO earlier",
        "Same time",
        "DL detects,\nMEGNO never crosses"
    ],
    "N": [
        1751,
        4388,
        4,
        737
    ]
})

# Population = true unstable systems detected by DL
# for which MEGNO either crosses or never crosses
total = plot_data["N"].sum()

plot_data["Percentage"] = (
    100 * plot_data["N"] / total
)

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    plot_data["Outcome"],
    plot_data["N"]
)

# Add count + percentage above each bar
for bar, n, pct in zip(
    bars,
    plot_data["N"],
    plot_data["Percentage"]
):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height(),
        f"{n}\n({pct:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=11
    )

ax.set_ylabel("Number of true unstable systems")

ax.set_title(
    "DL vs MEGNO instability detection"
)

ax.text(
    0.5,
    -0.18,
    "DL detection starts after a complete 128-step observation window",
    transform=ax.transAxes,
    ha="center",
    fontsize=10
)

plt.tight_layout()
plt.show()

# ===== Notebook code cell 154 =====
# ============================================================
# TIMING POPULATION:
# true unstable + DL detects + MEGNO detects
# ============================================================

df_correct_both = df_whole_temporal[
    (df_whole_temporal["label"] == UNSTABLE)
    & (df_whole_temporal["dl_detected"])
    & (df_whole_temporal["megno_detected"])
].copy()

df_correct_both["lead_time"] = (
    df_correct_both["t_megno_time"]
    - df_correct_both["t_dl_time"]
)

print("Comparable true unstable systems:", len(df_correct_both))

print(
    "DL earlier:",
    (df_correct_both["lead_time"] > 0).sum(),
    f"({100*(df_correct_both['lead_time'] > 0).mean():.2f}%)"
)

print(
    "MEGNO earlier:",
    (df_correct_both["lead_time"] < 0).sum(),
    f"({100*(df_correct_both['lead_time'] < 0).mean():.2f}%)"
)

print(
    "Median lead:",
    df_correct_both["lead_time"].median()
)

# ===== Notebook code cell 155 =====
plt.figure(figsize=(8, 8))

plt.scatter(
    df_correct_both["t_dl_time"],
    df_correct_both["t_megno_time"],
    alpha=0.35,
    s=18
)

mx = max(
    df_correct_both["t_dl_time"].max(),
    df_correct_both["t_megno_time"].max()
)

plt.plot(
    [0, mx],
    [0, mx],
    "--",
    linewidth=1.8,
    label="Same detection time"
)

plt.xlabel(r"$t_{DL}$ [years]")
plt.ylabel(r"$t_{MEGNO}$ [years]")

plt.title(
    "DL detection time vs MEGNO threshold crossing"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===== Notebook code cell 156 =====
plt.figure(figsize=(9, 5))

plt.hist(
    df_correct_both["lead_time"],
    bins=50
)

plt.axvline(
    0,
    linestyle="--",
    linewidth=2,
    label="Same detection time"
)

median_lead = df_correct_both["lead_time"].median()

plt.axvline(
    median_lead,
    linestyle="-",
    linewidth=2,
    label=f"Median = {median_lead:.0f} yr"
)

plt.xlabel(
    r"Lead time $t_{MEGNO} - t_{DL}$ [years]"
)

plt.ylabel("Number of systems")

plt.title(
    "DL vs MEGNO instability detection lead time"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===== Notebook code cell 157 =====
# ============================================================
# EARLY / MID / LATE according to t_MEGNO
# ============================================================

df_regimes = df_correct_both.copy()

q1 = df_regimes["t_megno_time"].quantile(1/3)
q2 = df_regimes["t_megno_time"].quantile(2/3)

print(f"Early / Mid boundary: {q1:.2f} years")
print(f"Mid / Late boundary: {q2:.2f} years")

df_regimes["regime"] = pd.cut(
    df_regimes["t_megno_time"],
    bins=[
        -np.inf,
        q1,
        q2,
        np.inf
    ],
    labels=[
        "Early",
        "Mid",
        "Late"
    ],
    include_lowest=True
)

display(
    df_regimes["regime"]
    .value_counts()
    .sort_index()
)

# ===== Notebook code cell 158 =====
plt.figure(figsize=(8, 5))

data_box = [
    df_regimes.loc[
        df_regimes["regime"] == regime,
        "lead_time"
    ].dropna()
    for regime in ["Early", "Mid", "Late"]
]

plt.boxplot(
    data_box,
    labels=["Early", "Mid", "Late"],
    showfliers=False
)

plt.axhline(
    0,
    linestyle="--",
    linewidth=2,
    label="Same detection time"
)

plt.ylabel(
    r"Lead time $t_{MEGNO} - t_{DL}$ [years]"
)

plt.xlabel("MEGNO instability-detection regime")

plt.title(
    "DL vs MEGNO lead time by instability regime"
)

plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# ===== Notebook code cell 159 =====
regime_summary = (
    df_regimes
    .groupby("regime", observed=False)
    .agg(
        N=("lead_time", "size"),
        median_lead=("lead_time", "median"),
        mean_lead=("lead_time", "mean"),
        dl_earlier_pct=(
            "lead_time",
            lambda x: 100 * (x > 0).mean()
        ),
        megno_earlier_pct=(
            "lead_time",
            lambda x: 100 * (x < 0).mean()
        )
    )
)

display(regime_summary)

# ===== Notebook code cell 160 =====
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support
)

UNSTABLE = 0
STABLE = 1

STABILITY_THRESHOLD = 0.897767

# ============================================================
# PRIMARY BENCHMARK
# Exactly the same 128 observations for both methods
# ============================================================

df_final = df_first128[
    (df_first128["T"] >= 128)
    & df_first128["p_unstable_128"].notna()
].copy()

df_final["p_stable_128"] = (
    1.0 - df_final["p_unstable_128"]
)

df_final["dl_prediction"] = np.where(
    df_final["p_stable_128"] >= STABILITY_THRESHOLD,
    STABLE,
    UNSTABLE
).astype(int)

df_final["megno_prediction"] = (
    df_final["megno_prediction_128"].astype(int)
)

print("Final primary population:", len(df_final))
print("Unstable:", (df_final["label"] == UNSTABLE).sum())
print("Stable:", (df_final["label"] == STABLE).sum())

# ===== Notebook code cell 161 =====
# ============================================================
# CONFUSION MATRICES
# ============================================================

cm_dl = confusion_matrix(
    df_final["label"],
    df_final["dl_prediction"],
    labels=[UNSTABLE, STABLE]
)

cm_megno = confusion_matrix(
    df_final["label"],
    df_final["megno_prediction"],
    labels=[UNSTABLE, STABLE]
)

print("DL:")
print(cm_dl)

print("\nMEGNO:")
print(cm_megno)


def draw_cm(ax, cm, title):

    im = ax.imshow(cm)

    labels = ["Unstable", "Stable"]

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    ax.set_title(title)

    # Count + percentage within each TRUE class
    for i in range(2):
        row_total = cm[i].sum()

        for j in range(2):

            pct = (
                100 * cm[i, j] / row_total
                if row_total > 0 else 0
            )

            ax.text(
                j,
                i,
                f"{cm[i,j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                fontsize=12
            )


fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4.5)
)

draw_cm(
    axes[0],
    cm_dl,
    "Transformer"
)

draw_cm(
    axes[1],
    cm_megno,
    "MEGNO"
)

fig.suptitle(
    "Long-term stability prediction from the same first 128 observations",
    fontsize=14
)

plt.tight_layout()
plt.show()

# ===== Notebook code cell 162 =====
# ============================================================
# METRIC COMPARISON
# ============================================================

def compute_metrics(y_true, y_pred):

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=[UNSTABLE, STABLE],
            zero_division=0
        )
    )

    return {
        "Accuracy":
            accuracy_score(y_true, y_pred),

        "Unstable precision":
            precision[0],

        "Unstable recall":
            recall[0],

        "Unstable F1":
            f1[0],

        "Stable recall":
            recall[1],
    }


metrics = pd.DataFrame({
    "Transformer": compute_metrics(
        df_final["label"],
        df_final["dl_prediction"]
    ),

    "MEGNO": compute_metrics(
        df_final["label"],
        df_final["megno_prediction"]
    )
}).T

display(metrics)

# ===== Notebook code cell 163 =====
metrics_pct = 100 * metrics

ax = metrics_pct.T.plot(
    kind="bar",
    figsize=(10, 5)
)

ax.set_ylabel("Score [%]")
ax.set_ylim(0, 105)

ax.set_xlabel("")

ax.set_title(
    "Prediction performance at the same 128-step observation horizon"
)

ax.legend(
    title="Method",
    loc="lower right"
)

plt.xticks(
    rotation=20,
    ha="right"
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()
plt.show()

# ===== Notebook code cell 164 =====
# ============================================================
# WHAT DOES MEGNO KNOW WHEN DL PREDICTS INSTABILITY?
# ============================================================

df_warning = df_final[
    (df_final["label"] == UNSTABLE)
    & (df_final["dl_prediction"] == UNSTABLE)
].copy()

conditions = [
    (
        df_warning["t_megno_time_full"].notna()
        & (
            df_warning["t_megno_time_full"]
            < df_warning["t_dl_time"]
        )
    ),

    (
        df_warning["t_megno_time_full"].notna()
        & (
            df_warning["t_megno_time_full"]
            > df_warning["t_dl_time"]
        )
    ),

    (
        df_warning["t_megno_time_full"].notna()
        & np.isclose(
            df_warning["t_megno_time_full"],
            df_warning["t_dl_time"]
        )
    ),

    df_warning["t_megno_time_full"].isna()
]

choices = [
    "MEGNO already crossed",
    "DL anticipates MEGNO",
    "Same time",
    "No MEGNO crossing"
]

df_warning["outcome"] = np.select(
    conditions,
    choices,
    default="Other"
)

order = [
    "MEGNO already crossed",
    "DL anticipates MEGNO",
    "Same time",
    "No MEGNO crossing"
]

warning_summary = (
    df_warning["outcome"]
    .value_counts()
    .reindex(order, fill_value=0)
    .rename("N")
    .to_frame()
)

warning_summary["Percentage"] = (
    100
    * warning_summary["N"]
    / len(df_warning)
)

display(warning_summary)

# ===== Notebook code cell 165 =====
plot_df = warning_summary.reset_index()

fig, ax = plt.subplots(
    figsize=(9, 5)
)

bars = ax.bar(
    plot_df["outcome"],
    plot_df["N"]
)

for bar, n, pct in zip(
    bars,
    plot_df["N"],
    plot_df["Percentage"]
):

    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height(),
        f"{n}\n({pct:.1f}%)",
        ha="center",
        va="bottom"
    )

ax.set_ylabel(
    "True unstable systems correctly predicted by DL"
)

ax.set_title(
    "MEGNO status when the Transformer predicts long-term instability"
)

plt.xticks(
    rotation=15,
    ha="right"
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()
plt.show()

# ===== Notebook code cell 166 =====
# ============================================================
# P(stable) distribution after exactly 128 observations
# ============================================================

p_unstable_true = df_final.loc[
    df_final["label"] == UNSTABLE,
    "p_stable_128"
]

p_stable_true = df_final.loc[
    df_final["label"] == STABLE,
    "p_stable_128"
]

bins = np.linspace(
    0, 1, 41
)

plt.figure(figsize=(9, 5))

plt.hist(
    p_unstable_true,
    bins=bins,
    alpha=0.55,
    label="True unstable"
)

plt.hist(
    p_stable_true,
    bins=bins,
    alpha=0.55,
    label="True stable"
)

plt.axvline(
    STABILITY_THRESHOLD,
    linestyle="--",
    linewidth=2,
    label=f"Decision threshold = {STABILITY_THRESHOLD:.3f}"
)

plt.xlabel(
    r"$P(\mathrm{stable})$ after first 128 observations"
)

plt.ylabel(
    "Number of systems"
)

plt.title(
    "Transformer stability probability after the observation window"
)

plt.legend()
plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()
plt.show()

# ===== Notebook code cell 168 =====
import numpy as np
import pandas as pd
import torch
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

# ===== Notebook code cell 169 =====
WINDOW_SIZE = 128
UNSTABLE = 0
STABLE = 1
STABILITY_THRESHOLD = 0.897767
MEGNO_THRESHOLD = 3.0

# ===== Notebook code cell 170 =====
model.load_state_dict(torch.load(
    "/path/to/CAML/ckpts_bench/Megno-Lyapunov_TransformerAttn_best.pt",
    map_location=device
))
model.to(device)
model.eval()

# ===== Notebook code cell 171 =====
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
)

# ===== Notebook code cell 172 =====
cm_dl = np.array([
    [6994,  746],
    [ 376, 1883]
])

labels = ["Unstable", "Stable"]

fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_dl, display_labels=labels)
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("DL — matched horizon (12,800 years)")
plt.tight_layout()
plt.show()

# ===== Notebook code cell 173 =====
cm_megno = np.array([
    [5160, 2580],
    [  91, 2168]
])

labels = ["Unstable", "Stable"]

fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_megno, display_labels=labels)
disp.plot(ax=ax, cmap="Oranges", colorbar=False)
ax.set_title("MEGNO — matched horizon (12,800 years)")
plt.tight_layout()
plt.show()

# ===== Notebook code cell 174 =====
metrics_df = pd.DataFrame({
    "Method": ["DL", "MEGNO"],
    "Accuracy": [0.887789, 0.732873],
    "Unstable precision": [0.948982, 0.982670],
    "Unstable recall": [0.903618, 0.666667],
    "Unstable F1": [0.925745, 0.794396],
    "Stable precision": [0.716242, 0.456613],
    "Stable recall": [0.833555, 0.959717],
    "Stable F1": [0.770458, 0.618810],
}).set_index("Method")

# choose only the key metrics you want to show
plot_cols = ["Accuracy", "Unstable recall", "Stable recall", "Unstable F1", "Stable F1"]

ax = metrics_df[plot_cols].T.plot(kind="bar", figsize=(10, 5))
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.set_title("DL vs MEGNO — matched-horizon comparison")
ax.legend(title="")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.show()

# ===== Notebook code cell 175 =====
y_test = test_eval["targets"]          # true labels: unstable=0, stable=1
p_stable_test = test_eval["probs"]     # model probability of STABLE
THR_STABLE = 0.897767                  # selected threshold

# DL ROC
fpr_dl, tpr_dl, _ = roc_curve(y_test, p_stable_test, pos_label=1)
auc_dl = auc(fpr_dl, tpr_dl)

# DL operating point at selected threshold
pred_dl = (p_stable_test >= THR_STABLE).astype(int)
cm_dl_check = confusion_matrix(y_test, pred_dl, labels=[0, 1])

fpr_dl_point = cm_dl_check[0, 1] / cm_dl_check[0].sum()   # unstable predicted stable
tpr_dl_point = cm_dl_check[1, 1] / cm_dl_check[1].sum()   # stable recall

# MEGNO operating point from the MEGNO confusion matrix
cm_megno = np.array([
    [5160, 2580],
    [  91, 2168]
])

fpr_megno = cm_megno[0, 1] / cm_megno[0].sum()
tpr_megno = cm_megno[1, 1] / cm_megno[1].sum()

plt.figure(figsize=(6, 6))
plt.plot(fpr_dl, tpr_dl, label=f"DL ROC (AUC = {auc_dl:.3f})", linewidth=2)
plt.scatter(fpr_dl_point, tpr_dl_point, s=80, label="DL operating point")
plt.scatter(fpr_megno, tpr_megno, s=80, label="MEGNO operating point")
plt.plot([0, 1], [0, 1], "--", linewidth=1)

plt.xlabel("False positive rate (stable positive class)")
plt.ylabel("True positive rate (stable recall)")
plt.title("ROC comparison: DL vs MEGNO operating point")
plt.legend()
plt.tight_layout()
plt.show()

# ===== Notebook code cell 176 =====
# ============================================================
# HEXBIN — DL prediction time vs MEGNO crossing time
# ============================================================

fig, ax = plt.subplots(figsize=(7, 6))

hb = ax.hexbin(
    df_pairwise["t_dl_time"],
    df_pairwise["t_megno_time_full"],
    gridsize=40,
    mincnt=1,
    bins="log"
)

max_t = max(
    df_pairwise["t_dl_time"].max(),
    df_pairwise["t_megno_time_full"].max()
)

ax.plot(
    [0, max_t],
    [0, max_t],
    "--",
    linewidth=1.5,
    label="Same detection time"
)

ax.set_xlabel(r"$t_{DL}$ [years]")
ax.set_ylabel(r"$t_{MEGNO}$ [years]")

ax.set_title(
    "DL prediction time vs MEGNO threshold crossing"
)

cb = plt.colorbar(hb, ax=ax)
cb.set_label("Log number of systems")

ax.legend()

plt.tight_layout()
plt.show()

# ===== Notebook code cell 177 =====
# Example: if df_pairwise is already your final comparable unstable population
# df_pairwise = ...

fig, ax = plt.subplots(figsize=(7, 6))

hb = ax.hexbin(
    df_pairwise["t_dl_time"],
    df_pairwise["t_megno_time"],
    gridsize=40,
    mincnt=1
)

max_t = max(df_pairwise["t_dl_time"].max(), df_pairwise["t_megno_time"].max())
ax.plot([0, max_t], [0, max_t], "--", linewidth=1)

ax.set_xlabel(r"$t_{DL}$ [years]")
ax.set_ylabel(r"$t_{MEGNO}$ [years]")
ax.set_title("DL detection time vs MEGNO threshold crossing")
cb = plt.colorbar(hb, ax=ax)
cb.set_label("Number of systems")

plt.tight_layout()
plt.show()

# ===== Notebook code cell 178 =====
# df_pairwise["lead_time"] = t_megno_time - t_dl_time
# positive => DL earlier
# negative => MEGNO earlier

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df_pairwise["lead_time"].dropna(), bins=40)
ax.axvline(0, linestyle="--", linewidth=1)
ax.axvline(df_pairwise["lead_time"].median(), linewidth=1)

ax.set_xlabel(r"Lead time $t_{MEGNO} - t_{DL}$ [years]")
ax.set_ylabel("Number of systems")
ax.set_title("DL vs MEGNO lead time")
plt.tight_layout()
plt.show()

# ===== Notebook code cell 179 =====
# build groups from t_megno_time tertiles
q1 = df_pairwise["t_megno_time"].quantile(1/3)
q2 = df_pairwise["t_megno_time"].quantile(2/3)

def assign_group(t):
    if t <= q1:
        return "Early"
    elif t <= q2:
        return "Mid"
    return "Late"

df_pairwise = df_pairwise.copy()
df_pairwise["instability_group"] = df_pairwise["t_megno_time"].apply(assign_group)

fig, ax = plt.subplots(figsize=(8, 5))
groups = [
    df_pairwise.loc[df_pairwise["instability_group"] == g, "lead_time"].dropna()
    for g in ["Early", "Mid", "Late"]
]

ax.boxplot(groups, labels=["Early", "Mid", "Late"])
ax.axhline(0, linestyle="--", linewidth=1)

ax.set_ylabel(r"Lead time $t_{MEGNO} - t_{DL}$ [years]")
ax.set_title("DL–MEGNO lead time by instability regime")
plt.tight_layout()
plt.show()

# ===== Notebook code cell 180 =====
# ============================================================
# EARLY vs LATE instability regimes
# based on MEGNO first crossing time
# ============================================================

df_pairwise = df_pairwise.copy()

# Use tertiles, but only keep the two extremes
q1 = df_pairwise["t_megno_time_full"].quantile(1/3)
q2 = df_pairwise["t_megno_time_full"].quantile(2/3)

print(f"Early boundary: <= {q1:.0f} years")
print(f"Late boundary:  > {q2:.0f} years")

df_pairwise["instability_group"] = np.where(
    df_pairwise["t_megno_time_full"] <= q1,
    "Early",
    np.where(
        df_pairwise["t_megno_time_full"] > q2,
        "Late",
        "Mid"
    )
)

# Keep only Early and Late
df_extremes = df_pairwise[
    df_pairwise["instability_group"].isin(["Early", "Late"])
].copy()

early = df_extremes.loc[
    df_extremes["instability_group"] == "Early",
    "lead_time"
].dropna()

late = df_extremes.loc[
    df_extremes["instability_group"] == "Late",
    "lead_time"
].dropna()

fig, ax = plt.subplots(figsize=(7, 5))

ax.boxplot(
    [early, late],
    tick_labels=["Early", "Late"],
    showfliers=False
)

ax.axhline(
    0,
    linestyle="--",
    linewidth=1.5,
    label="Same detection time"
)

ax.set_ylabel(
    r"Lead time $t_{MEGNO} - t_{DL}$ [years]"
)

ax.set_xlabel(
    "Instability regime"
)

ax.set_title(
    "DL–MEGNO lead time: early vs late instabilities"
)

ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

# ===== Notebook code cell 181 =====
print("rows exists:", "rows" in globals())

if "rows" in globals():
    print("Number of saved rows:", len(rows))

# ===== Notebook code cell 182 =====
df_whole_temporal = pd.DataFrame(rows)

print(df_whole_temporal.shape)
print(df_whole_temporal.columns.tolist())

# ===== Notebook code cell 183 =====
print(df_whole_temporal.shape)
print(df_whole_temporal.columns.tolist())
display(df_whole_temporal.head())

# ===== Notebook code cell 184 =====
df_whole_temporal = pd.DataFrame(rows)

# ===== Notebook code cell 185 =====
print("shape:", df_whole_temporal.shape)
print("columns:", df_whole_temporal.columns.tolist())
display(df_whole_temporal.head())

# ===== Notebook code cell 186 =====
for name, obj in list(globals().items()):
    if isinstance(obj, pd.DataFrame):
        cols = obj.columns.tolist()

        if any(
            c in cols
            for c in [
                "t_dl_time",
                "t_megno_time",
                "t_megno_time_full",
                "dl_detected",
                "megno_detected",
                "lead_time"
            ]
        ):
            print(
                "\nDATAFRAME:", name,
                "\nshape:", obj.shape,
                "\ncolumns:", cols
            )

# ===== Notebook code cell 187 =====
for name in [
    "df_correct_both",
    "df_pairwise",
    "df_whole_temporal",
    "df_master",
    "df_lead"
]:
    if name in globals():
        obj = globals()[name]
        print(
            "\n", name,
            obj.shape,
            obj.columns.tolist()
        )

# ===== Notebook code cell 188 =====
UNSTABLE = 0

df_pairwise = df_whole_temporal[
    (df_whole_temporal["label"] == UNSTABLE)
    & (df_whole_temporal["dl_detected"] == True)
    & (df_whole_temporal["megno_detected"] == True)
].copy()

df_pairwise["lead_time"] = (
    df_pairwise["t_megno_time"]
    - df_pairwise["t_dl_time"]
)

print("Comparable true unstable systems:", len(df_pairwise))

print(
    "DL earlier:",
    (df_pairwise["lead_time"] > 0).sum(),
    f"({100*(df_pairwise['lead_time'] > 0).mean():.2f}%)"
)

print(
    "MEGNO earlier:",
    (df_pairwise["lead_time"] < 0).sum(),
    f"({100*(df_pairwise['lead_time'] < 0).mean():.2f}%)"
)

print(
    "Same:",
    np.isclose(df_pairwise["lead_time"], 0).sum()
)

print(
    "Median lead:",
    df_pairwise["lead_time"].median()
)

# ===== Notebook code cell 189 =====
# ============================================================
# HEXBIN — FINAL FIXED-HORIZON ANALYSIS
# N = 6707
# ============================================================

fig, ax = plt.subplots(figsize=(7, 6))

hb = ax.hexbin(
    df_pairwise["t_dl_time"],
    df_pairwise["t_megno_time_full"],
    gridsize=40,
    mincnt=1,
    bins="log"
)

max_t = max(
    df_pairwise["t_dl_time"].max(),
    df_pairwise["t_megno_time_full"].max()
)

ax.plot(
    [0, max_t],
    [0, max_t],
    "--",
    linewidth=1.5,
    label="Same detection time"
)

ax.set_xlabel(r"$t_{DL}$ [years]")
ax.set_ylabel(r"$t_{MEGNO}$ [years]")

ax.set_title(
    "DL prediction time vs MEGNO threshold crossing"
)

cb = plt.colorbar(hb, ax=ax)
cb.set_label("Log number of systems")

ax.legend()
plt.tight_layout()
plt.show()

# ===== Notebook code cell 190 =====
fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(
    df_pairwise["lead_time"].dropna(),
    bins=50
)

ax.axvline(
    0,
    linestyle="--",
    linewidth=1.5,
    label="Same detection time"
)

median_lead = df_pairwise["lead_time"].median()

ax.axvline(
    median_lead,
    linewidth=1.5,
    label=f"Median = {median_lead:.0f} years"
)

ax.set_xlabel(
    r"Lead time $t_{MEGNO} - t_{DL}$ [years]"
)

ax.set_ylabel("Number of systems")

ax.set_title(
    "DL vs MEGNO prediction lead time"
)

ax.legend()
plt.tight_layout()
plt.show()

# ===== Notebook code cell 191 =====
# ============================================================
# EARLY vs LATE
# Based on first MEGNO crossing time
# ============================================================

df_pairwise = df_pairwise.copy()

q1 = df_pairwise["t_megno_time_full"].quantile(1/3)
q2 = df_pairwise["t_megno_time_full"].quantile(2/3)

print(f"Early: t_MEGNO <= {q1:.0f} years")
print(f"Late : t_MEGNO >  {q2:.0f} years")

df_pairwise["instability_group"] = np.select(
    [
        df_pairwise["t_megno_time_full"] <= q1,
        df_pairwise["t_megno_time_full"] > q2
    ],
    [
        "Early",
        "Late"
    ],
    default="Mid"
)

df_extremes = df_pairwise[
    df_pairwise["instability_group"].isin(["Early", "Late"])
].copy()

early = df_extremes.loc[
    df_extremes["instability_group"] == "Early",
    "lead_time"
].dropna()

late = df_extremes.loc[
    df_extremes["instability_group"] == "Late",
    "lead_time"
].dropna()

fig, ax = plt.subplots(figsize=(7, 5))

ax.boxplot(
    [early, late],
    tick_labels=["Early", "Late"],
    showfliers=False
)

ax.axhline(
    0,
    linestyle="--",
    linewidth=1.5,
    label="Same prediction time"
)

ax.set_ylabel(
    r"Lead time $t_{MEGNO} - t_{DL}$ [years]"
)

ax.set_title(
    "DL–MEGNO lead time: early vs late instabilities"
)

ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

# ===== Notebook code cell 192 =====
summary_regimes = (
    df_extremes
    .groupby("instability_group")
    .agg(
        N=("lead_time", "size"),
        median_lead=("lead_time", "median"),
        mean_lead=("lead_time", "mean"),
        dl_earlier_pct=(
            "lead_time",
            lambda x: 100 * (x > 0).mean()
        ),
        megno_earlier_pct=(
            "lead_time",
            lambda x: 100 * (x < 0).mean()
        )
    )
)

display(summary_regimes.loc[["Early", "Late"]])

# ===== Notebook code cell 193 =====
UNSTABLE = 0

df_pairwise = df_whole_temporal[
    (df_whole_temporal["label"] == UNSTABLE)
    & (df_whole_temporal["dl_prediction"] == UNSTABLE)   # DL final prediction correct
    & (df_whole_temporal["megno_detected"])              # MEGNO eventually detects
    & (df_whole_temporal["dl_detected"])                 # DL temporal detection available
].copy()

df_pairwise["lead_time"] = (
    df_pairwise["t_megno_time"] - df_pairwise["t_dl_time"]
)

# ===== Notebook code cell 194 =====
# ============================================================
# Continuous MEGNO score over the matched observation horizon
# ============================================================

max_megno_observed = []

for _, row in tqdm(
    df_matched_stability.iterrows(),
    total=len(df_matched_stability),
    desc="Computing max MEGNO"
):
    raw = pq.read_table(
        runstring_to_parquet_path(row["runstring"]),
        memory_map=True
    ).to_pandas()

    # Same information horizon as DL
    L = min(len(raw), 128)

    if L == 0:
        max_megno_observed.append(np.nan)
        continue

    megno_values = raw["megno"].to_numpy()[:L]

    if np.all(np.isnan(megno_values)):
        max_megno_observed.append(np.nan)
    else:
        max_megno_observed.append(
            float(np.nanmax(megno_values))
        )

df_matched_stability = df_matched_stability.copy()

df_matched_stability["max_megno_observed"] = (
    max_megno_observed
)

display(
    df_matched_stability[
        [
            "runstring",
            "label",
            "T",
            "p_unstable_128",
            "max_megno_observed"
        ]
    ].head()
)

# ===== Notebook code cell 195 =====
from sklearn.metrics import roc_auc_score

# For AUC:
# 1 = unstable
# 0 = stable
y_unstable = (
    df_matched_stability["label"] == UNSTABLE
).astype(int)

# Transformer score:
# higher = more likely unstable
score_dl = df_matched_stability[
    "p_unstable_128"
]

# MEGNO score:
# higher = stronger chaos / instability indication
score_megno = df_matched_stability[
    "max_megno_observed"
]

# DL
auc_dl = roc_auc_score(
    y_unstable,
    score_dl
)

# MEGNO — remove possible NaNs
valid = score_megno.notna()

auc_megno = roc_auc_score(
    y_unstable[valid],
    score_megno[valid]
)

print(f"DL AUC:    {auc_dl:.4f}")
print(f"MEGNO AUC: {auc_megno:.4f}")
print("MEGNO AUC systems:", valid.sum())

# ===== Notebook code cell 196 =====

