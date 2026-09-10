import re
from pathlib import Path

import numpy as np
import pandas as pd


BASE_FEATURES = [
    "a1", "e1", "i1", "Omega1", "omega1", "M1",
    "a2", "e2", "i2", "Omega2", "omega2", "M2",
    "a3", "e3", "i3", "Omega3", "omega3", "M3",
]
FEATURES_COLS = BASE_FEATURES + ["megno", "lyapunov"]
MASS_COLS = ["m1", "m2", "m3"]


def extract_rid(value):
    stem = Path(str(value)).stem
    digits = re.findall(r"\d+", stem)
    if not digits:
        raise ValueError(f"Cannot extract run id from {value!r}")
    return int(digits[-1])


def parquet_path(runstring, parquet_dir):
    rid = extract_rid(runstring)
    return Path(parquet_dir) / f"param{rid:07d}.parquet"


def prepare_sequence(
    df_raw,
    mass_vec,
    mass_mean,
    mass_std,
    features_cols=FEATURES_COLS,
    stride=1,
    years_per_timestep=100,
):
    df_s = df_raw.iloc[::stride].copy()

    x = df_s[features_cols].to_numpy(np.float32)
    x = np.nan_to_num(x)

    if len(x) == 0:
        raise ValueError("Empty trajectory")

    mu = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1e-8
    x = (x - mu) / std

    m = np.asarray(mass_vec, dtype=np.float32)
    mass_std = np.asarray(mass_std, dtype=np.float32).copy()
    mass_std[mass_std < 1e-12] = 1e-12
    m = (m - np.asarray(mass_mean, dtype=np.float32)) / mass_std

    x = np.concatenate(
        [x, np.repeat(m[None, :], len(x), axis=0)],
        axis=1,
    )

    if "temps" in df_s.columns:
        times = df_s["temps"].to_numpy()
    else:
        times = np.arange(len(df_s)) * years_per_timestep

    megno = (
        df_s["megno"].to_numpy()
        if "megno" in df_s.columns
        else None
    )

    return x, times, megno


def pad_to_window(x_np, window_size=128):
    t, d = x_np.shape
    real_length = min(t, window_size)

    xpad = np.zeros((1, window_size, d), dtype=np.float32)
    mask = np.ones((1, window_size), dtype=np.bool_)

    xpad[0, :real_length] = x_np[:real_length]
    mask[0, :real_length] = False

    return xpad, mask, real_length
