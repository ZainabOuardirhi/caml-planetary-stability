import numpy as np

from caml.constants import MASS_COLS, REPORT_TEMPORAL_FEATURES, WINDOW_SIZE, YEARS_PER_TIMESTEP


def fit_mass_scaler(metadata):
    mean = metadata[MASS_COLS].mean().to_numpy(np.float32)
    std = metadata[MASS_COLS].std().to_numpy(np.float32)
    std[std < 1e-12] = 1e-12
    return mean, std


def normalize_temporal_features(x):
    x = np.asarray(x, dtype=np.float32)
    mu = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1e-8
    return (x - mu) / std


def prepare_sequence(
    df_raw,
    mass_vec,
    mass_mean,
    mass_std,
    feature_cols=REPORT_TEMPORAL_FEATURES,
    stride=1,
):
    df_s = df_raw.iloc[::stride].copy()
    x = df_s[feature_cols].to_numpy(np.float32)
    x = np.nan_to_num(x)

    if len(x) == 0:
        raise ValueError("Empty trajectory")

    x = normalize_temporal_features(x)

    m = np.asarray(mass_vec, dtype=np.float32)
    m = (m - mass_mean) / mass_std
    x = np.concatenate(
        [x, np.repeat(m[None, :], len(x), axis=0)],
        axis=1,
    )

    if "temps" in df_s.columns:
        times = df_s["temps"].to_numpy()
    else:
        times = np.arange(len(df_s), dtype=float) * YEARS_PER_TIMESTEP

    megno = df_s["megno"].to_numpy() if "megno" in df_s.columns else None
    return x, times, megno


def pad_to_window(x, window_size=WINDOW_SIZE):
    t, d = x.shape
    used = min(t, window_size)

    padded = np.zeros((1, window_size, d), dtype=np.float32)
    mask = np.ones((1, window_size), dtype=np.bool_)
    padded[0, :used] = x[:used]
    mask[0, :used] = False
    return padded, mask, used


def latest_window(x, end_length, window_size=WINDOW_SIZE):
    if end_length < window_size:
        raise ValueError("A complete latest window requires end_length >= window_size")
    return x[end_length - window_size:end_length]
