import numpy as np
import torch


@torch.no_grad()
def predict_first_horizon(model, x_np, device, window_size=128):
    t, d = x_np.shape
    if t == 0:
        return np.nan

    length = min(t, window_size)
    xpad = np.zeros((1, window_size, d), dtype=np.float32)
    mask = np.ones((1, window_size), dtype=np.bool_)

    xpad[0, :length] = x_np[:length]
    mask[0, :length] = False

    x_t = torch.from_numpy(xpad).to(device)
    mask_t = torch.from_numpy(mask).to(device)

    logits = model(x_t, key_padding_mask=mask_t)
    p_stable = torch.sigmoid(logits.reshape(-1))[0].item()
    return 1.0 - p_stable


def megno_prediction_within_horizon(
    megno,
    length,
    threshold=3.0,
):
    values = np.asarray(megno)[:length]
    detected = bool(np.any(values > threshold))
    return 0 if detected else 1


def first_megno_crossing_time(
    megno,
    times,
    threshold=3.0,
):
    hits = np.where(np.asarray(megno) > threshold)[0]
    if len(hits) == 0:
        return np.nan
    return float(np.asarray(times)[int(hits[0])])


@torch.no_grad()
def predict_p_unstable_at_lengths(
    model,
    x_np,
    lengths,
    device,
    window_size=128,
):
    lengths = np.asarray(lengths, dtype=int)
    if len(lengths) == 0:
        return np.array([], dtype=float)

    windows = np.stack(
        [x_np[length - window_size : length] for length in lengths]
    ).astype(np.float32)

    x_t = torch.from_numpy(windows).to(device)
    mask_t = torch.zeros(
        (len(lengths), window_size),
        dtype=torch.bool,
        device=device,
    )

    logits = model(x_t, key_padding_mask=mask_t)
    p_stable = torch.sigmoid(logits.reshape(-1))
    return (1.0 - p_stable).cpu().numpy()
