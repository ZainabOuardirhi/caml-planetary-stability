import numpy as np
import torch

from caml.constants import WINDOW_SIZE
from caml.data.preprocessing import pad_to_window


def load_checkpoint(model, path, device):
    obj = torch.load(path, map_location=device)
    state = obj.get("model_state", obj) if isinstance(obj, dict) else obj
    model.load_state_dict(state)
    return model


@torch.no_grad()
def predict_p_stable_padded(model, x_np, device, window_size=WINDOW_SIZE):
    xpad, mask, _ = pad_to_window(x_np, window_size=window_size)
    x_t = torch.from_numpy(xpad).to(device)
    mask_t = torch.from_numpy(mask).to(device)
    logits = model(x_t, key_padding_mask=mask_t)
    return float(torch.sigmoid(logits.reshape(-1)[0]).item())


@torch.no_grad()
def predict_p_unstable_latest_windows(
    model,
    x_np,
    lengths,
    device,
    window_size=WINDOW_SIZE,
):
    lengths = np.asarray(lengths, dtype=int)
    if len(lengths) == 0:
        return np.array([], dtype=float)

    windows = np.stack(
        [x_np[length - window_size:length] for length in lengths]
    ).astype(np.float32)

    x_t = torch.from_numpy(windows).to(device)
    mask = torch.zeros(
        (len(lengths), window_size),
        dtype=torch.bool,
        device=device,
    )
    logits = model(x_t, key_padding_mask=mask)
    p_stable = torch.sigmoid(logits.reshape(-1))
    return (1.0 - p_stable).cpu().numpy()


def megno_prediction(megno, length, threshold=3.0):
    values = np.asarray(megno)[:length]
    return 0 if np.any(values > threshold) else 1


def first_megno_crossing(megno, times, threshold=3.0):
    hits = np.where(np.asarray(megno) > threshold)[0]
    if len(hits) == 0:
        return np.nan
    return float(np.asarray(times)[int(hits[0])])
