import random

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, DataLoader

from caml.constants import LABEL_COL, MASS_COLS, RUNSTRING_COL, WINDOW_SIZE
from caml.data.io import runstring_to_parquet_path
from caml.data.preprocessing import prepare_sequence


class ParquetWindowDataset(Dataset):
    def __init__(
        self,
        metadata,
        parquet_dir,
        mass_mean,
        mass_std,
        feature_cols,
        window_size=WINDOW_SIZE,
        random_window=True,
    ):
        self.metadata = metadata.reset_index(drop=True)
        self.parquet_dir = parquet_dir
        self.mass_mean = mass_mean
        self.mass_std = mass_std
        self.feature_cols = feature_cols
        self.window_size = window_size
        self.random_window = random_window

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        row = self.metadata.iloc[index]
        raw = pq.read_table(
            runstring_to_parquet_path(row[RUNSTRING_COL], self.parquet_dir),
            memory_map=True,
        ).to_pandas()

        if len(raw) == 0:
            x = np.zeros((self.window_size, len(self.feature_cols) + len(MASS_COLS)), dtype=np.float32)
            length = 0
        else:
            x, _, _ = prepare_sequence(
                raw,
                row[MASS_COLS].to_numpy(np.float32),
                self.mass_mean,
                self.mass_std,
                feature_cols=self.feature_cols,
            )
            if len(x) > self.window_size:
                if self.random_window:
                    start = random.randint(0, len(x) - self.window_size)
                else:
                    start = 0
                x = x[start:start + self.window_size]
            length = min(len(x), self.window_size)

        return x.astype(np.float32), int(row[LABEL_COL]), length


def collate_fixed_windows(batch, window_size=WINDOW_SIZE):
    d = batch[0][0].shape[1]
    x = np.zeros((len(batch), window_size, d), dtype=np.float32)
    mask = np.ones((len(batch), window_size), dtype=np.bool_)
    y = np.zeros(len(batch), dtype=np.float32)

    for i, (seq, label, length) in enumerate(batch):
        used = min(length, window_size)
        if used > 0:
            x[i, :used] = seq[:used]
            mask[i, :used] = False
        y[i] = label

    return (
        torch.from_numpy(x),
        torch.from_numpy(y),
        torch.from_numpy(mask),
    )


def make_loader(dataset, batch_size=16, shuffle=False, num_workers=4):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fixed_windows,
    )
