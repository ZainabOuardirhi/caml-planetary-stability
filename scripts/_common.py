from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from caml.constants import *
from caml.data.io import (
    filter_existing_parquets,
    load_labels,
    load_masses,
    merge_metadata,
    runstring_to_parquet_path,
)
from caml.data.preprocessing import fit_mass_scaler, prepare_sequence
from caml.data.splits import deterministic_split
from caml.models.transformer import StabilityTransformerWithAttention
from caml.evaluation.inference import load_checkpoint


def load_paths(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def prepare_metadata(cfg):
    labels = load_labels(cfg["labels_path"])
    masses = load_masses(cfg["masses_path"])
    metadata = merge_metadata(labels, masses)
    metadata, missing = filter_existing_parquets(metadata, cfg["parquet_dir"])
    mass_mean, mass_std = fit_mass_scaler(metadata)
    train, val, test = deterministic_split(metadata)
    return metadata, missing, train, val, test, mass_mean, mass_std


def build_selected_model(device):
    return StabilityTransformerWithAttention(
        input_dim=23,
        model_dim=128,
        n_heads=4,
        n_layers=4,
        ff_dim=256,
        p_drop=0.1,
    ).to(device)


def load_selected_model(cfg, device):
    model = build_selected_model(device)
    return load_checkpoint(model, cfg["checkpoint_path"], device)
