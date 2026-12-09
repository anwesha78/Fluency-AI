"""Config loading and object construction shared by train and evaluate."""

import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from config import DATA_DIR, PROJECT_ROOT
from stutter.models import SSLClassifier

OUTPUT_ROOT = Path(os.environ.get("STUTTER_OUTPUT_DIR", PROJECT_ROOT / "outputs"))

DEFAULTS = {
    "name": None,
    "seed": 42,
    "data": {
        "train": "train_audio.csv",
        "val": "val_audio.csv",
        "asr_features": None,  # {"train": csv, "val": csv, "test": csv, ...}
    },
    "model": {
        "encoder": "facebook/hubert-base-ls960",
        "layer_agg": "last",
        "pooling": "mean",
        "trainable_layers": 0,
        "normalize_input": None,  # None = what the encoder was pretrained with
        "head_hidden": 256,
        "dropout": 0.3,
        "spec_augment": {"mask_time_prob": 0.0, "mask_feature_prob": 0.0},
    },
    "train": {
        "epochs": 5,
        "batch_size": 8,
        "head_lr": 1e-3,
        "encoder_lr": 5e-5,
        "layer_decay": 0.8,
        "weight_decay": 1e-4,
        "warmup_ratio": 0.0,
        "loss": "ce",
        "focal_gamma": 2.0,
        "label_smoothing": 0.0,
        "sampler": "random",
        "select_metric": "macro_f1",  # or "loss" (legacy)
        "patience": None,
        "grad_clip": 1.0,
        "num_workers": 0,
        "amp": True,
    },
    "augment": None,
}

ASR_KEY_COLUMNS = ["Show", "EpId", "Start", "Stop"]  # as written by cache_asr_features.py

ASR_FEATURE_COLUMNS = [
    "word_count",
    "filler_count",
    "adjacent_repeat_count",
    "char_repeat_count",
    "repeated_word_rate",
    "filler_rate",
    "avg_word_duration",
    "short_word_rate",
]


def deep_merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path, overrides=()):
    """Load YAML (with optional `base:` inheritance) on top of DEFAULTS.

    overrides: "train.epochs=1"-style strings, values parsed as YAML.
    """
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    base = raw.pop("base", None)
    own_name = raw.pop("name", None)  # names are never inherited from a base
    cfg = load_config(path.parent / base) if base else copy.deepcopy(DEFAULTS)
    cfg = deep_merge(cfg, raw)
    cfg["name"] = own_name or path.stem
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for part in parents:
            if not isinstance(node.get(part), dict):  # e.g. augment: None
                node[part] = {}
            node = node[part]
        node[leaf] = yaml.safe_load(value)
    return cfg


def flatten(cfg, prefix=""):
    flat = {}
    for key, value in cfg.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = json.dumps(value) if isinstance(value, (list, tuple)) else value
    return flat


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_data_path(name):
    path = Path(name)
    return path if path.is_absolute() else DATA_DIR / path


def build_model(cfg, extra_dim=0, encoder_config=None):
    m = cfg["model"]
    return SSLClassifier(
        encoder_name=None if encoder_config is not None else m["encoder"],
        encoder_config=encoder_config,
        layer_agg=m["layer_agg"],
        pooling=m["pooling"],
        trainable_layers=m["trainable_layers"],
        extra_dim=extra_dim,
        head_hidden=m["head_hidden"],
        dropout=m["dropout"],
        normalize_input=m["normalize_input"],
        spec_augment=m["spec_augment"],
    )


def load_asr_features(df, csv_path, stats=None):
    """Align cached Whisper features to a manifest and standardise them.

    Returns (features [N, 9], stats). The 9th column flags clips without
    features (left at 0 after standardisation, i.e. the training mean).
    stats: (mean, std) from the training split; computed when None.
    """
    feats = pd.read_csv(csv_path)
    feats["Show"] = feats["Show"].astype(str).str.strip()
    keys = ASR_KEY_COLUMNS
    left = df[keys].assign(Show=df["Show"].astype(str).str.strip())
    merged = left.merge(
        feats[keys + ASR_FEATURE_COLUMNS].drop_duplicates(keys),
        on=keys,
        how="left",
    )
    values = merged[ASR_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    missing = np.isnan(values).any(axis=1)
    if stats is None:
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0) + 1e-6
        stats = (mean.tolist(), std.tolist())
    mean, std = map(np.asarray, stats)
    values = np.nan_to_num((values - mean) / std, nan=0.0)
    values = np.concatenate([values, missing[:, None].astype(np.float64)], axis=1)
    return values.astype(np.float32), stats
