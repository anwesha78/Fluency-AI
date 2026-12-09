"""SEP-28k manifests, labels, datasets and samplers."""

from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler

import audio_io
from config import AUDIO_DIR

LABELS = [
    "Block",
    "Interjection",
    "NoStutteredWords",
    "Prolongation",
    "SoundRep",
    "WordRep",
]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
ID_TO_LABEL = {i: label for label, i in LABEL_TO_ID.items()}

# Raw SEP-28k vote columns from which the majority label is derived. The order
# matters: pandas idxmax breaks ties by taking the first column (see
# sep28k_prepare.py), so this must match LABEL_COLUMNS there.
VOTE_COLUMNS = [
    "Prolongation",
    "Block",
    "SoundRep",
    "WordRep",
    "Interjection",
    "NoStutteredWords",
]

SAMPLE_RATE = 16000
CLIP_SAMPLES = 3 * SAMPLE_RATE
KEY_COLUMNS = ["Show", "EpId", "ClipId"]


def majority_label(votes: pd.DataFrame, min_votes: int = 2) -> pd.Series:
    """Majority label per clip, NaN where no class reaches min_votes."""
    label = votes[VOTE_COLUMNS].idxmax(axis=1)
    return label.where(votes[VOTE_COLUMNS].max(axis=1) >= min_votes)


def read_manifest(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"Show", "EpId", "ClipId", "Start", "Stop", "majority_label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    unknown = set(df["majority_label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"{path} has unknown labels {sorted(unknown)}")
    df["Show"] = df["Show"].astype(str).str.strip()
    return df.reset_index(drop=True)


def episode_ids(df: pd.DataFrame) -> set:
    return set(zip(df["Show"].astype(str).str.strip(), df["EpId"].astype(int)))


def check_episode_disjoint(splits: dict) -> None:
    """Raise if any (Show, EpId) episode occurs in more than one split."""
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = episode_ids(splits[a]) & episode_ids(splits[b])
            if shared:
                raise AssertionError(
                    f"Episodes shared by {a} and {b}: {sorted(shared)[:5]} "
                    f"({len(shared)} total)"
                )


def class_counts(df: pd.DataFrame) -> np.ndarray:
    return df["majority_label"].map(LABEL_TO_ID).value_counts().reindex(
        range(len(LABELS)), fill_value=0
    ).to_numpy()


def inverse_frequency_weights(df: pd.DataFrame) -> torch.Tensor:
    """N / (K * n_c): the scheme behind the legacy weighted runs."""
    counts = class_counts(df).astype(np.float64)
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


def balanced_sampler(df: pd.DataFrame, seed: int = 0) -> WeightedRandomSampler:
    """Sample every class equally often in expectation (with replacement)."""
    counts = class_counts(df)
    ids = df["majority_label"].map(LABEL_TO_ID).to_numpy()
    sample_weights = 1.0 / counts[ids]
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(df),
        replacement=True,
        generator=generator,
    )


def fit_to_length(clip: torch.Tensor, length: int = CLIP_SAMPLES) -> torch.Tensor:
    if clip.numel() < length:
        return F.pad(clip, (0, length - clip.numel()))
    return clip[:length]


class ClipDataset(Dataset):
    """Returns (waveform[CLIP_SAMPLES], extra_features[k], label).

    Reads pre-cut clips (DATA_DIR/clips/...) and falls back to slicing the
    episode WAV (DATA_DIR/audio/<Show>/<EpId>.wav), as the legacy scripts did.
    extra_features: optional DataFrame aligned row-by-row with df (e.g. the
    standardised Whisper features used for fusion).
    """

    def __init__(self, df, augment=None, extra_features=None, max_cached_episodes=2):
        self.df = df.reset_index(drop=True)
        self.labels = self.df["majority_label"].map(LABEL_TO_ID).to_numpy()
        self.augment = augment
        self.extra = None
        if extra_features is not None:
            if len(extra_features) != len(self.df):
                raise ValueError("extra_features must align with the manifest")
            self.extra = torch.tensor(np.asarray(extra_features, dtype=np.float32))
        self.max_cached_episodes = max_cached_episodes
        self._episodes = OrderedDict()

    def __len__(self):
        return len(self.df)

    def _episode(self, show, epid):
        key = (show, epid)
        if key not in self._episodes:
            waveform, sr = audio_io.load(AUDIO_DIR / show / f"{epid}.wav")
            if sr != SAMPLE_RATE:
                import torchaudio

                waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
            self._episodes[key] = waveform.mean(dim=0)
            while len(self._episodes) > self.max_cached_episodes:
                self._episodes.popitem(last=False)
        return self._episodes[key]

    def load_clip(self, idx) -> torch.Tensor:
        row = self.df.iloc[idx]
        clip = audio_io.load_mirror_clip(row, SAMPLE_RATE)
        if clip is None:
            episode = self._episode(str(row["Show"]), int(row["EpId"]))
            clip = episode[int(row["Start"]):int(row["Stop"])]
        return fit_to_length(clip)

    def __getitem__(self, idx):
        clip = self.load_clip(idx)
        if self.augment is not None:
            clip = fit_to_length(self.augment(clip))
        extra = self.extra[idx] if self.extra is not None else torch.zeros(0)
        return clip, extra, torch.tensor(self.labels[idx], dtype=torch.long)
