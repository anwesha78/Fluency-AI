"""Shared paths and device selection for all Fluency AI scripts.

Paths are resolved relative to the repository root, so scripts work on
macOS, Linux and Windows regardless of the current working directory.

Overrides (optional environment variables):
    FLUENCY_DATA_DIR  - folder holding the SEP-28k manifests, audio/ and
                        checkpoints (default: <repo>/data/sep28k)
    FLUENCY_DEVICE    - force a torch device, e.g. "cpu", "mps", "cuda"
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(
    os.environ.get("FLUENCY_DATA_DIR", PROJECT_ROOT / "data" / "sep28k")
).expanduser().resolve()

AUDIO_DIR = DATA_DIR / "audio"

# Raw SEP-28k release (labels + episodes CSVs), used by sep28k_prepare.py.
RAW_SEP28K_DIR = PROJECT_ROOT / "sep28k"


def get_device():
    """Return the best available torch device: CUDA, then Apple MPS, then CPU."""
    import torch

    forced = os.environ.get("FLUENCY_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def attn_implementation():
    """Attention kernel for HuBERT/Wav2Vec2 encoders.

    PyTorch's fused SDPA kernel on Apple MPS does not support dropout, and the
    training scripts call model.train() on the whole model (frozen encoder
    included), so encoder dropout is active. "eager" computes the same thing
    and works everywhere; CUDA/CPU keep the faster "sdpa" kernel.
    """
    return "eager" if get_device().type == "mps" else "sdpa"
