"""WAV I/O with the same interface as torchaudio.load / torchaudio.save.

torchaudio >= 2.9 routes load/save through TorchCodec (which also needs
FFmpeg). soundfile reads the SEP-28k WAVs directly, on every platform.
"""

import soundfile as sf
import torch


def load(path, frame_offset=0, num_frames=-1):
    """Return (waveform [channels, frames] float32 in [-1, 1], sample_rate)."""
    data, sr = sf.read(
        str(path),
        start=frame_offset,
        frames=num_frames,
        dtype="float32",
        always_2d=True,
    )
    return torch.from_numpy(data.T.copy()), sr


def save(path, waveform, sample_rate):
    """Write a [channels, frames] (or [frames]) tensor as 16-bit PCM WAV."""
    data = waveform.detach().cpu()
    if data.dim() == 1:
        data = data.unsqueeze(0)
    sf.write(str(path), data.T.numpy(), sample_rate, subtype="PCM_16")


def clip_path(row):
    """Pre-cut clip location: <DATA_DIR>/clips/<Show>/<EpId>/<ClipId>.wav.

    Filled from the Hugging Face SEP-28k mirror (prepare_hf_mirror.py); the
    clips are the Start:Stop slices of the 16 kHz episode audio.
    """
    from config import DATA_DIR

    stem = (
        DATA_DIR
        / "clips"
        / str(row["Show"]).strip()
        / str(int(row["EpId"]))
        / str(int(row["ClipId"]))
    )
    wav = stem.with_suffix(".wav")
    # The Kaggle copy stores the same samples as FLAC (lossless, half the size).
    return wav if wav.exists() else stem.with_suffix(".flac")


def load_mirror_clip(row, sample_rate=16000):
    """Return a mono clip tensor [samples] if a pre-cut clip exists, else None."""
    path = clip_path(row)
    if not path.exists():
        return None
    waveform, sr = load(path)
    if sr != sample_rate:
        import torchaudio

        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
    return waveform.mean(dim=0)
