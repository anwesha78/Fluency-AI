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
