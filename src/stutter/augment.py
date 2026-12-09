"""Waveform augmentation for 3 s, 16 kHz clips (applied on CPU in workers).

- additive noise at a random SNR: real recordings (ESC-50 / MUSAN / DEMAND
  files under noise_dir) when available, otherwise white noise
- speed perturbation (Kaldi-style resampling; changes tempo and pitch)
- pitch shift with unchanged duration: phase-vocoder time stretch followed by
  resampling, like librosa.effects.pitch_shift, but with small-integer
  frequency ratios so resampling is cheap (~a few ms instead of ~1 s)

SpecAugment is not here: the HF encoders implement it on their latent
features (mask_time_prob / mask_feature_prob), see models.load_encoder.
"""

import random
from pathlib import Path

import torch
import torchaudio.functional as AF

import audio_io

SAMPLE_RATE = 16000

# pitch factor -> (p, q) with p/q close to 2**(semitones/12)
PITCH_RATIOS = {-2: (8, 9), -1: (15, 16), 1: (17, 16), 2: (9, 8)}


def mix_at_snr(clean, noise, snr_db):
    """Scale noise so that 10*log10(P_clean / P_noise) == snr_db, then add."""
    if noise.numel() < clean.numel():
        noise = noise.repeat(clean.numel() // noise.numel() + 1)
    noise = noise[: clean.numel()]
    p_clean = clean.pow(2).mean().clamp_min(1e-10)
    p_noise = noise.pow(2).mean().clamp_min(1e-10)
    scale = torch.sqrt(p_clean / (p_noise * 10 ** (snr_db / 10)))
    return clean + scale * noise


def time_stretch(x, rate, n_fft=512, hop=128):
    """Change duration by 1/rate without changing pitch (phase vocoder)."""
    window = torch.hann_window(n_fft)
    spec = torch.stft(x, n_fft, hop, window=window, return_complex=True)
    phase_advance = torch.linspace(0, torch.pi * hop, spec.shape[-2])[..., None]
    stretched = AF.phase_vocoder(spec, rate, phase_advance)
    length = int(round(x.numel() / rate))
    return torch.istft(stretched, n_fft, hop, window=window, length=length)


def pitch_shift(x, semitones):
    p, q = PITCH_RATIOS[semitones]
    # Stretch to p/q of the duration, then resample by q/p: same duration,
    # all frequencies multiplied by p/q.
    stretched = time_stretch(x, rate=q / p)
    return AF.resample(stretched, orig_freq=p, new_freq=q)


def speed_perturb(x, factor):
    # Treat the clip as recorded at sr*factor and resample to sr.
    num = int(round(factor * 10))
    return AF.resample(x, orig_freq=num, new_freq=10)


class Augmenter:
    def __init__(
        self,
        p_noise=0.5,
        snr_range=(5.0, 20.0),
        noise_dir=None,
        p_speed=0.3,
        speeds=(0.9, 1.1),
        p_pitch=0.3,
        semitones=(-2, -1, 1, 2),
        seed=None,
    ):
        self.p_noise, self.snr_range = p_noise, snr_range
        self.p_speed, self.speeds = p_speed, speeds
        self.p_pitch, self.semitones = p_pitch, semitones
        self.noise_files = (
            sorted(f for f in Path(noise_dir).rglob("*") if f.suffix in {".wav", ".flac"})
            if noise_dir else []
        )
        self.rng = random.Random(seed)

    def _noise(self, length):
        if not self.noise_files:
            return torch.randn(length)
        waveform, sr = audio_io.load(self.rng.choice(self.noise_files))
        noise = waveform.mean(dim=0)
        if sr != SAMPLE_RATE:
            noise = AF.resample(noise, sr, SAMPLE_RATE)
        if noise.numel() > length:
            start = self.rng.randrange(noise.numel() - length)
            noise = noise[start:start + length]
        return noise

    def __call__(self, x):
        if self.rng.random() < self.p_speed:
            x = speed_perturb(x, self.rng.choice(self.speeds))
        if self.rng.random() < self.p_pitch:
            x = pitch_shift(x, self.rng.choice(self.semitones))
        if self.rng.random() < self.p_noise:
            x = mix_at_snr(x, self._noise(x.numel()), self.rng.uniform(*self.snr_range))
        return x
