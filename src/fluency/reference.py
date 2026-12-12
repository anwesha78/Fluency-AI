"""Pick the voice-cloning reference: the longest fluent, low-noise stretch.

Fluent means three things at once:
  * the detector's frame P(disfluent) stays below p_thr over every word,
  * the verbatim decode shows no filler/repetition within 0.3 s (the rules would act there),
  * consecutive words are no more than max_gap_s apart (a long pause may be a block).
Low-noise: a stretch's median speech level vs the noise floor *inside that stretch*
(5th percentile of its 30 ms frame energies, i.e. the gaps between words; never
below the recording's global 3rd percentile), in dB. A global floor alone is wrong:
added noise raises a stretch's median level and would make it look cleaner. A stretch is acceptable
if its SNR is >= snr_ok or within snr_margin of the cleanest stretch (absolute SNR
varies a lot between recordings; LibriVox files range ~12-35 dB), and the longest
acceptable stretch wins (capped at max_s, cut at a word boundary).
max_s = 10 s for every system (same reference for all): F5-TTS silently clips a
reference over ~12 s but keeps the full transcript, then speaks the unmatched tail
("...o'clock the bake" leaked into every output from a 12.0 s reference).
"""

import numpy as np

from fluency.correct import correct, detokenize
from fluency.detect import FLUENT, frame_probs


def frame_energy_db(wav, sr, frame_s=0.03):
    n = int(frame_s * sr)
    usable = len(wav) // n * n
    e = (wav[:usable].reshape(-1, n) ** 2).mean(1) + 1e-10
    return 10 * np.log10(e), frame_s


def pick_reference(wav, sr, res, min_s=3.0, max_s=10.0, p_thr=0.3, max_gap_s=0.8, snr_ok=20.0, snr_margin=6.0):
    """res: Pipeline.analyse() output (16 kHz analysis); wav/sr: the audio to cut from."""
    words = res["text_words"]
    if not words:
        return None
    fp = frame_probs(np.array(res["window_starts"]), np.array(res["window_probs"]), res["duration_s"])
    dis = 1 - fp[:, FLUENT]
    c = correct(res["words"], use_detector=False)
    bad_t = [(c["words"][e["idx"]]["start"] - 0.3, c["words"][e["idx"]]["end"] + 0.3) for e in c["edits"]]

    def fluent(w):
        a, b = int(w["start"] / 0.1), max(int(w["start"] / 0.1) + 1, int(np.ceil(w["end"] / 0.1)))
        if dis[a:b].size and dis[a:b].max() >= p_thr:
            return False
        return not any(s < w["end"] and e > w["start"] for s, e in bad_t)

    runs, cur = [], []
    for w in words:
        if fluent(w) and (not cur or w["start"] - cur[-1]["end"] <= max_gap_s):
            cur.append(w)
        else:
            if cur:
                runs.append(cur)
            cur = [w] if fluent(w) else []
    if cur:
        runs.append(cur)

    edb, fs = frame_energy_db(wav, sr)
    floor = np.percentile(edb, 3)
    cands = []
    for run in runs:
        while len(run) > 1 and run[-1]["end"] - run[0]["start"] > max_s:  # cut at a word boundary
            run = run[:-1]
        s, e = max(0.0, run[0]["start"] - 0.1), min(len(wav) / sr, run[-1]["end"] + 0.15)
        if e - s < min_s:
            continue
        seg = edb[int(s / fs):int(e / fs)]
        snr = float(np.median(seg) - max(floor, np.percentile(seg, 5))) if seg.size else 0.0
        cands.append({"start": round(s, 2), "end": round(e, 2), "dur": round(e - s, 2), "snr_db": round(snr, 1),
                      "text": detokenize([w["text"] for w in run]), "n_words": len(run)})
    if not cands:
        return None
    top = max(c["snr_db"] for c in cands)
    ok = [c for c in cands if c["snr_db"] >= min(snr_ok, top - snr_margin)]
    best = max(ok, key=lambda c: (c["dur"], c["snr_db"]))
    best["n_candidates"], best["n_acceptable"] = len(cands), len(ok)
    return best


def median_f0(wav, sr):
    import librosa

    f0, voiced, _ = librosa.pyin(wav, fmin=60, fmax=400, sr=sr, frame_length=1024)
    f0 = f0[voiced & ~np.isnan(f0)]
    return float(np.median(f0)) if f0.size else float("nan")


def kokoro_voice(f0_hz):
    """Gender-matched generic voice so Seed-VC need not cross a large pitch gap."""
    return "af_heart" if (np.isnan(f0_hz) or f0_hz >= 165) else "am_michael"
