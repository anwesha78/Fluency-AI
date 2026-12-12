"""Locate disfluencies in time with the Phase 1 WavLM classifier.

The classifier was trained on 3 s SEP-28k clips, so it is run over sliding 3 s
windows (hop 0.5 s by default). Each 0.1 s frame gets the mean class probability
of every window covering it; frames whose disfluency probability
(1 - p(NoStutteredWords)) exceeds a threshold form events. Resolution is
therefore coarse (about a window), which is why the text correction uses the
detector only to gate ambiguous edits and never to delete words on its own.
"""

from pathlib import Path

import numpy as np

from fluency.audio import SR

LABELS = ["Block", "Interjection", "NoStutteredWords", "Prolongation", "SoundRep", "WordRep"]
FLUENT = LABELS.index("NoStutteredWords")
WIN = 3 * SR
FRAME = 0.1
DEFAULT_ONNX = Path(__import__("os").environ.get(
    "FLUENCY_ONNX", Path(__file__).resolve().parents[2] / "models" / "onnx" / "model_int8.onnx"))


def _softmax(x):
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


class Detector:
    """backend 'onnx' (int8 by default, CPU) or 'torch' (a training run dir)."""

    def __init__(self, onnx_path=None, run_dir=None, threads=0):
        if run_dir is None:
            import onnxruntime as ort

            path = Path(onnx_path or DEFAULT_ONNX)
            opts = ort.SessionOptions()
            if threads:
                opts.intra_op_num_threads = threads
            self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            self.backend = f"onnx:{path.name}"
        else:
            import torch

            from stutter.evaluate import find_run_dir, load_run

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model, _, _ = load_run(find_run_dir(run_dir), self.device)
            self.model.eval()
            self.backend = "torch"

    def logits(self, batch):
        if self.backend == "torch":
            import torch

            with torch.no_grad():
                return self.model(torch.from_numpy(batch).to(self.device), None).float().cpu().numpy()
        return self.sess.run(None, {"audio": batch})[0]

    def windows(self, wav, hop_s=0.5, batch_size=8):
        """-> starts (s), probs [n_windows, 6]. Audio shorter than 3 s is zero-padded."""
        hop = int(hop_s * SR)
        if len(wav) <= WIN:
            starts = [0]
        else:
            starts = list(range(0, len(wav) - WIN + 1, hop))
            if starts[-1] + WIN < len(wav):
                starts.append(len(wav) - WIN)  # cover the tail
        clips = np.zeros((len(starts), WIN), np.float32)
        for i, s in enumerate(starts):
            seg = wav[s:s + WIN]
            clips[i, :len(seg)] = seg
        probs = np.concatenate([_softmax(self.logits(clips[i:i + batch_size]))
                                for i in range(0, len(clips), batch_size)])
        return np.array(starts) / SR, probs


def frame_probs(starts, probs, duration, sigma_s=0.75):
    """Class probability per 0.1 s frame: a Gaussian-weighted mean (around each
    window's centre) over the windows covering the frame.

    A window labelled disfluent says "somewhere in these 3 s", and the classifier
    mostly fires when the event sits well inside the window, so each window
    speaks mainly for its middle. A plain mean let fluent neighbours wash out
    real events (seen on LibriStutter during the smoke test).
    """
    n = max(1, int(np.ceil(duration / FRAME)))
    t = (np.arange(n) + 0.5) * FRAME
    acc, wsum = np.zeros((n, probs.shape[1])), np.zeros(n)
    half = WIN / SR / 2
    for s, p in zip(starts, probs):
        c = s + half
        cover = (t >= s) & (t < s + 2 * half)
        w = np.exp(-0.5 * ((t - c) / sigma_s) ** 2) * cover
        acc += w[:, None] * p
        wsum += w
    out = acc / np.maximum(wsum, 1e-9)[:, None]
    out[wsum == 0] = np.eye(probs.shape[1])[FLUENT]  # uncovered tail: fluent
    return out


def events(fp, threshold=0.5, min_len_s=0.3):
    """Contiguous frames with p(disfluent) > threshold -> [{start, end, type, p}]."""
    dis = 1 - fp[:, FLUENT]
    out, i = [], 0
    while i < len(dis):
        if dis[i] <= threshold:
            i += 1
            continue
        j = i
        while j < len(dis) and dis[j] > threshold:
            j += 1
        if (j - i) * FRAME >= min_len_s:
            mean = fp[i:j].mean(0)
            mean[FLUENT] = -1
            out.append({"start": round(i * FRAME, 2), "end": round(j * FRAME, 2),
                        "type": LABELS[int(mean.argmax())], "p": round(float(dis[i:j].mean()), 3)})
        i = j
    return out


def annotate_words(words, fp):
    """Attach the mean frame probabilities over each word's span."""
    for w in words:
        a = int(w["start"] / FRAME)
        b = max(a + 1, int(np.ceil(w["end"] / FRAME)))
        p = fp[min(a, len(fp) - 1):min(b, len(fp))].mean(0)
        w["p_dis"] = round(float(1 - p[FLUENT]), 3)
        w["p"] = {lab: round(float(x), 3) for lab, x in zip(LABELS, p)}
    return words
