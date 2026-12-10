"""Probability-averaging ensemble over saved prediction files.

Each input is a CSV written by stutter.train (val_predictions.csv) or
stutter.evaluate (predictions_<split>.csv): key columns, label, pred, p_<class>.
Clips are aligned on (Show, EpId, ClipId); labels must agree.

    python -m stutter.ensemble --split val --out-dir outputs/ens_wavlm \
        outputs/r3_wavlm_s42/val_predictions.csv outputs/r3_wavlm_s43/val_predictions.csv ...
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stutter.data import LABELS
from stutter.metrics import bootstrap_ci, classification_metrics, macro_f1

KEYS = ["Show", "EpId", "ClipId"]
PROB_COLUMNS = [f"p_{label}" for label in LABELS]


def average_predictions(frames):
    """Mean class probabilities of several prediction frames over the same clips."""
    base = frames[0][KEYS + ["label"]].reset_index(drop=True)
    probs = np.zeros((len(base), len(LABELS)))
    for frame in frames:
        aligned = base[KEYS].merge(frame, on=KEYS, how="left", validate="one_to_one")
        if len(frame) != len(base) or aligned["label"].isna().any():
            raise ValueError("prediction files cover different clips")
        if not (aligned["label"].to_numpy() == base["label"].to_numpy()).all():
            raise ValueError("prediction files disagree on labels")
        probs += aligned[PROB_COLUMNS].to_numpy()
    probs /= len(frames)
    out = base.copy()
    out["pred"] = probs.argmax(1)
    out[PROB_COLUMNS] = probs
    return out


def score(pred_frame):
    y, pred = pred_frame["label"].to_numpy(), pred_frame["pred"].to_numpy()
    groups = (pred_frame["Show"].astype(str) + "/" + pred_frame["EpId"].astype(str)).to_numpy()
    metrics = classification_metrics(y, pred)
    metrics["macro_f1_ci95"] = bootstrap_ci(y, pred, macro_f1, groups=groups)
    metrics["accuracy_ci95"] = bootstrap_ci(y, pred, lambda a, b: float((a == b).mean()),
                                            groups=groups)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", nargs="+")
    parser.add_argument("--split", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    ens = average_predictions([pd.read_csv(p) for p in args.predictions])
    metrics = score(ens)
    metrics["members"] = args.predictions
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ens.to_csv(out / f"predictions_{args.split}.csv", index=False)
    (out / f"metrics_{args.split}.json").write_text(json.dumps(metrics, indent=2))
    lo, hi = metrics["macro_f1_ci95"]
    print(f"{len(args.predictions)} members, n={metrics['n']}: macro F1 {metrics['macro_f1']:.4f} "
          f"[{lo:.4f}, {hi:.4f}], accuracy {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
