"""Results tables from run folders.

    python -m stutter.report --runs outputs/kaggle --test-runs ft_wavlm,... \
        --baseline outputs/baseline_repro --out results/phase1.md

Validation table: every run (selection happens here).
Test table: only the runs named in --test-runs (chosen on validation), each
with an episode-bootstrap 95% CI and a paired bootstrap against the
baseline on identical test clips.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stutter.data import LABELS
from stutter.metrics import macro_f1, paired_bootstrap

SHORT = {"Block": "Block", "Interjection": "Interj", "NoStutteredWords": "Fluent",
         "Prolongation": "Prolong", "SoundRep": "SoundRep", "WordRep": "WordRep"}


def find_runs(roots):
    runs = {}
    for root in roots:
        for summary in Path(root).rglob("summary.json"):
            runs[summary.parent.name] = summary.parent
    return runs


def val_table(runs):
    rows = []
    for name, d in sorted(runs.items()):
        s = json.loads((d / "summary.json").read_text())
        h = pd.read_csv(d / "history.csv")
        best = h.loc[h["epoch"] == s["best"]["epoch"]].iloc[0]
        row = {"run": name, "best epoch": int(best["epoch"]),
               "val acc": best["val_accuracy"], "val macro F1": best["val_macro_f1"]}
        row.update({f"F1 {SHORT[c]}": best.get(f"val_f1_{c}", np.nan) for c in LABELS})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("val macro F1", ascending=False)


def test_rows(runs, names, split, baseline_preds=None):
    rows = []
    for name in names:
        d = runs[name]
        m = json.loads((d / f"metrics_{split}.json").read_text())
        lo, hi = m["macro_f1_ci95"]
        row = {"model": name, "n": m["n"], "acc": m["accuracy"], "macro F1": m["macro_f1"],
               "95% CI": f"[{lo:.3f}, {hi:.3f}]", "weighted F1": m["weighted_f1"]}
        row.update({f"F1 {SHORT[c]}": m["per_class"][c]["f1"] for c in LABELS})
        if baseline_preds is not None and name != "baseline":
            p = pd.read_csv(d / f"predictions_{split}.csv")
            merged = baseline_preds.merge(p, on=["Show", "EpId", "ClipId"], suffixes=("_b", ""))
            groups = merged["Show"] + "/" + merged["EpId"].astype(str)
            delta, dlo, dhi, p_not = paired_bootstrap(merged["label"], merged["pred"],
                                                      merged["pred_b"], macro_f1, groups=groups)
            row["Δ macro F1 vs baseline [95% CI]"] = f"{delta:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(df):
    return df.to_markdown(index=False, floatfmt=".3f")


def confusion_md(cm):
    header = "| true \\ pred | " + " | ".join(SHORT[c] for c in LABELS) + " |"
    sep = "|---" * (len(LABELS) + 1) + "|"
    body = ["| " + SHORT[c] + " | " + " | ".join(str(v) for v in row) + " |"
            for c, row in zip(LABELS, cm)]
    return "\n".join([header, sep, *body])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["outputs"])
    parser.add_argument("--test-runs", default="")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out")
    args = parser.parse_args()

    runs = find_runs(args.runs)
    parts = ["## Validation (model selection)", fmt(val_table(runs))]
    names = [n for n in args.test_runs.split(",") if n]
    if names:
        base = runs.get("baseline")
        bp = pd.read_csv(base / f"predictions_{args.split}.csv") if base else None
        parts += [f"## Test ({args.split}, reported once)", fmt(test_rows(runs, names, args.split, bp))]
        for name in names:
            m = json.loads((runs[name] / f"metrics_{args.split}.json").read_text())
            parts += [f"### Confusion matrix: {name}", confusion_md(m["confusion_matrix"])]
    text = "\n\n".join(parts) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
