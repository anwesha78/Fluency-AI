"""Error analysis of a model's test predictions, per confusion pair.

Every misclassified clip gets clip-level factors from three sources:
  * SEP-28k annotations (3 annotators): votes for the predicted class, 2/3-only
    agreement, and the flags NaturalPause, PoorAudioQuality, DifficultToUnderstand,
    Music, NoSpeech, Unsure;
  * the audio: speech fraction and longest silence (energy VAD, 25 ms frames);
  * the model: top-class probability.

Factors are counted per pair (non-exclusive) and compared with the correctly
classified clips of the same true class: a factor explains a confusion only if it is
over-represented among the errors (the "enrichment" ratio). Each error is also given
one primary cause by a fixed priority order, so the counts add up.

    python -m stutter.error_analysis --preds outputs/final/predictions_test.csv \
        --asr asr_features_test.csv --out docs/error_analysis_tables.md
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import RAW_SEP28K_DIR
from stutter.data import LABELS, ClipDataset, read_manifest
from stutter.common import resolve_data_path

SHORT = {"Block": "Block", "Interjection": "Interj", "NoStutteredWords": "Fluent",
         "Prolongation": "Prolong", "SoundRep": "SoundRep", "WordRep": "WordRep"}
QUALITY = ["PoorAudioQuality", "DifficultToUnderstand", "Music", "NoSpeech"]
FACTORS = {
    "pred_class_has_vote": "an annotator voted for the predicted class",
    "agreement_2of3": "true label had only 2/3 agreement",
    "natural_pause": "NaturalPause flagged",
    "quality_flag": "poor audio / hard to understand / music / no speech flagged",
    "unsure": "an annotator marked Unsure",
    "low_speech": "speech in < 50% of the clip",
    "long_silence": "a silence of >= 0.5 s",
    "low_confidence": "model top probability < 0.5",
}
PRIMARY_ORDER = [  # first matching factor is the primary cause
    ("pred_class_has_vote", "label ambiguity (annotators split)"),
    ("quality_flag", "audio quality / not speech"),
    ("natural_pause", "natural pause vs. block"),
    ("long_silence", "silent block vs. pause (audio)"),
    ("low_confidence", "borderline (low confidence)"),
]


def speech_stats(clip, sr=16000, frame=400, rel_db=-35.0):
    x = clip.reshape(-1)[: len(clip) // frame * frame].reshape(-1, frame)
    energy = 10 * np.log10((x ** 2).mean(1) + 1e-10)
    speech = energy > energy.max() + rel_db
    longest, run = 0, 0
    for s in speech:
        run = 0 if s else run + 1
        longest = max(longest, run)
    return speech.mean(), longest * frame / sr


def clip_factors(preds, asr_csv=None):
    raw = pd.read_csv(RAW_SEP28K_DIR / "SEP-28k_labels.csv", skipinitialspace=True)
    raw["Show"] = raw["Show"].str.strip()
    df = preds.merge(raw.drop(columns=["Start", "Stop"]), on=["Show", "EpId", "ClipId"],
                     how="left", validate="one_to_one")
    assert df["NoStutteredWords"].notna().all(), "clips missing from SEP-28k_labels.csv"
    df["true"] = [LABELS[i] for i in df["label"]]
    df["predicted"] = [LABELS[i] for i in df["pred"]]
    df["true_votes"] = [row[row["true"]] for _, row in df.iterrows()]
    df["pred_votes"] = [row[row["predicted"]] for _, row in df.iterrows()]
    probs = df[[f"p_{c}" for c in LABELS]].to_numpy()

    manifest = read_manifest(resolve_data_path("test_audio.csv"))
    ds = ClipDataset(manifest.merge(df[["Show", "EpId", "ClipId"]], on=["Show", "EpId", "ClipId"]))
    stats = {tuple(ds.df.iloc[i][["Show", "EpId", "ClipId"]]): speech_stats(ds.load_clip(i).numpy())
             for i in range(len(ds))}
    key = list(zip(df["Show"], df["EpId"], df["ClipId"]))
    df["speech_fraction"] = [stats[k][0] for k in key]
    df["longest_silence_s"] = [stats[k][1] for k in key]

    df["pred_class_has_vote"] = (df["pred_votes"] >= 1) & (df["pred"] != df["label"])
    df["agreement_2of3"] = df["true_votes"] == 2
    df["natural_pause"] = df["NaturalPause"] >= 1
    df["quality_flag"] = (df[QUALITY] >= 1).any(axis=1)
    df["unsure"] = df["Unsure"] >= 1
    df["low_speech"] = df["speech_fraction"] < 0.5
    df["long_silence"] = df["longest_silence_s"] >= 0.5
    df["low_confidence"] = probs.max(1) < 0.5
    if asr_csv:
        asr = pd.read_csv(asr_csv)[["Show", "EpId", "ClipId", "transcript"]]
        asr["Show"] = asr["Show"].astype(str).str.strip()
        df = df.merge(asr, on=["Show", "EpId", "ClipId"], how="left")
    return df


def primary_cause(row):
    for factor, name in PRIMARY_ORDER:
        if row[factor]:
            return name
    return "unexplained (confident, clean labels)"


def pair_table(df, pairs):
    """Rows: pairs. Cells: '% of errors vs % of correct same-class clips (enrichment)'."""
    rows = []
    for true, pred in pairs:
        err = df[(df["true"] == true) & (df["predicted"] == pred)]
        ok = df[(df["true"] == true) & (df["predicted"] == true)]
        row = {"pair (true → predicted)": f"{SHORT[true]} → {SHORT[pred]}", "errors": len(err)}
        for factor in FACTORS:
            # for "voted for predicted class", compare with votes for that class among correct
            base = (ok[pred] >= 1).mean() if factor == "pred_class_has_vote" else ok[factor].mean()
            rate = err[factor].mean()
            ratio = f"{rate / base:.1f}×" if base > 0 else "–"
            row[factor] = f"{100 * rate:.0f}% vs {100 * base:.0f}% ({ratio})"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", required=True)
    parser.add_argument("--asr", help="asr_features_test.csv with transcripts")
    parser.add_argument("--out", default="docs/error_analysis_tables.md")
    parser.add_argument("--csv", help="also write the per-clip factor table here")
    args = parser.parse_args()

    df = clip_factors(pd.read_csv(args.preds), args.asr)
    errors = df[df["label"] != df["pred"]].copy()
    errors["primary cause"] = errors.apply(primary_cause, axis=1)
    pair_counts = (errors.groupby(["true", "predicted"]).size().sort_values(ascending=False)
                   .rename("errors").reset_index())
    pair_counts["pair"] = pair_counts["true"].map(SHORT) + " → " + pair_counts["predicted"].map(SHORT)
    pair_counts["% of all errors"] = 100 * pair_counts["errors"] / len(errors)

    focus = [("Block", "NoStutteredWords"), ("NoStutteredWords", "Block"),
             ("SoundRep", "Block"), ("Block", "SoundRep")]
    top = [tuple(r) for r in pair_counts[["true", "predicted"]].head(8).to_numpy()]
    pairs = focus + [p for p in top if p not in focus]
    causes = (errors.assign(pair=errors["true"].map(SHORT) + " → " + errors["predicted"].map(SHORT))
              .groupby(["pair", "primary cause"]).size().unstack(fill_value=0))
    causes = causes.loc[[f"{SHORT[t]} → {SHORT[p]}" for t, p in pairs if
                         f"{SHORT[t]} → {SHORT[p]}" in causes.index]]
    causes["total"] = causes.sum(axis=1)
    overall = errors["primary cause"].value_counts().rename_axis("primary cause").reset_index(name="errors")
    overall["%"] = 100 * overall["errors"] / len(errors)

    examples = []
    for t, p in focus:
        sub = errors[(errors["true"] == t) & (errors["predicted"] == p)]
        sub = sub.sort_values(f"p_{p}", ascending=False).head(5)
        for _, r in sub.iterrows():
            examples.append({"pair": f"{SHORT[t]} → {SHORT[p]}", "clip": f"{r.Show}/{r.EpId}/{r.ClipId}",
                             f"votes (B/SR/F/NP)": f"{r.Block}/{r.SoundRep}/{r.NoStutteredWords}/{r.NaturalPause}",
                             "p(pred)": r[f"p_{p}"], "speech %": 100 * r.speech_fraction,
                             "longest silence s": r.longest_silence_s,
                             "Whisper": str(r.get("transcript", ""))[:60]})

    md = lambda d: d.to_markdown(index=False, floatfmt=".2f")
    parts = [f"Errors: {len(errors)} of {len(df)} test clips.",
             "### Confusion pairs by size", md(pair_counts[["pair", "errors", "% of all errors"]]),
             "### Primary cause per error (exclusive, priority order)",
             "Priority: " + " > ".join(n for _, n in PRIMARY_ORDER) + " > unexplained.",
             md(overall), causes.to_markdown(),
             "### Factor rates per pair vs. correctly classified clips of the same true class",
             "Cell: % of the pair's errors with the factor vs % of correctly classified clips of the "
             "same true class (enrichment ratio). Factors: "
             + "; ".join(f"**{k}** = {v}" for k, v in FACTORS.items()) + ".",
             md(pair_table(df, pairs)),
             "### Most confident errors in the focus pairs (for listening)", md(pd.DataFrame(examples))]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n\n".join(parts) + "\n")
    if args.csv:
        errors.to_csv(args.csv, index=False)
    print("\n\n".join(parts))


if __name__ == "__main__":
    main()
