"""Stage 1 scoring (local): text correction, detector localisation, real-speech ASR verbatimness.

    python -m fluency.eval_text --data outputs/kaggle/fluency-p3-stage1 [--llm] --out results/phase3_stage1.json

Selection is done on the dev speakers only (detector gating threshold, which
corrector to keep); the test speakers are scored once with the chosen settings.

WER here is ratio-of-sums (total edits / total reference words), with 95% CIs
from a cluster bootstrap over speakers (utterances of one speaker are not
independent). Differences between systems use a paired bootstrap on the same
resampled speakers.
"""

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import jiwer
import numpy as np

from fluency.correct import correct
from fluency.detect import LABELS, annotate_words, events, frame_probs

N_BOOT = 1000
MAIN = __import__("os").environ.get("FLUENCY_EVAL_ASR", "whisper-small")  # the model the CPU pipeline uses


@lru_cache(maxsize=1)
def normaliser():
    from transformers import WhisperTokenizer
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    tok = WhisperTokenizer.from_pretrained("openai/whisper-small")
    n = EnglishTextNormalizer(tok.english_spelling_normalizer)
    # Whisper's normaliser deletes um/uh/hmm before scoring. We keep them: a
    # filler left in the corrected text is exactly the error we want to count.
    n.ignore_patterns = r"(?!x)x"
    return n


def norm(text):
    return re.sub(r"\s+", " ", normaliser()(text)).strip()


def read_jsonl(path):
    return [json.loads(line) for line in open(path)]


def find(data, name):
    hits = sorted(Path(data).rglob(name))
    if not hits:
        raise SystemExit(f"{name} not found under {data}")
    return hits[0]


# ---------------------------------------------------------------- bootstrap
def cluster_boot(groups, stats_fn, n_boot=N_BOOT, seed=0):
    """stats_fn(index array) -> float; resample whole groups (speakers/episodes)."""
    groups = np.asarray(groups)
    if len(groups) == 0:
        return float("nan"), float("nan"), float("nan")
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    point = stats_fn(np.arange(len(groups)))
    reps = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        reps.append(stats_fn(np.concatenate([idx_by[g] for g in pick])))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def wer_parts(ref, hyp):
    o = jiwer.process_words(ref, hyp)
    return np.array([o.substitutions, o.deletions, o.insertions, sum(len(r) for r in o.references)])


def wer_from(parts, idx):
    p = parts[idx].sum(0)
    return (p[0] + p[1] + p[2]) / max(p[3], 1)


# ---------------------------------------------------------------- text correction
def guarded_words(rec, model):
    """Exact offline replay of Transcriber's fallback: per VAD chunk, use the plain
    decode wherever the verbatim decode fails decode_failed() (both decodes were
    run on the same chunks on Kaggle)."""
    from fluency.asr import decode_failed

    v = rec["asr"][f"{model}|verbatim"]["words"]
    p = rec["asr"][f"{model}|plain"]["words"]
    out, n_fail = [], 0
    for s, e in rec["segments"]:
        vw = [w for w in v if s - 1e-6 <= w["start"] < e]
        if decode_failed(vw, s, e):
            n_fail += 1
            vw = [w for w in p if s - 1e-6 <= w["start"] < e]
        out += vw
    return [dict(w) for w in out], n_fail


LLM_BASES = ("verbatim+guard", "plain")


def systems_for(rec, det, threshold, llm, llm_bases=LLM_BASES):
    """All candidate outputs for one utterance -> {name: text}."""
    out = {}
    fp = frame_probs(np.array(det["starts"]), np.array(det["probs"]), rec["duration_s"])
    variants = {}
    for key, asr in rec["asr"].items():
        model, mode = key.split("|")
        variants[f"{model} {mode}"] = [dict(w) for w in asr["words"]]
        if mode == "verbatim" and f"{model}|plain" in rec["asr"]:
            variants[f"{model} verbatim+guard"], out.setdefault("_fallbacks", {})[model] = \
                guarded_words(rec, model)
    for name, words in variants.items():
        annotate_words(words, fp)
        out[f"{name}: no correction"] = " ".join(w["text"] for w in words)
        out[f"{name}: rules"] = correct(words, use_detector=False)["text"]
        if "verbatim" in name:
            out[f"{name}: rules + detector"] = correct(words, threshold=threshold)["text"]
        if llm and name in [f"{MAIN} {b}" for b in llm_bases]:
            from fluency.llm_correct import QuotaExhausted, llm_correct

            for hints in ((False, True) if "verbatim" in name else (False,)):
                try:
                    r = llm_correct(words, hints=hints, threshold=threshold)
                except QuotaExhausted:
                    out.setdefault("_pending", 0)
                    out["_pending"] += 1
                    continue
                tag = "LLM + detector hints" if hints else "LLM"
                out[f"{name}: {tag}"] = r["corrected"]
                out[f"{name}: {tag} (deletion-only)"] = r["text_projected"]
                out.setdefault("_inserted", {})[f"{name}: {tag}"] = r["inserted_words"]
                out.setdefault("_failed", {})[f"{name}: {tag}"] = int(bool(r.get("failed")))
    return out


def score_text(subset, asr, det, split, threshold, llm, embed=True, llm_bases=LLM_BASES):
    rows = [r for r in subset if r["split"] == split]
    a, d = {r["uid"]: r for r in asr}, {r["uid"]: r for r in det}
    outs = {r["uid"]: systems_for(a[r["uid"]], d[r["uid"]], threshold, llm, llm_bases) for r in rows}
    pending = sum(o.get("_pending", 0) for o in outs.values())
    # A system is scored only if every utterance has an output (LLM rows wait for quota).
    names = [k for k in outs[rows[0]["uid"]] if not k.startswith("_")
             and all(k in o for o in outs.values())]
    refs = [norm(r["reference"]) for r in rows]
    spk = [r["speaker"] for r in rows]
    parts = {n: np.stack([wer_parts(ref, norm(outs[r["uid"]][n]) or "<empty>") for ref, r in zip(refs, rows)])
             for n in names}
    res = {}
    for n in names:
        tot = parts[n].sum(0)
        res[n] = {"wer": cluster_boot(spk, lambda i, p=parts[n]: wer_from(p, i)),
                  "sub_per100": round(100 * tot[0] / tot[3], 2), "del_per100": round(100 * tot[1] / tot[3], 2),
                  "ins_per100": round(100 * tot[2] / tot[3], 2)}
    if embed:
        from sentence_transformers import SentenceTransformer

        st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        e_ref = st.encode([r["reference"] for r in rows], normalize_embeddings=True)
        for n in names:
            e = st.encode([outs[r["uid"]][n] for r in rows], normalize_embeddings=True)
            cos = (e * e_ref).sum(1)
            res[n]["embed_cos"] = cluster_boot(spk, lambda i, c=cos: c[i].mean())
    res["_llm_pending_calls"] = pending
    res["_fallback_chunks"] = int(sum(outs[r["uid"]].get("_fallbacks", {}).get(MAIN, 0) for r in rows))
    res["_chunks"] = int(sum(len(a[r["uid"]]["segments"]) for r in rows))
    if llm:
        ins = [outs[r["uid"]].get("_inserted", {}) for r in rows]
        keys = sorted({k for x in ins for k in x})
        res["_llm_inserted_words"] = {k: int(sum(x.get(k, 0) for x in ins)) for k in keys}
        fails = [outs[r["uid"]].get("_failed", {}) for r in rows]
        res["_llm_failed_requests"] = {k: int(sum(x.get(k, 0) for x in fails)) for k in keys}
    return res, parts, spk, outs, rows


def paired_delta(parts_a, parts_b, groups, seed=0):
    return cluster_boot(groups, lambda i: wer_from(parts_b, i) - wer_from(parts_a, i), seed=seed)


# ---------------------------------------------------------------- localisation
TYPE_MAP = {"sound_rep": "SoundRep", "word_rep": "WordRep", "phrase_rep": "WordRep",
            "prolongation": "Prolongation", "interjection": "Interjection"}


def localisation(subset, det, split, threshold, tol=0.5):
    """Event-level recall per type and precision, plus frame-level ROC AUC."""
    from sklearn.metrics import roc_auc_score

    d = {r["uid"]: r for r in det}
    hit_by_type, tot_by_type, tp_pred, n_pred = {}, {}, 0, 0
    y, s = [], []
    for r in (r for r in subset if r["split"] == split):
        x = d[r["uid"]]
        dur = x["starts"][-1] + 3.0
        fp = frame_probs(np.array(x["starts"]), np.array(x["probs"]), dur)
        evs = events(fp, threshold)
        st = r["stutters"]
        for a in st:
            ok = any(e["start"] - tol < a["end"] and e["end"] + tol > a["start"] for e in evs)
            hit_by_type[a["type"]] = hit_by_type.get(a["type"], 0) + ok
            tot_by_type[a["type"]] = tot_by_type.get(a["type"], 0) + 1
        for e in evs:
            n_pred += 1
            tp_pred += any(e["start"] - tol < a["end"] and e["end"] + tol > a["start"] for a in st)
        t = (np.arange(len(fp)) + 0.5) * 0.1
        lab = np.zeros(len(fp), bool)
        for a in st:
            lab |= (t >= a["start"]) & (t < a["end"])
        y += lab.tolist()
        s += (1 - fp[:, LABELS.index("NoStutteredWords")]).tolist()
    recall = sum(hit_by_type.values()) / max(sum(tot_by_type.values()), 1)
    precision = tp_pred / max(n_pred, 1)
    return {"threshold": threshold, "event_recall": round(recall, 3), "event_precision": round(precision, 3),
            "event_f1": round(2 * recall * precision / max(recall + precision, 1e-9), 3),
            "recall_by_type": {k: f"{hit_by_type[k]}/{tot_by_type[k]} = {hit_by_type[k] / tot_by_type[k]:.2f}"
                               for k in sorted(tot_by_type)},
            "frame_auc": round(float(roc_auc_score(y, s)), 3), "n_events_pred": n_pred}


# ---------------------------------------------------------------- real speech
def visible_disfluency(text):
    """Does the transcript show a disfluency the corrector would act on?"""
    words = [{"text": t, "start": 0, "end": 0} for t in text.split()]
    return bool(correct(words, use_detector=False)["edits"]) if words else False


def sep_verbatim(sep):
    lab = np.array([r["label"] for r in sep])
    ep = np.array([f'{r["Show"]}/{r["EpId"]}' for r in sep])
    out = {}
    for mode in ("plain", "verbatim"):
        vis = np.array([visible_disfluency(r[mode]) for r in sep])
        out[mode] = {LABELS[k]: cluster_boot(ep[lab == k], lambda i, v=vis[lab == k]: v[i].mean())
                     for k in range(len(LABELS))}
        out[mode]["n"] = {LABELS[k]: int((lab == k).sum()) for k in range(len(LABELS))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="outputs/kaggle/fluency-p3-stage1")
    ap.add_argument("--gold", default="outputs/kaggle/fluency-p3-gold/outputs/libristutter_gold.csv")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--llm-splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--llm-test-bases", nargs="+", default=list(LLM_BASES),
                    help="LLM inputs to score on test (each costs one Groq call per utterance)")
    ap.add_argument("--out", default="results/phase3_stage1.json")
    a = ap.parse_args()
    subset = read_jsonl(find(a.data, "ls_subset.jsonl"))
    # Reference = original LibriSpeech corpus text (see libristutter.gold); the
    # transcript CSV used on Kaggle turned out to be ASR output.
    gold_csv = Path(a.gold)
    if not gold_csv.exists():
        raise SystemExit(f"{gold_csv} missing: run kaggle/jobs/p3_gold.json first")
    import pandas as pd

    gold = dict(pd.read_csv(gold_csv)[["uid", "gold"]].values)
    missing = [r["uid"] for r in subset if r["uid"] not in gold]
    if missing:
        raise SystemExit(f"no gold transcript for {missing[:5]}")
    for r in subset:
        r["reference_csv"], r["reference"] = r["reference"], gold[r["uid"]]
    asr = read_jsonl(find(a.data, "ls_asr.jsonl"))
    det = read_jsonl(find(a.data, "ls_det.jsonl"))
    report = {"n_utts": {s: sum(r["split"] == s for r in subset) for s in ("dev", "test")},
              "n_speakers": {s: len({r["speaker"] for r in subset if r["split"] == s}) for s in ("dev", "test")}}

    # 1. dev: choose the detector threshold (localisation F1) and the gating threshold (WER).
    grid = [0.3, 0.4, 0.5, 0.6, 0.7]
    loc_dev = {t: localisation(subset, det, "dev", t) for t in grid}
    t_loc = max(grid, key=lambda t: loc_dev[t]["event_f1"])
    gate_dev = {}
    for t in grid:
        res, *_ = score_text(subset, asr, det, "dev", t, llm=False, embed=False)
        gate_dev[t] = res[f"{MAIN} verbatim+guard: rules + detector"]["wer"][0]
    t_gate = min(grid, key=lambda t: (gate_dev[t], -t))
    report["dev"] = {"localisation_f1_by_threshold": {t: loc_dev[t]["event_f1"] for t in grid},
                     "chosen_event_threshold": t_loc, "gating_wer_by_threshold": gate_dev,
                     "chosen_gating_threshold": t_gate}
    dev_res, *_ = score_text(subset, asr, det, "dev", t_gate, llm=a.llm and "dev" in a.llm_splits, embed=False)
    report["dev"]["text"] = dev_res
    # The shipped corrector must output corrected text for any input, so the choice
    # is among systems that apply a correction step to the main (CPU) ASR model.
    cands = [n for n in dev_res if not n.startswith("_") and n.startswith(MAIN) and "no correction" not in n]
    # Ties (to 0.1 WER point) go to the deletion-only variant: it cannot invent words.
    report["dev"]["chosen_text_system"] = min(
        cands, key=lambda n: (round(dev_res[n]["wer"][0], 3), "deletion-only" not in n))

    # 2. test, once, with the dev choices.
    res, parts, spk, outs, rows = score_text(subset, asr, det, "test", t_gate, llm=a.llm and "test" in a.llm_splits,
                                             llm_bases=tuple(a.llm_test_bases))
    report["test"] = {"text": res, "localisation": localisation(subset, det, "test", t_loc)}
    base = f"{MAIN} verbatim: no correction"
    report["test"]["delta_wer_vs_verbatim"] = {n: paired_delta(parts[base], parts[n], spk)
                                               for n in parts if n != base}
    # "Does correction beat letting Whisper clean up on its own?"
    plain = f"{MAIN} plain: no correction"
    report["test"]["delta_wer_vs_plain_whisper"] = {n: paired_delta(parts[plain], parts[n], spk)
                                                    for n in parts if n != plain}
    report["test"]["examples"] = [{"uid": r["uid"], "reference": r["reference"],
                                   **{n: outs[r["uid"]][n] for n in parts}}
                                  for r in rows if outs[r["uid"]][base] != outs[r["uid"]].get(
                                      f"{MAIN} verbatim+guard: rules + detector")][:15]
    sep_path = sorted(Path(a.data).rglob("sep_test_asr.jsonl"))
    if sep_path:
        report["sep_visible_disfluency"] = sep_verbatim(read_jsonl(sep_path[0]))
    report["timing_kaggle"] = {
        k: float(np.median([r["asr"][k]["seconds"] / r["duration_s"] for r in asr])) for k in asr[0]["asr"]}
    report["timing_kaggle"]["detector_int8_cpu"] = float(np.median(
        [x["seconds"] / (x["starts"][-1] + 3) for x in det]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({k: v for k, v in report.items() if k != "test"}, indent=1, default=float)[:3000])
    print(json.dumps({k: v for k, v in report["test"].items() if k != "examples"}, indent=1, default=float))


if __name__ == "__main__":
    main()
