"""CPU benchmark of the final model: PyTorch fp32 vs ONNX fp32 vs ONNX int8.

Latency/RAM: each variant runs in a fresh subprocess (so peak RSS is its own),
batch size 1, real 3 s test clips, 10 warm-up runs, then N timed runs; with all
cores and with 1 thread. Real-time factor = latency / 3 s (< 1 is faster than real time).

Accuracy: both ONNX models over the whole test split, compared with the PyTorch
predictions of the same run (agreement) and with each other (paired bootstrap).

    python -m stutter.benchmark_onnx --run-dir outputs/final --onnx-dir models/onnx \
        --torch-preds outputs/final/predictions_test.csv --out results/phase2_onnx.json
"""

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

VARIANTS = ("torch_fp32", "onnx_fp32", "onnx_int8")


def peak_rss_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes vs KiB


def load_clips(n):
    from stutter.common import resolve_data_path
    from stutter.data import ClipDataset, read_manifest

    df = read_manifest(resolve_data_path("test_audio.csv")).head(n)
    ds = ClipDataset(df)
    return [ds.load_clip(i).numpy()[None, :].astype(np.float32) for i in range(len(ds))]


def worker(variant, threads, run_dir, onnx_dir, n):
    clips = load_clips(n)
    rss_before = peak_rss_mb()
    if variant == "torch_fp32":
        import torch

        from stutter.evaluate import find_run_dir, load_run

        if threads:
            torch.set_num_threads(threads)
        model, _, _ = load_run(find_run_dir(run_dir), torch.device("cpu"))

        def infer(x):
            with torch.inference_mode():
                return model(torch.from_numpy(x), None).numpy()
    else:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        path = Path(onnx_dir) / f"model_{variant.split('_')[1]}.onnx"
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

        def infer(x):
            return sess.run(None, {"audio": x})[0]

    for x in clips[:10]:
        infer(x)
    times = []
    for x in clips:
        t = time.perf_counter()
        infer(x)
        times.append(time.perf_counter() - t)
    ms = np.array(times) * 1000
    print(json.dumps({
        "variant": variant, "threads": threads or "all", "n": len(ms),
        "latency_ms_median": float(np.median(ms)), "latency_ms_p90": float(np.percentile(ms, 90)),
        "rtf": float(np.median(ms) / 3000),
        "peak_rss_mb": peak_rss_mb(), "rss_model_mb": peak_rss_mb() - rss_before,
    }))


def onnx_predictions(onnx_path, batch=16):
    import onnxruntime as ort

    from stutter.common import resolve_data_path
    from stutter.data import ClipDataset, read_manifest

    df = read_manifest(resolve_data_path("test_audio.csv"))
    ds = ClipDataset(df)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    logits = []
    for start in range(0, len(ds), batch):
        x = np.stack([ds.load_clip(i).numpy() for i in range(start, min(start + batch, len(ds)))])
        logits.append(sess.run(None, {"audio": x.astype(np.float32)})[0])
    logits = np.concatenate(logits)
    out = df[["Show", "EpId", "ClipId"]].copy()
    out["pred"] = logits.argmax(1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--onnx-dir", default="models/onnx")
    parser.add_argument("--torch-preds", required=True, help="predictions_test.csv of the run")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--out", default="results/phase2_onnx.json")
    parser.add_argument("--worker", choices=VARIANTS)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--skip-accuracy", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.threads, args.run_dir, args.onnx_dir, args.n)
        return

    from stutter.metrics import classification_metrics, macro_f1, paired_bootstrap

    result = {"machine": f"{platform.machine()} {platform.mac_ver()[0] or platform.release()}",
              "latency": []}
    for variant in VARIANTS:
        for threads in (0, 1):
            cmd = [sys.executable, "-m", "stutter.benchmark_onnx", "--worker", variant,
                   "--threads", str(threads), "--run-dir", args.run_dir,
                   "--onnx-dir", args.onnx_dir, "--torch-preds", args.torch_preds, "--n", str(args.n)]
            line = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
            row = json.loads(line.strip().splitlines()[-1])
            print(row, flush=True)
            result["latency"].append(row)

    sizes = {p.stem: round(p.stat().st_size / 2**20, 1) for p in Path(args.onnx_dir).glob("*.onnx")}
    result["size_mb"] = sizes
    if not args.skip_accuracy:
        ref = pd.read_csv(args.torch_preds)
        keys = ["Show", "EpId", "ClipId"]
        preds = {}
        for name in ("fp32", "int8"):
            p = ref[keys + ["label", "pred"]].merge(
                onnx_predictions(Path(args.onnx_dir) / f"model_{name}.onnx"), on=keys,
                suffixes=("_torch", ""))
            preds[name] = p
            m = classification_metrics(p["label"], p["pred"])
            result[f"onnx_{name}"] = {
                "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                "per_class_f1": {c: v["f1"] for c, v in m["per_class"].items()},
                "agreement_with_torch": float((p["pred"] == p["pred_torch"]).mean())}
            print(name, result[f"onnx_{name}"], flush=True)
        a, b = preds["int8"], preds["fp32"]
        groups = a["Show"].astype(str) + "/" + a["EpId"].astype(str)
        d, lo, hi, _ = paired_bootstrap(a["label"], a["pred"], b["pred"], macro_f1, groups=groups)
        result["int8_minus_fp32_macro_f1"] = {"delta": d, "ci95": [lo, hi]}
        result["torch_macro_f1"] = classification_metrics(ref["label"], ref["pred"])["macro_f1"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
