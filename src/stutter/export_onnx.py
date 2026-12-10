"""Export a trained run to ONNX (fp32) and an int8 dynamically quantised copy.

The graph takes raw 16 kHz audio [batch, 48000] (3 s) and returns logits [batch, 6];
input normalisation is inside the graph. Acoustic-only runs (no ASR features).

    python -m stutter.export_onnx --run-dir outputs/final --out-dir models/onnx
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from stutter.data import CLIP_SAMPLES
from stutter.evaluate import find_run_dir, load_run


class AudioToLogits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio):
        return self.model(audio, None)


def export(run_dir, out_dir, opset=17):
    model, cfg, ckpt = load_run(run_dir, torch.device("cpu"))
    if ckpt["extra_dim"]:
        raise SystemExit("ONNX export supports acoustic-only runs")
    wrapper = AudioToLogits(model).eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32 = out_dir / "model_fp32.onnx"
    dummy = torch.randn(1, CLIP_SAMPLES)
    torch.onnx.export(wrapper, (dummy,), fp32, input_names=["audio"], output_names=["logits"],
                      dynamic_axes={"audio": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=opset, dynamo=False)
    onnx.checker.check_model(str(fp32))

    int8 = out_dir / "model_int8.onnx"
    # Dynamic quantisation: weights stored as int8, activations quantised on the fly.
    # Only MatMul/Gemm (the transformer and head); the conv feature encoder stays fp32,
    # since ConvInteger is slow on CPU and the convs hold only ~4% of the weights.
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"])

    x = torch.randn(4, CLIP_SAMPLES) * 0.1
    with torch.no_grad():
        ref = wrapper(x).numpy()
    report = {"run": str(run_dir), "opset": opset}
    for path in (fp32, int8):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"audio": x.numpy()})[0]
        report[path.stem] = {
            "mb": round(path.stat().st_size / 2**20, 1),
            "max_abs_logit_diff_vs_torch": float(np.abs(out - ref).max()),
            "same_argmax_as_torch": bool((out.argmax(1) == ref.argmax(1)).all()),
        }
    (out_dir / "export.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out-dir", default="models/onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    export(find_run_dir(args.run_dir), Path(args.out_dir), args.opset)


if __name__ == "__main__":
    main()
