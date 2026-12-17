"""Assemble the Space upload folder: app + the five pipeline modules + the int8 detector.

    python space/prepare.py outputs/space_build     # then: hf upload <user>/fluency-ai-demo outputs/space_build . --repo-type space

Only public code and the public detector weights go in. No .env, no data, no recordings.
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["__init__.py", "audio.py", "asr.py", "detect.py", "correct.py", "pipeline.py"]


def main(out):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; give a new folder")
    (out / "fluency").mkdir(parents=True)
    for f in ("app.py", "requirements.txt", "README.md"):
        shutil.copy(ROOT / "space" / f, out / f)
    for m in MODULES:
        src = ROOT / "src" / "fluency" / m
        if src.exists():
            shutil.copy(src, out / "fluency" / m)
        else:
            (out / "fluency" / m).write_text("")
    (out / "models" / "onnx").mkdir(parents=True)
    shutil.copy(ROOT / "models" / "onnx" / "model_int8.onnx", out / "models" / "onnx" / "model_int8.onnx")
    print("\n".join(sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())))


if __name__ == "__main__":
    main(sys.argv[1])
