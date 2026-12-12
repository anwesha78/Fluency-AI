"""Push training jobs to a Kaggle GPU kernel and pull the results back.

    python kaggle/launch.py push   --kernel fluency-p1-encoders --jobs kaggle/jobs/encoders.json
    python kaggle/launch.py status --kernel fluency-p1-encoders
    python kaggle/launch.py pull   --kernel fluency-p1-encoders

push   embeds the committed src/ + configs/ (refuses a dirty tree, so every
       Kaggle run maps to a git commit) and the job list into one script,
       then runs it on 2x T4 (or CPU with --cpu) with the data kernel's
       output attached (--no-data for the data-build kernel itself).
build  writes the kernel script locally (dry run with KAGGLE_ROOT=...)
pull   downloads outputs into outputs/kaggle/<kernel>/ and replays the runs
       into the local MLflow store.

Job file: [{"name": "...", "cmd": ["-m", "stutter.train", "--config", ...]}, ...]
"""

import argparse
import base64
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER = "anwesha90"
# Training data is built on Kaggle from public sources by a CPU kernel
# (kaggle/jobs/build_data.json); its output is attached to training kernels.
DATA_KERNEL = "fluency-data"


def sh(*cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw).stdout


AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".webm"}


def assert_no_private_audio(jobs, files):
    """The user's own voice must never leave the Mac (Phase 3 rule)."""
    if "my_voice" in json.dumps(jobs).lower():
        raise SystemExit("refusing: a job refers to my_voice; the user's recordings run locally only")
    bad = [f for f in files if Path(f).suffix.lower() in AUDIO_EXT or f.startswith("data/")]
    if bad:
        raise SystemExit(f"refusing: code tarball would include audio/private files: {bad[:5]}")


def code_tarball(commit):
    buf = io.BytesIO()
    files = sh("git", "ls-files", "src", "configs", cwd=ROOT).split()
    assert_no_private_audio([], files)
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in files:
            tar.add(ROOT / rel, arcname=rel)
    return base64.b64encode(buf.getvalue()).decode()


def build_script(jobs_file, commit, pip=()):
    jobs = json.loads(Path(jobs_file).read_text())
    assert_no_private_audio(jobs, [])
    header = (f"CODE_TARBALL = {code_tarball(commit)!r}\n"
              f"GIT_COMMIT = {commit!r}\n"
              f"JOBS = {json.dumps(jobs)}\n"
              f"PIP = {json.dumps(list(pip))}\n\n")
    return header + (ROOT / "kaggle/kernel_runner.py").read_text(), jobs


def push(kernel, jobs_file, allow_dirty=False, cpu=False, data_kernel=DATA_KERNEL, extra_sources=(),
         datasets=(), pip=()):
    if sh("git", "status", "--porcelain", "src", "configs", cwd=ROOT).strip() and not allow_dirty:
        raise SystemExit("src/ or configs/ has uncommitted changes; commit first")
    commit = sh("git", "rev-parse", "HEAD", cwd=ROOT).strip()
    script, jobs = build_script(jobs_file, commit, pip)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "run.py").write_text(script)
        (tmp / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{USER}/{kernel}",
            "title": kernel,
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": not cpu,
            "enable_internet": True,  # Hugging Face / dataset downloads
            "dataset_sources": list(datasets),  # public Kaggle datasets, e.g. LibriStutter
            "competition_sources": [],
            "kernel_sources": ([f"{USER}/{data_kernel}"] if data_kernel else [])
                              + [f"{USER}/{k}" for k in extra_sources],
        }, indent=2))
        cmd = ["kaggle", "kernels", "push", "-p", str(tmp)]
        if not cpu:
            cmd += ["--accelerator", "NvidiaTeslaT4"]
        print(sh(*cmd))
    print(f"pushed {kernel} at commit {commit[:8]} with {len(jobs)} jobs")


def status(kernel):
    print(sh("kaggle", "kernels", "status", f"{USER}/{kernel}"))


def pull(kernel):
    out = ROOT / "outputs" / "kaggle" / kernel
    out.mkdir(parents=True, exist_ok=True)
    print(sh("kaggle", "kernels", "output", f"{USER}/{kernel}", "-p", str(out), "--force"))
    sys.path.insert(0, str(ROOT / "src"))
    from stutter.tracking import log_run

    for summary in sorted(out.rglob("summary.json")):
        print(summary.parent.name, "->", log_run(summary.parent) or "already in MLflow")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["push", "status", "pull", "build"])
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--jobs")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="CPU-only kernel (no GPU quota)")
    parser.add_argument("--no-data", action="store_true", help="do not attach the data kernel")
    parser.add_argument("--extra-source", action="append", default=[],
                        help="also attach this kernel's output, e.g. one holding asr/*.csv")
    parser.add_argument("--dataset", action="append", default=[],
                        help="attach a Kaggle dataset, e.g. danimarch/libristutter-unchanged")
    parser.add_argument("--pip", action="append", default=[],
                        help="pip package to install in the kernel before the jobs start")
    parser.add_argument("--out", help="build: where to write run.py (local dry run)")
    args = parser.parse_args()
    if args.action == "build":
        Path(args.out).write_text(build_script(args.jobs, "dry-run", args.pip)[0])
    elif args.action == "push":
        push(args.kernel, args.jobs, args.allow_dirty, args.cpu,
             None if args.no_data else DATA_KERNEL, args.extra_source, args.dataset, args.pip)
    elif args.action == "status":
        status(args.kernel)
    else:
        pull(args.kernel)


if __name__ == "__main__":
    main()
