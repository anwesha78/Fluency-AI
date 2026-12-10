"""Write kaggle/jobs/p1_round3.json: ASR fusion x SpecAugment, 3 seeds each.

Configurations (all on configs/phase1/ft_wavlm.yaml, the round-1 winner):
    wavlm            plain fine-tuned WavLM
    wavlm_spec       + SpecAugment (mask_time_prob 0.05; +0.004 in round 2, within noise)
    wavlm_asr        + Whisper features fused into the head (8 features + missing flag)
    wavlm_spec_asr   both

Three seeds per configuration, because round-2 differences (~0.01-0.02 macro F1)
are of the order of seed-to-seed variation. The seed ensemble needs no GPU:
it averages the saved val probabilities (python -m stutter.ensemble).

The kernel must attach fluency-p1-round2, whose asr/ CSVs the runner merges into the
data folder:
    python kaggle/launch.py push --kernel fluency-p1-round3 \
        --jobs kaggle/jobs/p1_round3.json --extra-source fluency-p1-round2
"""
import argparse
import json
from pathlib import Path

SPEC = ["model.spec_augment.mask_time_prob=0.05", "model.spec_augment.mask_feature_prob=0.0"]
ASR = ["data.asr_features={train: asr_features_train.csv, val: asr_features_val.csv, "
       "test: asr_features_test.csv}"]
CONFIGS = {
    "wavlm": [],
    "wavlm_spec": SPEC,
    "wavlm_asr": ASR,
    "wavlm_spec_asr": SPEC + ASR,
}
SEEDS = (42, 43, 44)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path(__file__).with_name("p1_round3.json")))
    args = parser.parse_args()
    jobs = []
    for seed in SEEDS:  # seed-major order: every configuration gets a first seed early
        for name, overrides in CONFIGS.items():
            run = f"r3_{name}_s{seed}"
            cmd = ["-m", "stutter.train", "--config", "configs/phase1/ft_wavlm.yaml",
                   "--set", f"name={run}", "--set", f"seed={seed}"]
            for item in overrides:
                cmd += ["--set", item]
            jobs.append({"name": run, "cmd": cmd})
    Path(args.out).write_text(json.dumps(jobs, indent=1) + "\n")
    print(f"{len(jobs)} jobs -> {args.out}")


if __name__ == "__main__":
    main()
