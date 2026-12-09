"""Train one configuration and select the checkpoint on the validation set.

    python -m stutter.train --config configs/phase1/hubert_ft.yaml \
        [--set train.epochs=1 --set train.batch_size=4] [--limit 64]

The test split is never read here; see stutter.evaluate.
"""

import argparse
import json
import math
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from config import get_device
from stutter.augment import Augmenter
from stutter.common import (
    OUTPUT_ROOT,
    build_model,
    load_asr_features,
    load_config,
    resolve_data_path,
    seed_everything,
)
from stutter.data import (
    KEY_COLUMNS,
    LABELS,
    ClipDataset,
    balanced_sampler,
    check_episode_disjoint,
    inverse_frequency_weights,
    read_manifest,
)
from stutter.losses import build_loss
from stutter.metrics import classification_metrics
from stutter.models import encoder_revision


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        import os

        return os.environ.get("STUTTER_GIT_COMMIT", "unknown")


def build_optimizer(model, t):
    """AdamW with layer-wise learning-rate decay.

    Head, pooling and layer weights use head_lr. The top trainable encoder
    layer uses encoder_lr and each layer below it is multiplied by
    layer_decay, so lower (more general) layers change less.
    """
    no_decay = ("bias", "layer_norm", "LayerNorm")
    groups = [{"params": model.head_parameters(), "lr": t["head_lr"],
               "weight_decay": t["weight_decay"]}]
    for depth, layer in enumerate(model.encoder_layer_groups()):
        lr = t["encoder_lr"] * t["layer_decay"] ** depth
        named = [(n, p) for n, p in layer.named_parameters() if p.requires_grad]
        groups.append({"params": [p for n, p in named if not any(k in n for k in no_decay)],
                       "lr": lr, "weight_decay": t["weight_decay"]})
        groups.append({"params": [p for n, p in named if any(k in n for k in no_decay)],
                       "lr": lr, "weight_decay": 0.0})
    groups = [g for g in groups if g["params"]]
    return torch.optim.AdamW(groups)


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    logits_all, labels_all = [], []
    for audio, extra, y in loader:
        with torch.autocast("cuda", enabled=amp):
            logits = model(audio.to(device), extra.to(device))
        logits_all.append(logits.float().cpu())
        labels_all.append(y)
    return torch.cat(logits_all), torch.cat(labels_all)


def run(cfg, limit=None, encoder_config=None):
    seed_everything(cfg["seed"])
    t = cfg["train"]
    device = get_device()
    amp = bool(t["amp"]) and device.type == "cuda"
    run_dir = OUTPUT_ROOT / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    train_df = read_manifest(resolve_data_path(cfg["data"]["train"]))
    val_df = read_manifest(resolve_data_path(cfg["data"]["val"]))
    check_episode_disjoint({"train": train_df, "val": val_df})
    if limit:
        train_df = train_df.sample(min(limit, len(train_df)), random_state=0).reset_index(drop=True)
        val_df = val_df.sample(min(limit, len(val_df)), random_state=0).reset_index(drop=True)

    extra_train = extra_val = None
    asr_stats = None
    asr = cfg["data"].get("asr_features")
    if asr:
        extra_train, asr_stats = load_asr_features(train_df, resolve_data_path(asr["train"]))
        extra_val, _ = load_asr_features(val_df, resolve_data_path(asr["val"]), asr_stats)
    extra_dim = 0 if extra_train is None else extra_train.shape[1]

    augment = None
    if cfg.get("augment"):
        aug_cfg = dict(cfg["augment"])
        if aug_cfg.get("noise_dir"):
            aug_cfg["noise_dir"] = resolve_data_path(aug_cfg["noise_dir"])
            if not any(aug_cfg["noise_dir"].rglob("*.*")):
                raise FileNotFoundError(f"no noise files in {aug_cfg['noise_dir']}")
        augment = Augmenter(seed=cfg["seed"], **aug_cfg)
    train_ds = ClipDataset(train_df, augment=augment, extra_features=extra_train)
    val_ds = ClipDataset(val_df, extra_features=extra_val)

    sampler = balanced_sampler(train_df, cfg["seed"]) if t["sampler"] == "balanced" else None
    loader_kw = dict(batch_size=t["batch_size"], num_workers=t["num_workers"],
                     pin_memory=device.type == "cuda",
                     persistent_workers=t["num_workers"] > 0)
    train_loader = DataLoader(train_ds, shuffle=sampler is None, sampler=sampler,
                              drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    model = build_model(cfg, extra_dim=extra_dim, encoder_config=encoder_config).to(device)
    class_weights = inverse_frequency_weights(train_df).to(device)
    criterion = build_loss(t["loss"], class_weights, t["focal_gamma"], t["label_smoothing"]).to(device)
    optimizer = build_optimizer(model, t)
    steps = t["epochs"] * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(t["warmup_ratio"] * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{cfg['name']}] device={device} amp={amp} train={len(train_ds)} val={len(val_ds)} "
          f"trainable_params={n_trainable:,} extra_dim={extra_dim}", flush=True)

    history, best, best_score, bad_epochs = [], None, -math.inf, 0
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        start, total_loss, seen = time.time(), 0.0, 0
        for step, (audio, extra, y) in enumerate(train_loader, 1):
            audio, extra, y = audio.to(device), extra.to(device), y.to(device)
            with torch.autocast("cuda", enabled=amp):
                logits = model(audio, extra)
            loss = criterion(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if t["grad_clip"]:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], t["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item() * y.size(0)
            seen += y.size(0)
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}", flush=True)

        val_logits, val_labels = predict(model, val_loader, device, amp)
        val_loss = torch.nn.functional.cross_entropy(val_logits, val_labels).item()
        m = classification_metrics(val_labels.numpy(), val_logits.argmax(1).numpy())
        row = {"epoch": epoch, "train_loss": total_loss / max(seen, 1), "val_loss": val_loss,
               "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"],
               "val_weighted_f1": m["weighted_f1"], "epoch_seconds": time.time() - start}
        row.update({f"val_f1_{k}": v["f1"] for k, v in m["per_class"].items()})
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"  epoch {epoch}: train_loss {row['train_loss']:.4f} val_loss {val_loss:.4f} "
              f"val_acc {m['accuracy']:.4f} val_macroF1 {m['macro_f1']:.4f} "
              f"({row['epoch_seconds']:.0f}s)", flush=True)

        score = -val_loss if t["select_metric"] == "loss" else m["macro_f1"]
        if score > best_score:
            best_score, bad_epochs = score, 0
            best = {"epoch": epoch, "val_loss": val_loss, "val_accuracy": m["accuracy"],
                    "val_macro_f1": m["macro_f1"], "val_weighted_f1": m["weighted_f1"]}
            torch.save({"trainable_state": model.trainable_state_dict(), "config": cfg,
                        "extra_dim": extra_dim, "asr_stats": asr_stats, "labels": LABELS,
                        "encoder_revision": encoder_revision(model)}, run_dir / "checkpoint.pt")
            probs = torch.softmax(val_logits, 1).numpy()
            preds = val_df[KEY_COLUMNS].copy()
            preds["label"], preds["pred"] = val_labels.numpy(), probs.argmax(1)
            for i, label in enumerate(LABELS):
                preds[f"p_{label}"] = probs[:, i]
            preds.to_csv(run_dir / "val_predictions.csv", index=False)
        else:
            bad_epochs += 1
            if t["patience"] and bad_epochs >= t["patience"]:
                print(f"  early stop after epoch {epoch}", flush=True)
                break

    summary = {
        "name": cfg["name"], "best": best,
        "tags": {"git_commit": git_commit(), "device": str(device),
                 "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
                 "torch": torch.__version__, "limit": limit, "trainable_params": n_trainable},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    from stutter.tracking import log_run

    log_run(run_dir)
    print(f"[{cfg['name']}] best epoch {best['epoch']} val macro F1 {best['val_macro_f1']:.4f}", flush=True)
    return run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], help="override, e.g. train.epochs=1")
    parser.add_argument("--limit", type=int, help="subsample train/val (smoke tests)")
    args = parser.parse_args()
    run(load_config(args.config, args.set), limit=args.limit)


if __name__ == "__main__":
    main()
