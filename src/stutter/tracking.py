"""MLflow logging from run folders.

Training writes plain files (config.yaml, history.csv, summary.json, ...) and
then calls log_run(). Runs made on Kaggle are pulled back and replayed with
`python -m stutter.tracking outputs/kaggle/...`, so the local MLflow store
holds every run regardless of where it trained.

Store: $MLFLOW_TRACKING_URI, default sqlite:///<repo>/mlflow.db.
View:  mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import yaml

from config import PROJECT_ROOT

EXPERIMENT = "sep28k-disfluency"


def _mlflow():
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    if os.environ.get("STUTTER_MLFLOW", "1") == "0":
        return None
    try:
        import mlflow
    except ImportError:
        return None
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    )
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


def log_run(run_dir):
    """Log one run folder to MLflow; skipped if already logged (run_id file)."""
    from stutter.common import flatten

    run_dir = Path(run_dir)
    mlflow = _mlflow()
    if mlflow is None or (run_dir / "mlflow_run_id").exists():
        return None
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())

    with mlflow.start_run(run_name=cfg["name"]) as run:
        mlflow.log_params({k: v for k, v in flatten(cfg).items() if v is not None})
        mlflow.set_tags({k: str(v) for k, v in summary.get("tags", {}).items()})
        history = run_dir / "history.csv"
        if history.exists():
            for _, row in pd.read_csv(history).iterrows():
                step = int(row["epoch"])
                mlflow.log_metrics(
                    {k: float(v) for k, v in row.items() if k != "epoch" and pd.notna(v)},
                    step=step,
                )
        mlflow.log_metrics(
            {f"best_{k}": float(v) for k, v in summary.get("best", {}).items()
             if isinstance(v, (int, float))}
        )
        for name in ["config.yaml", "summary.json", "history.csv", "val_predictions.csv",
                     "metrics_test.json", "metrics_test_1750.json"]:
            if (run_dir / name).exists():
                mlflow.log_artifact(str(run_dir / name))
        (run_dir / "mlflow_run_id").write_text(run.info.run_id)
        return run.info.run_id


def main():
    parser = argparse.ArgumentParser(description="Replay run folders into MLflow")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    for path in args.paths:
        for summary in sorted(Path(path).rglob("summary.json")):
            run_id = log_run(summary.parent)
            print(f"{summary.parent}: {run_id or 'skipped (already logged / disabled)'}")


if __name__ == "__main__":
    main()
