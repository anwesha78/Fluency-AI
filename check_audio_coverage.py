import pandas as pd
import os
from src.config import AUDIO_DIR, DATA_DIR

base = AUDIO_DIR

for name in ["train", "val", "test"]:
    df = pd.read_csv(DATA_DIR / f"{name}.csv")

    missing = 0

    for _, row in df.iterrows():
        wav = os.path.join(
            base,
            str(row["Show"]).strip(),
            str(row["EpId"]).strip() + ".wav"
        )

        if not os.path.exists(wav):
            missing += 1

    print(f"{name}: clips={len(df)}, missing_audio={missing}")
