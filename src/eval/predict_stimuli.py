import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch

from src.students.datasets import TARGETS
from src.students.train import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ast", "mert"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stimuli", default="data/survey/stimuli.csv")
    ap.add_argument("--windows_dir", default="data/windows")
    ap.add_argument("--sr", type=int, default=24000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    stim = pd.read_csv(args.stimuli)
    if "excluded_reason" in stim:
        stim = stim[stim["excluded_reason"].isna()]

    model = build_model(args.model).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    rows = []
    with torch.no_grad():
        for _, r in stim.iterrows():
            path = Path(args.windows_dir) / r["file"]
            y, _ = librosa.load(path, sr=args.sr, mono=True)
            x = torch.from_numpy(y.astype(np.float32)).unsqueeze(0).to(device)
            p = model(x)[0].cpu().numpy()
            rows.append({"stim_id": r["stim_id"], "file": r["file"],
                         **{f"pred_{t}": float(v) for t, v in zip(TARGETS, p)}})
            print(f"{r['stim_id']}  " + "  ".join(f"{v:+.2f}" for v in p))

    out = Path(args.out or f"data/survey/model_predictions_{args.model}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n{len(rows)} predictions -> {out}")


if __name__ == "__main__":
    main()