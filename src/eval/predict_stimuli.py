import argparse
from pathlib import Path
import librosa
import numpy as np
import pandas as pd
import torch
import yaml
from src.students.datasets import TARGETS
from src.students.train import build_model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ast", "mert"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=None, help="config the checkpoint was trained with")
    ap.add_argument("--stimuli", default="data/survey/stimuli.csv")
    ap.add_argument("--windows_dir", default="data/windows")
    ap.add_argument("--sr", type=int, default=24000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    targets, tag = TARGETS, ""
    if args.config:
        cfg = yaml.safe_load(open(args.config))
        targets = cfg["train"].get("targets", TARGETS)
        tag = cfg["paths"].get("tag", "")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    stim = pd.read_csv(args.stimuli)
    if "excluded_reason" in stim:
        stim = stim[stim["excluded_reason"].isna()]

    model = build_model(args.model, n_targets=len(targets)).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    rows = []
    with torch.no_grad():
        for _, r in stim.iterrows():
            y, _ = librosa.load(Path(args.windows_dir) / r["file"], sr=args.sr, mono=True)
            x = torch.from_numpy(y.astype(np.float32)).unsqueeze(0).to(device)
            p = model(x)[0].cpu().numpy()
            rows.append({"stim_id": r["stim_id"], "file": r["file"],
                         **{f"pred_{t}": float(v) for t, v in zip(targets, p)}})
            print(f"{r['stim_id']}  " + "  ".join(f"{v:+.2f}" for v in p))

    out = Path(args.out or f"data/survey/model_predictions_{args.model}{'_' + tag if tag else ''}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n{len(rows)} predictions -> {out}")


if __name__ == "__main__":
    main()
