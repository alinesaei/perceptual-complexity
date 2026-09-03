"""evaluate a trained student on the validation tracks only (same seed-42 track split as train)with shuffled-label baseline"""
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy.stats import spearmanrs

from src.students.datasets import WindowDataset, TARGETS
from src.students.train import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ast", "mert"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--targets_csv", default="data/targets/dsp_targets.csv")
    ap.add_argument("--windows_dir", default="data/windows")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(args.targets_csv)
    df["track"] = df["file"].str.replace(r"_w\d+\.wav", "", regex=True)
    tracks = df["track"].unique()
    rng = np.random.default_rng(42)
    rng.shuffle(tracks)
    n_val = max(1, int(0.15 * len(tracks)))
    val_tracks = set(tracks[:n_val])

    train_files = df[~df["track"].isin(val_tracks)]["file"]
    val_files = df[df["track"].isin(val_tracks)]["file"]

    train_ds = WindowDataset(args.targets_csv, args.windows_dir,
                             files=train_files)          # only for stats
    val_ds = WindowDataset(args.targets_csv, args.windows_dir,
                           files=val_files, stats=train_ds.stats())
    dl = DataLoader(val_ds, batch_size=8)
    print(f"Evaluating on {len(val_ds)} val windows "
          f"({len(val_tracks)} tracks)")

    model = build_model(args.model).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    preds, trues = [], []
    with torch.no_grad():
        for x, t in dl:
            preds.append(model(x.to(device)).cpu().numpy())
            trues.append(t.numpy())
    P, T = np.vstack(preds), np.vstack(trues)

    rng2 = np.random.default_rng(0)
    for i, k in enumerate(TARGETS):
        rho = spearmanr(P[:, i], T[:, i]).correlation
        shuf = spearmanr(P[:, i], rng2.permutation(T[:, i])).correlation
        print(f"{k:20s}  rho={rho:.3f}   shuffled-baseline rho={shuf:.3f}")


if __name__ == "__main__":
    main()