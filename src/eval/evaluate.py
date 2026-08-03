"""Evaluate a trained student vs DSP targets (and later vs human ratings),
including a shuffled-label baseline."""
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.stats import spearmanr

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
    ds = WindowDataset(args.targets_csv, args.windows_dir)
    dl = DataLoader(ds, batch_size=8)

    model = build_model(args.model).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    preds, trues = [], []
    with torch.no_grad():
        for x, t in dl:
            preds.append(model(x.to(device)).cpu().numpy())
            trues.append(t.numpy())
    P, T = np.vstack(preds), np.vstack(trues)

    rng = np.random.default_rng(0)
    for i, k in enumerate(TARGETS):
        rho = spearmanr(P[:, i], T[:, i]).correlation
        shuf = spearmanr(P[:, i], rng.permutation(T[:, i])).correlation
        print(f"{k:20s}  ρ={rho:.3f}   shuffled-baseline ρ={shuf:.3f}")

if __name__ == "__main__":
    main()