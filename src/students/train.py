"""Fine-tune AST or MERT to predict DSP descriptors.

    python -m src.students.train --model ast # original 3 descriptors
    python -m src.students.train --model ast --config configs/selected.yaml  # selected descriptors
"""
import argparse
import yaml
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy.stats import spearmanr
from tqdm import tqdm

from src.students.datasets import WindowDataset, TARGETS


def build_model(name, n_targets=3):
    if name == "ast":
        from src.students.ast_model import ASTStudent
        return ASTStudent(n_targets=n_targets)
    if name == "mert":
        from src.students.mert_model import MERTStudent
        return MERTStudent(n_targets=n_targets)
    raise ValueError(name)


def evaluate(model, loader, device, targets):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, t in loader:
            preds.append(model(x.to(device)).cpu().numpy())
            trues.append(t.numpy())
    P, T = np.vstack(preds), np.vstack(trues)
    return {k: spearmanr(P[:, i], T[:, i]).correlation for i, k in enumerate(targets)}


def split_files(targets_csv, seed=42, val_frac=0.15):
    """Track-level split: all windows of a track on the same side."""
    df = pd.read_csv(targets_csv)
    df["track"] = df["file"].str.replace(r"_w\d+\.wav", "", regex=True)
    tracks = df["track"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(tracks)
    val_tracks = set(tracks[:max(1, int(val_frac * len(tracks)))])
    return (df[~df["track"].isin(val_tracks)]["file"],
            df[df["track"].isin(val_tracks)]["file"], len(tracks), len(val_tracks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ast", "mert"], required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    targets = cfg["train"].get("targets", TARGETS)
    log_targets = cfg["train"].get("log_targets", ["spectral_flatness"])
    tag = cfg["paths"].get("tag", "")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | targets: {targets}")

    train_files, val_files, n_tracks, n_val = split_files(cfg["paths"]["targets_csv"])
    print(f"Tracks: {n_tracks} total, {n_val} val | "
          f"Windows: {len(train_files)} train, {len(val_files)} val")

    kw = dict(targets=targets, log_targets=log_targets)
    train_ds = WindowDataset(cfg["paths"]["targets_csv"], cfg["paths"]["windows_dir"],
                             files=train_files, **kw)
    val_ds = WindowDataset(cfg["paths"]["targets_csv"], cfg["paths"]["windows_dir"],
                           files=val_files, stats=train_ds.stats(), **kw)
    tl = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True)
    vl = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"])

    model = build_model(args.model, n_targets=len(targets)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])
    lossf = torch.nn.MSELoss()

    ckdir = Path(cfg["paths"]["checkpoints"])
    ckdir.mkdir(exist_ok=True)
    ckpt = ckdir / f"{args.model}{'_' + tag if tag else ''}_best.pt"
    best = -1.0
    for ep in range(cfg["train"]["epochs"]):
        model.train()
        for x, t in tqdm(tl, desc=f"epoch {ep}"):
            opt.zero_grad()
            loss = lossf(model(x.to(device)), t.to(device))
            loss.backward()
            opt.step()
        rho = evaluate(model, vl, device, targets)
        mean_rho = float(np.mean(list(rho.values())))
        print(f"epoch {ep}: " + " ".join(f"{k}={v:.3f}" for k, v in rho.items())
              + f" | mean rho={mean_rho:.3f}")
        if mean_rho > best:
            best = mean_rho
            torch.save(model.state_dict(), ckpt)
            print(f"  saved new best -> {ckpt}")
    print(f"Best mean Spearman rho: {best:.3f}")


if __name__ == "__main__":
    main()
