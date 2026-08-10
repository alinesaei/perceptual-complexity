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


def build_model(name):
    if name == "ast":
        from src.students.ast_model import ASTStudent
        return ASTStudent()
    if name == "mert":
        from src.students.mert_model import MERTStudent
        return MERTStudent()
    raise ValueError(name)


def evaluate(model, loader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, t in loader:
            p = model(x.to(device))
            preds.append(p.cpu().numpy())
            trues.append(t.numpy())
    P, T = np.vstack(preds), np.vstack(trues)
    return {k: spearmanr(P[:, i], T[:, i]).correlation
            for i, k in enumerate(TARGETS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ast", "mert"], required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # track-level train/val split (no window leakage)
    df = pd.read_csv(cfg["paths"]["targets_csv"])
    df["track"] = df["file"].str.replace(r"_w\d+\.wav", "", regex=True)

    tracks = df["track"].unique()
    rng = np.random.default_rng(42)
    rng.shuffle(tracks)
    n_val = max(1, int(0.15 * len(tracks)))
    val_tracks = set(tracks[:n_val])

    train_files = df[~df["track"].isin(val_tracks)]["file"]
    val_files = df[df["track"].isin(val_tracks)]["file"]
    print(f"Tracks: {len(tracks)} total, {len(val_tracks)} val | "
          f"Windows: {len(train_files)} train, {len(val_files)} val")

    train_ds = WindowDataset(cfg["paths"]["targets_csv"],
                             cfg["paths"]["windows_dir"], files=train_files)
    val_ds = WindowDataset(cfg["paths"]["targets_csv"],
                           cfg["paths"]["windows_dir"],
                           files=val_files, stats=train_ds.stats())

    tl = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"],
                    shuffle=True)
    vl = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"])

    # model, optimizer
    model = build_model(args.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])
    lossf = torch.nn.MSELoss()

    # training loop
    best = -1.0
    ckdir = Path(cfg["paths"]["checkpoints"])
    ckdir.mkdir(exist_ok=True)

    for ep in range(cfg["train"]["epochs"]):
        model.train()
        for x, t in tqdm(tl, desc=f"epoch {ep}"):
            opt.zero_grad()
            loss = lossf(model(x.to(device)), t.to(device))
            loss.backward()
            opt.step()

        rho = evaluate(model, vl, device)
        mean_rho = float(np.mean(list(rho.values())))
        print(f"epoch {ep}: " +
              " ".join(f"{k}={v:.3f}" for k, v in rho.items()) +
              f" | mean rho={mean_rho:.3f}")

        if mean_rho > best:
            best = mean_rho
            torch.save(model.state_dict(), ckdir / f"{args.model}_best.pt")
            print(f"  saved new best -> {ckdir / (args.model + '_best.pt')}")

    print(f"Best mean Spearman rho: {best:.3f}")


if __name__ == "__main__":
    main()