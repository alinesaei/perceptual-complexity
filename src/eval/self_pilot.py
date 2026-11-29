"""Self-pilot: rate a few windows yourself, compare with DSP + model predictions.
Run locally (needs audio playback + trained checkpoints copied from Drive)."""
import argparse
import numpy as np
import pandas as pd
import torch

from src.students.datasets import WindowDataset, TARGETS
from src.students.train import build_model


def pick_windows(df, n=3, seed=0):
    """Pick n windows spread across the pulse-clarity range (low/mid/high)."""
    df = df.sort_values("pulse_clarity").reset_index(drop=True)
    idx = np.linspace(0, len(df) - 1, n, dtype=int)
    return df.iloc[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--targets_csv", default="data/targets/dsp_targets.csv")
    ap.add_argument("--windows_dir", default="data/windows")
    ap.add_argument("--ast_ckpt", default="checkpoints/ast_best_701tracks.pt")
    ap.add_argument("--mert_ckpt", default="checkpoints/mert_best_701tracks_nnaudio.pt")
    args = ap.parse_args()

    df = pd.read_csv(args.targets_csv)
    sel = pick_windows(df, args.n)

    print("\nListen to each file, then rate 1-7:")
    print("  rhythmic complexity  (1 = very simple beat, 7 = very complex)")
    print("  timbral complexity   (1 = clean/tonal,      7 = dense/noisy)\n")

    ratings = []
    for _, row in sel.iterrows():
        path = f"{args.windows_dir}/{row['file']}"
        print(f"\n=== {row['file']} ===")
        print(f"(play it: open '{path}')")
        r = float(input("  your rhythmic complexity (1-7): "))
        t = float(input("  your timbral complexity  (1-7): "))
        ratings.append({"file": row["file"], "you_rhythm": r, "you_timbre": t})

    rat = pd.DataFrame(ratings).merge(sel, on="file")

    # model predictions
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = WindowDataset(args.targets_csv, args.windows_dir,
                       files=rat["file"])
    for name, ckpt in [("ast", args.ast_ckpt), ("mert", args.mert_ckpt)]:
        try:
            m = build_model(name).to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device))
            m.eval()
            preds = []
            with torch.no_grad():
                for i in range(len(ds)):
                    x, _ = ds[i]
                    preds.append(m(x.unsqueeze(0).to(device))[0].cpu().numpy())
            P = np.vstack(preds)
            for j, k in enumerate(TARGETS):
                rat[f"{name}_{k}"] = P[:, j]
        except FileNotFoundError:
            print(f"({name} checkpoint not found, skipping)")

    pd.set_option("display.width", 200)
    print("\n--- comparison (raw values; compare RANK ORDER, not magnitudes) ---")
    cols = ["file", "you_rhythm", "you_timbre",
            "pulse_clarity", "event_density", "spectral_flatness"] + \
           [c for c in rat.columns if c.startswith(("ast_", "mert_"))]
    print(rat[cols].round(3).to_string(index=False))
    rat.to_csv("self_pilot_ratings.csv", index=False)
    print("\nSaved to self_pilot_ratings.csv")


if __name__ == "__main__":
    main()