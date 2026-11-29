"""Stratified, seeded stimulus selection for the listening survey.

Selection rules:
  1. Validation-track windows only (same seed-42 split as train.py).
  2. For long tracks (>=4 windows), drop first and last window
     (intros/outros); FMA clips (2 windows) are already mid-song excerpts.
  3. Max one window per track.
  4. Stratified: per genre x pulse-clarity tercile, sample up to
     --per_cell windows (seeded).
  5. Tail top-up: for each descriptor, ensure at least --min_tail stimuli
     in the pool's bottom-5% and top-5% tails (seeded, one per track).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets_csv", default="data/targets/dsp_targets.csv")
    ap.add_argument("--manifest", default="data/targets/manifest.csv")
    ap.add_argument("--per_cell", type=int, default=8)
    ap.add_argument("--min_tail", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/survey/stimuli.csv")
    args = ap.parse_args()

    targets = ["pulse_clarity", "event_density", "spectral_flatness"]

    df = pd.read_csv(args.targets_csv)
    df["track"] = df["file"].str.replace(r"_w\d+\.wav", "", regex=True)
    df["widx"] = df["file"].str.extract(r"_w(\d+)\.wav").astype(int)
    man = pd.read_csv(args.manifest)
    df = df.merge(man, on="track")

    # tail thresholds from the FULL pool, before any filtering
    tails = {k: (df[k].quantile(0.05), df[k].quantile(0.95)) for k in targets}

    # --- 1. val tracks only (same split as train.py) ---
    tracks = df["track"].unique()
    rng = np.random.default_rng(42)          # split seed, fixed
    rng.shuffle(tracks)
    n_val = max(1, int(0.15 * len(tracks)))
    df = df[df["track"].isin(set(tracks[:n_val]))]

    # --- 2. drop first/last window ONLY for long tracks (>=4 windows) ---
    last = df.groupby("track")["widx"].transform("max")
    nwin = last + 1
    long_track = nwin >= 4
    keep = (~long_track) | ((df["widx"] > 0) & (df["widx"] < last))
    df = df[keep]

    # --- 4. stratified core sample ---
    df["pc_bin"] = pd.qcut(df["pulse_clarity"], 3, labels=["low", "mid", "high"])

    picks = []
    for (genre, b), cell in df.groupby(["genre", "pc_bin"], observed=True):
        cell = cell.sample(frac=1, random_state=args.seed)   # shuffle
        cell = cell.drop_duplicates("track")                  # 3. one per track
        picks.append(cell.head(args.per_cell))

    sel = pd.concat(picks)

    # --- 5. tail top-up for every descriptor ---
    def used_tracks():
        return set(sel["track"])

    for k in targets:
        lo_thr, hi_thr = tails[k]
        for name, mask_fn in [("bottom", lambda d: d[k] <= lo_thr),
                              ("top", lambda d: d[k] >= hi_thr)]:
            have = mask_fn(sel).sum()
            need = args.min_tail - have
            if need <= 0:
                continue
            cand = df[mask_fn(df)
                      & ~df["track"].isin(used_tracks())]
            cand = (cand.sample(frac=1, random_state=args.seed)
                        .drop_duplicates("track").head(need))
            if len(cand) < need:
                print(f"NOTE: {k} {name} tail: wanted {need} more, "
                      f"only {len(cand)} available in val pool")
            sel = pd.concat([sel, cand])
            if len(cand):
                print(f"top-up: +{len(cand)} for {k} {name} tail")

    sel = sel.reset_index(drop=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(out, index=False)

    print("\ncell counts:")
    print(sel.groupby(["genre", "pc_bin"], observed=True).size())
    print("\ntail counts after top-up:")
    for k in targets:
        lo_thr, hi_thr = tails[k]
        print(f"  {k:20s} bottom: {(sel[k] <= lo_thr).sum():2d}  "
              f"top: {(sel[k] >= hi_thr).sum():2d}")
    print(f"\n{len(sel)} stimuli -> {out}")


if __name__ == "__main__":
    main()