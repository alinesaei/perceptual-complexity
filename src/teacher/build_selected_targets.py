"""Build the training targets for the selected descriptors.

Merges the original DSP targets (dsp_targets.csv: pulse clarity, event density,
spectral flatness) with the complementary descriptors (extra_targets.csv, computed
for ALL windows).

Usage:
    python -m src.teacher.build_selected_targets
Output: data/targets/selected_targets.csv  (file + selected descriptors)
"""
import argparse
import pandas as pd

SELECTED = ["spectral_flatness", "spectral_contrast", "ioi_entropy", "syncopation"]
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsp", default="data/targets/dsp_targets.csv")
    ap.add_argument("--extra", default="data/targets/extra_targets.csv")
    ap.add_argument("--out", default="data/targets/selected_targets.csv")
    ap.add_argument("--descriptors", nargs="+", default=SELECTED)
    args = ap.parse_args()

    dsp = pd.read_csv(args.dsp)
    ex = pd.read_csv(args.extra)
    df = dsp.merge(ex[[c for c in ex.columns if c == "file" or c not in dsp.columns]],
                   on="file", how="inner")
    missing_windows = len(dsp) - len(df)
    if missing_windows:
        print(f"WARNING: {missing_windows} windows in dsp_targets.csv have no extra descriptors "
              "- run src.dsp.extra_descriptors on ALL windows (without --only)")
    df = df[["file"] + args.descriptors]
    nan = df[args.descriptors].isna().sum()
    for c in args.descriptors:                       # e.g. syncopation when no beat is found
        if nan[c]:
            df[c] = df[c].fillna(df[c].median())
            print(f"{c}: {nan[c]} missing values filled with the median")
    df.to_csv(args.out, index=False)
    print(f"{len(df)} windows x {len(args.descriptors)} descriptors -> {args.out}")
    print(df[args.descriptors].describe().round(4).to_string())


if __name__ == "__main__":
    main()
