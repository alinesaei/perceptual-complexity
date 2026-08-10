import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def fma_path(fma_root: Path, track_id: int) -> Path:
    tid = f"{track_id:06d}"
    return fma_root / tid[:3] / f"{tid}.mp3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fma_audio", default="data/fma/fma_small")
    ap.add_argument("--fma_meta", default="data/fma/fma_metadata/tracks.csv")
    ap.add_argument("--genres", nargs="+",
                    default=["Electronic", "Rock", "Folk", "Experimental"])
    ap.add_argument("--per_genre", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="data/raw")
    ap.add_argument("--manifest", default="data/targets/manifest.csv")
    ap.add_argument("--extra_dir", default=None,
                    help="Folder of external tracks (e.g. hardtechno mp3s)")
    ap.add_argument("--extra_genre", default="Hardtechno")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []

    # ---- FMA part ----
    tracks = pd.read_csv(args.fma_meta, index_col=0, header=[0, 1])
    small = tracks[tracks[("set", "subset")] == "small"]
    fma_root = Path(args.fma_audio)

    for genre in args.genres:
        pool = small[small[("track", "genre_top")] == genre]
        if len(pool) == 0:
            print(f"WARNING: no tracks for genre {genre}"); continue
        sel = pool.sample(min(args.per_genre, len(pool)),
                          random_state=args.seed)
        for tid in sel.index:
            src = fma_path(fma_root, tid)
            if not src.exists():
                print(f"missing file, skipping: {src}"); continue
            dst = out / f"fma_{tid:06d}.mp3"
            shutil.copy(src, dst)
            rows.append({
                "track": dst.stem,
                "genre": genre,
                "source": "fma_small",
                "license": sel.loc[tid, ("track", "license")],
            })
        print(f"{genre}: {sum(r['genre']==genre for r in rows)} tracks")

    if args.extra_dir:
        for f in sorted(Path(args.extra_dir).glob("*.mp3")):
            dst = out / f"ht_{f.stem}.mp3"
            shutil.copy(f, dst)
            rows.append({"track": dst.stem, "genre": args.extra_genre,
                         "source": "private", "license": "all-rights-reserved"})
        print(f"{args.extra_genre}: added from {args.extra_dir}")

    mpath = Path(args.manifest); mpath.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(mpath, index=False)
    print(f"Manifest: {len(rows)} tracks -> {mpath}")


if __name__ == "__main__":
    main()