"""Run the DSP teacher on all windows"""
import argparse
from pathlib import Path
import librosa
import pandas as pd
from tqdm import tqdm

from src.dsp.pulse_clarity import pulse_clarity
from src.dsp.event_density import event_density
from src.dsp.spectral_flatness import spectral_flatness

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows_dir", default="data/windows")
    ap.add_argument("--out_csv", default="data/targets/dsp_targets.csv")
    ap.add_argument("--sr", type=int, default=24000)
    args = ap.parse_args()

    rows = []
    files = sorted(Path(args.windows_dir).glob("*.wav"))
    for f in tqdm(files):
        y, sr = librosa.load(f, sr=args.sr, mono=True)
        rows.append({
            "file": f.name,
            "pulse_clarity": pulse_clarity(y, sr),
            "event_density": event_density(y, sr),
            "spectral_flatness": spectral_flatness(y, sr),
        })
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} rows to {out}")

if __name__ == "__main__":
    main()