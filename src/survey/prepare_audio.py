"""Copy selected stimuli, loudness-normalize to -14 LUFS, encode to MP3."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import pyloudnorm as pyln

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stimuli", default="data/survey/stimuli.csv")
    ap.add_argument("--windows_dir", default="data/windows")
    ap.add_argument("--out_dir", default="data/survey/audio")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.stimuli)
    meter = None
    for i, row in df.iterrows():
        y, sr = sf.read(Path(args.windows_dir) / row["file"])
        if meter is None:
            meter = pyln.Meter(sr)
        loud = meter.integrated_loudness(y)
        y = pyln.normalize.loudness(y, loud, -14.0)
        peak = np.max(np.abs(y))
        if peak > 0.99:              # prevent clipping
            y = y * (0.99 / peak)
        # anonymized filename: no genre/track hints for participants
        wav_out = out / f"stim_{i:03d}.wav"
        sf.write(wav_out, y, sr)
    df["stim_id"] = [f"stim_{i:03d}" for i in range(len(df))]
    df.to_csv(args.stimuli, index=False)
    print(f"{len(df)} normalized wavs -> {out}")

if __name__ == "__main__":
    main()