"""Cut full tracks into non-overlapping 10.24 s windows at 24 kHz."""
import argparse
from pathlib import Path
import librosa
import soundfile as sf

def window_track(path: Path, out_dir: Path, sr: int = 24000, win_s: float = 10.24):
    y, _ = librosa.load(path, sr=sr, mono=True)
    n = int(win_s * sr)
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for i, start in enumerate(range(0, len(y) - n + 1, n)):
        seg = y[start:start + n]
        sf.write(out_dir / f"{path.stem}_w{i:03d}.wav", seg, sr)
        count += 1
    return count

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", default="data/windows")
    args = ap.parse_args()
    files = sorted(Path(args.in_dir).glob("*"))
    total = 0
    for f in files:
        if f.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"}:
            total += window_track(f, Path(args.out_dir))
    print(f"Wrote {total} windows from {len(files)} tracks.")

if __name__ == "__main__":
    main()