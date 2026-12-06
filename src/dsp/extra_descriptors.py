"""Complementary DSP descriptors (Phase 3 of the proposal).

Descriptors in addition to pulse clarity, event density and spectral flatness.

Proposal set (complementary descriptors):

  syncopation        share of onset energy on off-beat 16th positions of a tracked
                     beat grid (0 = all energy on beats, higher = more off-beat)
  ioi_entropy        Shannon entropy (bits) of the inter-onset-interval histogram
                     (higher = less regular timing)
  spectral_contrast  mean spectral contrast over octave bands and frames
                     (peak-vs-valley difference; higher = clearer, sparser spectrum)
  mfcc_variance      mean over MFCC 1-12 of their variance over time
                     (higher = timbre changes more within the window)

Added from participants' open answers ("speed", "number of instruments"):
  tempo              estimated tempo in BPM (beat tracker; octave errors possible)
  spectral_centroid  mean spectral centroid in Hz (brightness)
  spectral_bandwidth mean spectral bandwidth in Hz (how widely energy is spread)
  chroma_entropy     mean entropy (bits) of the normalised chroma per frame
                     (higher = more different pitch classes sounding at once)
  spectral_change    mean cosine distance between mel spectra 0.5 s apart
                     (higher = the sound changes more over the window)

Usage (local, from the repo root):
    # only the 95 survey clips (fast, for descriptor selection)
    python -m src.dsp.extra_descriptors --only data/survey/stimuli.csv
    # all windows (needed later to retrain the students on new targets)
    python -m src.dsp.extra_descriptors

Output: data/targets/extra_targets.csv  (file + the four descriptors)
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

SR, HOP, N_FFT = 24000, 512, 2048


def syncopation(y, sr):
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=HOP)
    if len(beats) < 3:
        return np.nan                                  # no usable beat grid
    times = librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=HOP)
    bt = librosa.frames_to_time(beats, sr=sr, hop_length=HOP)
    on, off = 0.0, 0.0
    for b0, b1 in zip(bt[:-1], bt[1:]):                # each beat split into 4 sixteenths
        grid = b0 + (b1 - b0) * np.arange(4) / 4
        idx = np.searchsorted(times, grid).clip(0, len(env) - 1)
        on += env[idx[0]]
        off += env[idx[1:]].sum()
    total = on + off
    return float(off / total) if total > 0 else np.nan


def ioi_entropy(y, sr):
    onsets = librosa.onset.onset_detect(y=y, sr=sr, hop_length=HOP, units="time")
    if len(onsets) < 3:
        return 0.0
    ioi = np.diff(onsets)
    hist, _ = np.histogram(ioi, bins=np.arange(0, 2.05, 0.05))   # 50 ms bins up to 2 s
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def spectral_contrast(y, sr):
    c = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)
    return float(c.mean())


def mfcc_variance(y, sr):
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=N_FFT, hop_length=HOP)
    return float(m[1:].var(axis=1).mean())             # skip MFCC 0 (loudness)


def tempo(y, sr):
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    try:
        t = librosa.feature.rhythm.tempo(onset_envelope=env, sr=sr, hop_length=HOP)
    except AttributeError:                              # older librosa
        t = librosa.beat.tempo(onset_envelope=env, sr=sr, hop_length=HOP)
    return float(np.atleast_1d(t)[0])


def spectral_centroid(y, sr):
    return float(librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP).mean())


def spectral_bandwidth(y, sr):
    return float(librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP).mean())


def chroma_entropy(y, sr):
    c = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)
    c = c[:, c.sum(axis=0) > 1e-8]
    if c.shape[1] == 0:
        return np.nan
    p = c / c.sum(axis=0, keepdims=True)
    return float((-(p * np.log2(p + 1e-12)).sum(axis=0)).mean())


def spectral_change(y, sr):
    m = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=64)
    m = np.log1p(m)
    lag = max(1, int(0.5 * sr / HOP))                   # compare frames 0.5 s apart
    a, b = m[:, :-lag], m[:, lag:]
    num = (a * b).sum(axis=0)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12
    return float((1 - num / den).mean())


FUNCS = {"syncopation": syncopation, "ioi_entropy": ioi_entropy,
         "spectral_contrast": spectral_contrast, "mfcc_variance": mfcc_variance,
         "tempo": tempo, "spectral_centroid": spectral_centroid,
         "spectral_bandwidth": spectral_bandwidth, "chroma_entropy": chroma_entropy,
         "spectral_change": spectral_change}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows_dir", default="data/windows")
    ap.add_argument("--only", default=None,
                    help="CSV with a 'file' column (e.g. stimuli.csv) to restrict to those windows")
    ap.add_argument("--out", default="data/targets/extra_targets.csv")
    args = ap.parse_args()

    if args.only:
        files = pd.read_csv(args.only)["file"].tolist()
    else:
        files = sorted(p.name for p in Path(args.windows_dir).glob("*.wav"))

    rows, failed = [], []
    for f in tqdm(files):
        try:
            y, sr = librosa.load(Path(args.windows_dir) / f, sr=SR, mono=True)
            rows.append({"file": f, **{k: fn(y, sr) for k, fn in FUNCS.items()}})
        except Exception as e:                          # corrupt / unreadable file
            failed.append((f, str(e)))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"\n{len(df)} windows -> {out}")
    print(df.describe().round(3).to_string())
    if failed:
        print(f"\n{len(failed)} files failed, e.g. {failed[:3]}")
    nan = df.isna().sum()
    if nan.any():
        print("\nMissing values (e.g. no beat found for syncopation):\n" + nan[nan > 0].to_string())


if __name__ == "__main__":
    main()