import numpy as np, pandas as pd, soundfile as sf, pyloudnorm as pyln
from pathlib import Path

df = pd.read_csv("data/targets/dsp_targets.csv")
df["track"] = df["file"].str.replace(r"_w\d+\.wav", "", regex=True)
df["widx"] = df["file"].str.extract(r"_w(\d+)\.wav").astype(int)

# same seed-42 split as training; practice clips come from TRAIN tracks only
tracks = df["track"].unique()
rng = np.random.default_rng(42); rng.shuffle(tracks)
val = set(tracks[:max(1, int(0.15 * len(tracks)))])
train = df[~df["track"].isin(val) & (df["widx"] > 0)]

# 5 candidates each, so you can pick by ear
sparse = train.nsmallest(5, "event_density")
dense = train.nlargest(5, "event_density")
print("SPARSE candidates:\n", sparse[["file", "event_density", "pulse_clarity"]])
print("DENSE candidates:\n", dense[["file", "event_density", "pulse_clarity"]])

out = Path("data/survey/audio"); meter = None
for name, row in [("practice_1", sparse.iloc[0]), ("practice_2", dense.iloc[0])]:
    y, sr = sf.read(f"data/windows/{row['file']}")
    meter = meter or pyln.Meter(sr)
    y = pyln.normalize.loudness(y, meter.integrated_loudness(y), -14.0)
    y = y * min(1.0, 0.99 / np.max(np.abs(y)))
    sf.write(out / f"{name}.wav", y, sr)
    print(f"{name}: {row['file']}")