import numpy as np
import pandas as pd
import torch
import librosa
from pathlib import Path
from torch.utils.data import Dataset

TARGETS = ["pulse_clarity", "event_density", "spectral_flatness"]

class WindowDataset(Dataset):
    """Returns raw 24 kHz waveform + z-scored DSP targets.
    Feature extraction AST spectrogram / MERT processor happens in the model wrapper."""
    def __init__(self, csv_path, windows_dir, sr=24000, stats=None):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.dir = Path(windows_dir)
        self.sr = sr
        if stats is None:
            self.mean = self.df[TARGETS].mean().values.astype(np.float32)
            self.std = self.df[TARGETS].std().values.astype(np.float32)
        else:
            self.mean, self.std = stats

    def stats(self):
        return self.mean, self.std

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        y, _ = librosa.load(self.dir / row["file"], sr=self.sr, mono=True)
        t = (row[TARGETS].values.astype(np.float32) - self.mean) / (self.std + 1e-8)
        return torch.from_numpy(y), torch.from_numpy(t)