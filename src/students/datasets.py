import numpy as np
import pandas as pd
import torch
import librosa
from pathlib import Path
from torch.utils.data import Dataset

# default = the original three DSP descriptors \
TARGETS = ["pulse_clarity", "event_density", "spectral_flatness"]


class WindowDataset(Dataset):
    """Returns raw 24 kHz waveform + z-scored descriptor targets.

    targets:      which columns of the targets CSV to predict
    log_targets:  columns to log-transform first (skewed ratio measures)
    stats:        (mean, std) from the training set, so validation uses the same scaling
    """

    def __init__(self, csv_path, windows_dir, sr=24000, stats=None, files=None,
                 targets=None, log_targets=("spectral_flatness",)):
        self.targets = list(targets or TARGETS)
        self.df = pd.read_csv(csv_path)
        for c in log_targets:
            if c in self.targets:
                self.df[c] = np.log(self.df[c] + 1e-6)
        if files is not None:
            self.df = self.df[self.df["file"].isin(files)]
        self.df = self.df.reset_index(drop=True)
        self.dir = Path(windows_dir)
        self.sr = sr
        if stats is None:
            self.mean = self.df[self.targets].mean().values.astype(np.float32)
            self.std = self.df[self.targets].std().values.astype(np.float32)
        else:
            self.mean, self.std = stats

    def stats(self):
        return self.mean, self.std

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        y, _ = librosa.load(self.dir / row["file"], sr=self.sr, mono=True)
        t = (row[self.targets].values.astype(np.float32) - self.mean) / (self.std + 1e-8)
        return torch.from_numpy(y), torch.from_numpy(t)
