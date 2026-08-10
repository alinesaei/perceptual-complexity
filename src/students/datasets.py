import numpy as np
import pandas as pd
import torch
import librosa
from pathlib import Path
from torch.utils.data import Dataset

TARGETS = ["pulse_clarity", "event_density", "spectral_flatness"]

class WindowDataset(Dataset):
    def __init__(self, csv_path, windows_dir, sr=24000, stats=None,
                 log_flatness=True, files=None):
        self.df = pd.read_csv(csv_path)
        if log_flatness:
            self.df["spectral_flatness"] = np.log(
                self.df["spectral_flatness"] + 1e-6)
        if files is not None:                      # subset to given windows
            self.df = self.df[self.df["file"].isin(files)]
        self.df = self.df.reset_index(drop=True)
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