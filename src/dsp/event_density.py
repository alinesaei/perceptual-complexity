"""Event Density: onset count per second via peak-picking on the onset envelope."""
import numpy as np
import librosa

def event_density(y: np.ndarray, sr: int, hop_length: int = 512) -> float:
    onsets = librosa.onset.onset_detect(
        y=y, sr=sr, hop_length=hop_length, units="time", backtrack=False
    )
    dur = len(y) / sr
    return float(len(onsets) / dur)