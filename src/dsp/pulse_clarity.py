"""Pulse Clarity: max autocorrelation peak of the onset envelope (excluding lag 0)."""
import numpy as np
import librosa

def pulse_clarity(y: np.ndarray, sr: int, hop_length: int = 512) -> float:
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    if env.std() < 1e-8:
        return 0.0
    env = (env - env.mean()) / env.std()
    ac = librosa.autocorrelate(env)
    ac = ac / (ac[0] + 1e-12)          # normalize so lag-0 == 1
    # search lags corresponding to 30–300 BPM
    fps = sr / hop_length
    lo = int(fps * 60 / 300)           # min lag (fast tempo)
    hi = int(fps * 60 / 30)            # max lag (slow tempo)
    hi = min(hi, len(ac) - 1)
    if hi <= lo:
        return 0.0
    return float(np.max(ac[lo:hi]))