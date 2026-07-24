"""Spectral Flatness: geometric/arithmetic mean ratio of the power spectrum,
averaged over frames (Peeters 2011)."""
import numpy as np
import librosa

def spectral_flatness(y: np.ndarray, sr: int, n_fft: int = 2048,
                      hop_length: int = 512) -> float:
    sf = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_length)
    return float(np.mean(sf))