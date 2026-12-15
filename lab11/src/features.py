"""Audio loading and log-mel features (NumPy/SciPy only, shared by training and inference)."""
from functools import lru_cache

import numpy as np
from scipy.io import wavfile


def load_wav(path, sample_rate):
    sr, audio = wavfile.read(path)
    if sr != sample_rate:
        raise ValueError(f"{path}: expected {sample_rate} Hz, got {sr} Hz")
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
    if audio.ndim > 1:          # original MIMII files have 8 channels; use the first
        audio = audio[:, 0]
    return audio.astype(np.float32)


@lru_cache(maxsize=4)
def mel_filterbank(sample_rate, n_fft, n_mels):
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    edges = mel_to_hz(np.linspace(0.0, hz_to_mel(sample_rate / 2), n_mels + 2))
    freqs = np.linspace(0.0, sample_rate / 2, n_fft // 2 + 1)
    low, centre, high = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up = (freqs - low) / (centre - low)
    down = (high - freqs) / (high - centre)
    return np.maximum(0.0, np.minimum(up, down)).astype(np.float32)


def log_mel(audio, cfg):
    """Return a (time, n_mels) log-mel spectrogram."""
    n_fft, hop = cfg["n_fft"], cfg["hop_length"]
    frames = np.lib.stride_tricks.sliding_window_view(audio, n_fft)[::hop]
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    mel = power @ mel_filterbank(cfg["sample_rate"], n_fft, cfg["n_mels"]).T
    return (10.0 * np.log10(mel + 1e-10)).astype(np.float32)


def to_windows(spec, frames):
    """Stack consecutive frames: (time, n_mels) -> (windows, n_mels * frames)."""
    view = np.lib.stride_tricks.sliding_window_view(spec, frames, axis=0)  # (W, mels, frames)
    return view.transpose(0, 2, 1).reshape(view.shape[0], -1).copy()


def file_windows(path, cfg):
    return to_windows(log_mel(load_wav(path, cfg["sample_rate"]), cfg), cfg["frames"])
