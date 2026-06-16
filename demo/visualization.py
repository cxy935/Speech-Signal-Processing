"""Visualization helpers for waveform and spectrogram comparison."""

from __future__ import annotations

import io

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 256


def plot_waveforms(
    noisy: np.ndarray,
    enhanced: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    clean: np.ndarray | None = None,
) -> plt.Figure:
    if clean is not None:
        fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
        labels = ["Noisy", "Enhanced", "Clean Reference"]
        signals = [noisy, enhanced, clean]
    else:
        fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
        labels = ["Noisy", "Enhanced"]
        signals = [noisy, enhanced]

    time_axis = np.arange(len(noisy)) / sample_rate
    for ax, signal, label in zip(axes, signals, labels):
        plot_len = min(len(signal), len(noisy))
        ax.plot(time_axis[:plot_len], signal[:plot_len], linewidth=0.8, color="#2563eb")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Waveform Comparison", fontsize=14)
    fig.tight_layout()
    return fig


def plot_spectrograms(
    noisy: np.ndarray,
    enhanced: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    clean: np.ndarray | None = None,
) -> plt.Figure:
    if clean is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        titles = ["Noisy Spectrogram", "Enhanced Spectrogram", "Clean Spectrogram"]
        signals = [noisy, enhanced, clean]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        titles = ["Noisy Spectrogram", "Enhanced Spectrogram"]
        signals = [noisy, enhanced]

    for ax, signal, title in zip(axes, signals, titles):
        spec = np.abs(
            librosa.stft(signal, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT)
        )
        spec_db = librosa.amplitude_to_db(spec, ref=np.max)
        img = librosa.display.specshow(
            spec_db,
            sr=sample_rate,
            hop_length=HOP_LENGTH,
            x_axis="time",
            y_axis="hz",
            ax=ax,
            cmap="magma",
        )
        ax.set_title(title)
        fig.colorbar(img, ax=ax, format="%+2.0f dB", fraction=0.046)

    fig.tight_layout()
    return fig


def figure_to_bytes(fig: plt.Figure, dpi: int = 120) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()
