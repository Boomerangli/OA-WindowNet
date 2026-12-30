"""CPU implementation of the ReCoOP stereo front end for 5 s at 24 kHz.

Reference: Banerjee, Nagisetty & Teo, DCASE Workshop 2025, pp. 190–194.
https://github.com/mohrsalt/SELD_For_Stereo_Audio/blob/main/feature.py
See also stft.py, extract_features.py and data_generator.py in that repository.
The root LICENSE there is MIT (Copyright (c) Facebook, Inc. and its affiliates).
See LICENSE-ReCoOP.txt. This file neither loads nor bundles ONE-PEACE.
"""
from functools import lru_cache

import librosa
import numpy as np
import torch


@lru_cache(maxsize=1)
def _constants():
    # The upstream window is scipy/librosa float64. Mel weights originate in float32.
    win = librosa.filters.get_window("hann", 960, fftbins=True)
    mel = librosa.filters.mel(sr=24000, n_fft=960, n_mels=64, fmin=20, fmax=12000)
    matrix = torch.from_numpy(mel.T.copy())
    return torch.from_numpy(win), matrix, matrix.to(torch.complex128)


def _wave(audio):
    wave = np.asarray(audio)
    if wave.shape != (2, 120000) or wave.dtype != np.float32:
        raise ValueError("Expected float32 stereo (2, 120000) at 24000 Hz")
    if not np.isfinite(wave).all():
        raise ValueError("Nonfinite samples")
    return wave


def mono_segments(audio):
    """Return 50 non-overlapping mono windows for a separate semantic encoder."""
    return _wave(audio).mean(axis=0).reshape(50, 2400)


@torch.no_grad()
def extract_spatial(audio):
    """Return unstandardized [L dB, R dB, ILD, sin IPD, cos IPD, GCC] as (6,251,64).

    The last axis is delay -32,...,31 for GCC and Mel band for the other inputs.
    The reference uses a raw power ratio for ILD, with no log, clipping or z-score.
    In particular a silent right channel can yield very large ratios.
    """
    wave = np.require(_wave(audio), requirements=["C", "W"])
    window, mel, cmel = _constants()
    spectra = torch.stft(torch.from_numpy(wave), n_fft=960, hop_length=480,
                         win_length=960, window=window, center=True, pad_mode="reflect",
                         normalized=False, onesided=True, return_complex=True).transpose(1, 2)
    result = torch.empty((6, 251, 64), dtype=torch.float32, device="cpu")
    power = (spectra.real.square() + spectra.imag.square()).float() @ mel
    result[:2] = 10 * torch.log10(power.clamp_min(1e-10))
    result[2] = power[0] / (power[1] + 1e-20)
    # Take the phase *after* projection of the complex spectrum onto each band.
    angle = torch.angle(spectra @ cmel)
    difference = angle[0] - angle[1]
    result[3], result[4] = difference.sin(), difference.cos()
    # Preserve angle(0) = 0 as in the upstream extractor, including for silence.
    cross_phase = torch.angle(spectra[0] * spectra[1].conj())
    corr = torch.fft.irfft(torch.exp(1j * cross_phase), n=960, dim=-1)
    result[5, :, :32] = corr[:, -32:]
    result[5, :, 32:] = corr[:, :32]
    return result.numpy()
