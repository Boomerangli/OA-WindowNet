"""ReCoOP audio models for DCASE 2025 Task 3, using only PyTorch.

Source: https://github.com/mohrsalt/SELD_For_Stereo_Audio/tree/8a51fae3405e0cd41be5ea7685c5f0bf39c74f8b
The upstream MIT license is included as LICENSE. No weights are bundled.
The external ONE-PEACE network must provide one 1,536-D vector per 100 ms.
"""

import torch

from .model import SED_DOA, SED_SDE

__all__ = ["build_models", "fuse"]


def build_models():
    """Construct (doa, sde) on CPU. Load each checkpoint's 'seld_model' strictly.

    Use model.eval() before inference. For 5 s clips, the models take
    x[B,6,251,64]. The DOA branch additionally takes semantic features
    [B,50,1536] or [B,1,50,1536].
    """
    return SED_DOA(in_channel=6, in_dim=64), SED_SDE(in_channel=6, in_dim=64)


def fuse(doa: torch.Tensor, sde: torch.Tensor) -> torch.Tensor:
    """Fuse original outputs into four class-major slices (probability, x, y, metres).

    Each slice covers the same 13 classes. The original single-track decoder
    uses probability > 0.5 and the angle atan2(y, x) in degrees.
    """
    if doa.ndim != 3 or doa.shape[-1] != 39 or sde.shape != (*doa.shape[:2], 52):
        raise ValueError("Expected DOA [B,T,39] and SDE [B,T,52]")
    probability = 0.5 * (doa[..., :13] + sde[..., :13])
    return torch.cat((probability, doa[..., 13:39], sde[..., 39:52]), dim=-1)
