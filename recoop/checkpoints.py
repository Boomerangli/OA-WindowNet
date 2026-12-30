"""Verify and load the two published ReCoOP model files (PyTorch >= 2.6).

Git LFS metadata: https://github.com/mohrsalt/SELD_For_Stereo_Audio/tree/8a51fae3405e0cd41be5ea7685c5f0bf39c74f8b
  doa.pth = checkpoints_doa/OneP8_2_48_2_Best/best_model.pth
  sde.pth = checkpoints_sde/BestSdeModel/best_model.pth
The caller supplies a local directory. No weights are downloaded here.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .recmodels import build_models
else:
    from recmodels import build_models


_FILES = (
    ("doa.pth", 175607810, "ec8a9154d8487c1350c7442230b53dd442d8112d1be65ee5c101b8c1370daed4"),
    ("sde.pth", 141485782, "c6aaf4079a7b58781462a78845875ea2b5f59f6bc72f2c20f04634325221a6f8"),
)


def _verify(path, size, digest):
    actual = path.stat().st_size
    if actual != size:
        raise ValueError(f"{path}: expected {size} bytes, found {actual}")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            sha.update(block)
    if sha.hexdigest() != digest:
        raise ValueError(f"{path}: SHA256 mismatch with the published Git LFS object")


def _read_state(path):
    # The validation metrics are NumPy float64 scalars saved with NumPy 1.x.
    # NumPy 2.x moved the constructor, so bind the original pickle name.
    try:
        from numpy._core.multiarray import scalar
    except ImportError:
        from numpy.core.multiarray import scalar
    legacy = "numpy.core.multiarray.scalar"
    allowed = [scalar, np.dtype, type(np.dtype("float64"))]
    if scalar.__module__ != "numpy.core.multiarray":
        allowed.append((scalar, legacy))
    with torch.serialization.safe_globals(allowed):
        saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    state = saved["seld_model"]
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError(f"{path}: invalid seld_model state")
    return state


def load_pair(directory, device="cuda"):
    """Return the DOA and SDE models in eval mode, in that order."""
    root = Path(directory)
    for filename, size, digest in _FILES:
        _verify(root / filename, size, digest)
    models = build_models()
    for model, (filename, _, _) in zip(models, _FILES):
        model.load_state_dict(_read_state(root / filename), strict=True)
        model.eval()
    return tuple(model.to(device) for model in models)
