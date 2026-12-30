"""Locked feature layout and experiment configuration."""

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

CHANNEL_NAMES = ["L_mel", "R_mel", "M_mel", "S_mel", "I_MS", "MSC_LR", "EIG_COH"]
CHANNEL_PRESETS = {
    "lr": CHANNEL_NAMES[:2],
    "lr_ms": CHANNEL_NAMES[:4],
    "lr_ims": ["L_mel", "R_mel", "I_MS"],
    "lr_msc": ["L_mel", "R_mel", "MSC_LR"],
    "lr_eig": ["L_mel", "R_mel", "EIG_COH"],
    "lr_ims_eig": ["L_mel", "R_mel", "I_MS", "EIG_COH"],
}
EXTRA_CHANNEL_PRESETS = {
    "lr_ms_ims_eig": ["L_mel", "R_mel", "M_mel", "S_mel", "I_MS", "EIG_COH"],
}
ALL_CHANNEL_PRESETS = {**CHANNEL_PRESETS, **EXTRA_CHANNEL_PRESETS}
AUDIO = dict(sr=24000, n_samples=120000, hop_length=480, win_length=960,
             n_fft=1024, nb_mels=64, feature_frames=251, label_frames=50, nb_classes=13)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "experiments.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = DEFAULT_CONFIG_PATH if path is None else Path(path)
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if config["audio"] != AUDIO:
        raise ValueError("Experiment configuration does not match the feature layout")
    if path is None:
        if config["channel_presets"] != CHANNEL_PRESETS:
            raise ValueError("Experiment configuration does not match the feature layout")
    else:
        for preset, names in config["channel_presets"].items():
            if preset not in ALL_CHANNEL_PRESETS or names != ALL_CHANNEL_PRESETS[preset]:
                raise ValueError("Experiment configuration does not match the feature layout")
    return config


def resolve_experiment(exp_id: str, config: dict | None = None) -> dict[str, Any]:
    if config is None:
        config = load_config()
    arm = config["experiments"][exp_id]
    return dict(arm, exp_id=exp_id, channels=ALL_CHANNEL_PRESETS[arm["channel_preset"]].copy(),
                seed=config["stage1"]["seed"])


def experiment_identity(arm: dict) -> dict:
    """Include every resolved setting after overrides, with explicit optional defaults."""
    return {"eta_min": None, "grad_clip": None, "amp": None, **arm}


def config_sha256(identity: dict) -> str:
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_run_identity(meta: dict, expected: dict, context: str) -> None:
    """Require each field even if its expected value is None. Ignore runtime statistics."""
    for key, value in expected.items():
        if key not in meta:
            raise ValueError(f"{context}: missing {key}")
        if type(meta[key]) is not type(value) or meta[key] != value:
            raise ValueError(f"{context}: {key} expected {value!r}, got {meta[key]!r}")


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
