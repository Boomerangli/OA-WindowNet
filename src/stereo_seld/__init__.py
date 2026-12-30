"""Audio-only stereo sound event localization and detection."""

from .config import CHANNEL_PRESETS, load_config, resolve_experiment, seed_everything

__version__ = "0.1.0"
__all__ = ["CHANNEL_PRESETS", "load_config", "resolve_experiment", "seed_everything"]
