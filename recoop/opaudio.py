"""ONE-PEACE audio retrieval for ReCoOP, implemented with PyTorch only.

This module executes the fixed-length audio path of one-peace.pt, excluding
image/text FFNs, decoders and masked pretraining. Its checkpoint schema matches
OFA-Sys/ONE-PEACE and the audio pipeline of mohrsalt/SELD_For_Stereo_Audio.
Sources: https://github.com/OFA-Sys/ONE-PEACE (Apache 2.0),
https://github.com/mohrsalt/SELD_For_Stereo_Audio (see repository notices).

    encoder = load_audio_model("one-peace.pt", device="cuda", dtype=torch.bfloat16)
    vectors = encoder(frames)  # N x 2400 mono, 24 kHz -> N x 1536, float32

Weights are never downloaded here. The optional low-precision path is for
throughput. Use float32 to match the precision in the authors' front end.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping
from zipfile import BadZipFile

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Architecture:
    """The defaults describe the released ONE-PEACE checkpoint."""
    width: int = 1536
    heads: int = 24
    hidden: int = 6144
    layers: int = 40
    conv: int = 512
    groups: int = 16


OFFICIAL = Architecture()
ADAPTER = "encoder_wrapper.audio_adapter."
FUSION = "encoder_wrapper.fusion_model."
FILTERS = ((10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2))
SUBSET_HASHES = "audio_sha256.json"


def audio_shapes(arch=OFFICIAL):
    """Exact keys for a tensor-only subset of the official encoder checkpoint."""
    d, h, f, c = arch.width, arch.heads, arch.hidden, arch.conv
    if d % h or d % arch.groups:
        raise ValueError("The width must be divisible by the head and position group counts")
    spec = {}

    def pair(name, width, *rest):
        spec[name + ".weight"] = (width, *rest)
        spec[name + ".bias"] = (width,)

    spec[ADAPTER + "cls_embedding"] = (1, 1, d)
    spec[ADAPTER + "cls_pos_embed"] = (1, 1, d)
    spec[ADAPTER + "rp_bucket"] = (1024, 1024)
    spec[ADAPTER + "rel_pos_table_list.0.weight"] = (1026, h)
    for j, (k, _) in enumerate(FILTERS):
        prefix = ADAPTER + f"embed_audios.0.conv_layers.{j}."
        spec[prefix + "0.weight"] = (c, c if j else 1, k)
        pair(prefix + "2.1", c)
    pair(ADAPTER + "embed_audios.2", c)
    pair(ADAPTER + "embed_audios.3", d, c)
    for j in range(1, 6):
        pair(ADAPTER + f"embed_positions.{j}.0", d, d // arch.groups, 19)
    for j in range(arch.layers):
        prefix = FUSION + f"layers.{j}."
        spec[prefix + "gamma_1"] = spec[prefix + "gamma_2"] = (d,)
        for norm in ("self_attn_layer_norm", "self_attn.ln", "final_layer_norm"):
            pair(prefix + norm, d)
        for proj in ("q_proj", "v_proj", "out_proj"):
            pair(prefix + "self_attn." + proj, d, d)
        spec[prefix + "self_attn.k_proj.weight"] = (d, d)
        spec[prefix + "audio_ffn.0.wi_0.weight"] = (f, d)
        spec[prefix + "audio_ffn.0.wi_1.weight"] = (f, d)
        pair(prefix + "audio_ffn.2", f)
        pair(prefix + "audio_ffn.3", d, f)
    pair(FUSION + "audio_layer_norm", d)
    pair("audio_proj", d, d)
    return spec


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _audio_array(path, key, shape):
    """Map a single NPY from the official FP32/LongStorage export."""
    import numpy as np

    try:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, EOFError, ValueError, TypeError, OverflowError, BadZipFile) as exc:
        raise ValueError(f"{path}: cannot read audio tensor ({exc})") from exc
    if not isinstance(arr, np.memmap):
        if hasattr(arr, "close"):
            arr.close()
        raise ValueError(f"{path}: expected a single NPY array")
    dtype = np.dtype("<i8" if key == ADAPTER + "rp_bucket" else "<f4")
    if arr.shape != shape or arr.dtype != dtype:
        raise ValueError(f"{path}: expected {shape} {dtype}, got {arr.shape} {arr.dtype}")
    if arr.offset + arr.nbytes != path.stat().st_size:
        raise ValueError(f"{path}: unexpected file length")
    return arr


def validate_audio_subset(path, arch=OFFICIAL):
    """Check every required audio tensor, returning the number verified.

    New exports include SHA-256 hashes covering the NPY headers and payloads.
    Legacy exports without that file get the same structural and numeric checks.
    The caller handles the separate checkpoint version marker.
    """
    import numpy as np

    root = Path(path)
    spec = audio_shapes(arch)
    manifest = root / SUBSET_HASHES
    hashes = None
    if manifest.exists():
        try:
            hashes = json.loads(manifest.read_bytes())
        except (OSError, ValueError) as exc:
            raise ValueError(f"{manifest}: invalid tensor digest file") from exc
        if not isinstance(hashes, dict) or hashes.keys() != spec.keys():
            raise ValueError(f"{manifest}: incomplete or unexpected tensor list")
    for key, shape in spec.items():
        file = root / (key + ".npy")
        arr = _audio_array(file, key, shape)
        try:
            if key == ADAPTER + "rp_bucket":
                limit = spec[ADAPTER + "rel_pos_table_list.0.weight"][0]
                if arr.min() < 0 or arr.max() >= limit:
                    raise ValueError(f"{file}: relative position index outside [0, {limit})")
            else:
                flat = arr.ravel(order="K")
                try:
                    for start in range(0, flat.size, 1 << 20):
                        if not np.isfinite(flat[start:start + (1 << 20)]).all():
                            raise ValueError(f"{file}: nonfinite audio weight")
                finally:
                    del flat
        finally:
            del arr  # Release each read-only mapping before opening the next tensor.
        if hashes is not None and _file_digest(file) != hashes[key]:
            raise ValueError(f"{file}: SHA-256 mismatch")
    return len(spec)


def audio_state_dict(checkpoint: Mapping, arch=OFFICIAL):
    """Select and validate the audio tensors without copying their storage."""
    state = checkpoint.get("model", checkpoint)
    selected = {}
    for name, shape in audio_shapes(arch).items():
        value = state.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError(f"{name}: expected {shape}, got {getattr(value, 'shape', None)}")
        if name.endswith("rp_bucket"):
            if value.dtype != torch.long:
                raise ValueError("rp_bucket must contain 64-bit integer indices")
        elif not value.is_floating_point():
            raise ValueError(f"{name}: expected floating-point weights")
        selected[name] = value.detach()
    return selected


def preprocess_frames(frames):
    """Normalize each 100 ms before tiling it to the hub's one-second minimum."""
    if frames.ndim != 2 or frames.shape[1] != 2400:
        raise ValueError("Expected (number_of_frames, 2400) at 24 kHz")
    return F.layer_norm(frames.float(), (2400,), eps=1e-5).repeat(1, 10)


class AudioEncoder(nn.Module):
    """Frozen audio-only inference. The public model has 74 audio tokens plus CLS."""

    def __init__(self, state_dict: Mapping, arch=OFFICIAL, *, periodic=False):
        super().__init__()
        self.arch = arch
        self.periodic = periodic
        # Keep source keys for state_dict() and avoid allocating another model.
        for key, value in audio_state_dict(state_dict, arch).items():
            module = self
            *path, leaf = key.split(".")
            for part in path:
                if not hasattr(module, part):
                    module.add_module(part, nn.Module())
                module = getattr(module, part)
            module.register_buffer(leaf, value)
        self.eval()

    @staticmethod
    def _ln(x, w):
        return F.layer_norm(x, (x.shape[-1],), w.weight, w.bias, eps=1e-5)

    @staticmethod
    def _linear(x, w):
        return F.linear(x, w.weight, getattr(w, "bias", None))

    def _tokens(self, waveforms):
        a = self.encoder_wrapper.audio_adapter
        bank = a.embed_audios
        raw = waveforms[:, None, :]
        if self.periodic:
            # ReCoOP repeats each 2400-sample input periodically. The seven
            # valid convolutions have receptive field 400 and stride 320.
            # 15 hops span exactly two repetitions, so the first 4880
            # samples cover all distinct windows (14 * 320 + 400).
            raw = raw[..., :4880]
        for j, (_, stride) in enumerate(FILTERS):
            layer = bank.get_submodule(f"0.conv_layers.{j}")
            raw = F.conv1d(raw, layer.get_submodule("0").weight, stride=stride)
            raw = self._ln(raw.transpose(1, 2), layer.get_submodule("2.1"))
            raw = F.gelu(raw).transpose(1, 2)
        tokens = self._ln(raw.transpose(1, 2), bank.get_submodule("2"))
        tokens = self._linear(tokens, bank.get_submodule("3"))
        if self.periodic:
            # Restore all tokens before the padded, position-sensitive layers.
            tokens = tokens.repeat(1, 5, 1)[:, :74]

        # Position features are derived from the projected waveform alone.
        pos = tokens
        for j in range(1, 6):
            conv = a.embed_positions.get_submodule(f"{j}.0")
            pos = F.conv1d(pos.transpose(1, 2), conv.weight, conv.bias, padding=9,
                           groups=self.arch.groups).transpose(1, 2)
            pos = F.gelu(F.layer_norm(pos, (self.arch.width,), eps=1e-5))
        cls = (a.cls_embedding + a.cls_pos_embed).expand(tokens.shape[0], -1, -1)
        return torch.cat((cls, tokens + pos), dim=1)

    def _bias(self, length):
        # The checkpoint's bucket includes three distinct CLS cases. No
        # approximation to its log-bucketing or reversal of query/key indices.
        a = self.encoder_wrapper.audio_adapter
        table = a.rel_pos_table_list.get_submodule("0").weight
        indices = a.rp_bucket[:length, :length]
        return F.embedding(indices, table).permute(2, 0, 1).contiguous()[None]

    def _block(self, x, layer, bias):
        b, t, d = x.shape
        attention = layer.self_attn
        features = self._ln(x, layer.self_attn_layer_norm)

        def split_heads(w):
            return self._linear(features, w).reshape(b, t, self.arch.heads, -1).transpose(1, 2)

        # SDPA applies 1/sqrt(head_dim) before adding the learned relative bias.
        attended = F.scaled_dot_product_attention(
            split_heads(attention.q_proj), split_heads(attention.k_proj),
            split_heads(attention.v_proj), attn_mask=bias, dropout_p=0.0)
        attended = attended.transpose(1, 2).reshape(b, t, d)
        # Magneto normalizes the attention tensor before the output projection.
        x = x + layer.gamma_1 * self._linear(self._ln(attended, attention.ln),
                                             attention.out_proj)
        features = self._ln(x, layer.final_layer_norm)
        ffn = layer.audio_ffn
        gate = F.gelu(self._linear(features, ffn.get_submodule("0.wi_0")))
        value = self._linear(features, ffn.get_submodule("0.wi_1"))
        hidden = self._ln(gate * value, ffn.get_submodule("2"))
        return x + layer.gamma_2 * self._linear(hidden, ffn.get_submodule("3"))

    @torch.inference_mode()
    def forward(self, frames):
        """Get the L2-normalized, projected retrieval vectors for mono frames."""
        ref = self.audio_proj.weight
        waveforms = preprocess_frames(frames.to(device=ref.device, dtype=torch.float32))
        x = self._tokens(waveforms.to(dtype=ref.dtype))
        relative_bias = self._bias(x.shape[1])
        backbone = self.encoder_wrapper.fusion_model
        for i in range(self.arch.layers):
            x = self._block(x, backbone.layers.get_submodule(str(i)), relative_bias)
        cls = self._ln(x[:, 0], backbone.audio_layer_norm)
        return F.normalize(self._linear(cls, self.audio_proj).float(), dim=-1)


def load_audio_model(path, device="cpu", dtype=torch.float32, *, mmap=True, arch=OFFICIAL,
                     periodic=False):
    """Load the full ZIP, its filtered tensor dictionary, or fetch_audio.py output.

    PyTorch's weights-only unpickler reads the metadata. mmap avoids a full
    15.56 GB allocation, and only the tensors needed for audio are transferred.
    For the optional .npy directory, NumPy arrays are mapped copy-on-write.
    """
    path = Path(path)
    if path.is_dir():
        import numpy as np

        checkpoint = {}
        for key in audio_shapes(arch):
            arr = np.load(path / (key + ".npy"), mmap_mode="c" if mmap else None,
                          allow_pickle=False)
            checkpoint[key] = torch.from_numpy(arr)
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    return AudioEncoder(checkpoint, arch=arch, periodic=periodic).to(device=device, dtype=dtype).eval()
