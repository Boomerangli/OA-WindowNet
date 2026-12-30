"""Small CPU checks of the audio encoder. Run from the repository root."""

import math
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from recoop.opaudio import (
        ADAPTER, FUSION, Architecture, AudioEncoder, audio_shapes, audio_state_dict,
        load_audio_model, preprocess_frames,
    )


ARCH = Architecture(width=16, heads=4, hidden=32, layers=2, conv=12, groups=4)


def fixture():
    g = torch.Generator().manual_seed(2025)
    state = {}
    for key, shape in audio_shapes(ARCH).items():
        if key.endswith("rp_bucket"):
            p = torch.arange(1024)
            # Only the upper-left 75 x 75 are used. At that distance, the
            # released model uses linear offsets and three dedicated CLS IDs.
            idx = (511 + p[:, None] - p[None, :]).clamp(0, 1022)
            idx[0, :] = 1023
            idx[:, 0] = 1024
            idx[0, 0] = 1025
            state[key] = idx
        elif len(shape) == 1 and not key.endswith("bias"):
            state[key] = torch.ones(shape)
        else:
            state[key] = torch.randn(shape, generator=g) * 0.16
    # Extra tensors should never be retained.
    state[FUSION + "layers.0.text_ffn.0.wi_0.weight"] = torch.empty(1)
    state[ADAPTER + "mask_embedding"] = torch.empty(1)
    return state


def explicit_block(x, state, j, bias):
    """Reference attention computed in time-major order with explicit softmax."""
    prefix = FUSION + f"layers.{j}."

    def norm(v, key):
        return F.layer_norm(v, (v.shape[-1],), state[prefix + key + ".weight"],
                            state[prefix + key + ".bias"])

    def dense(v, key):
        y = v @ state[prefix + key + ".weight"].T
        return y + state.get(prefix + key + ".bias", 0)

    t, b, d = x.shape
    h = ARCH.heads
    v = norm(x, "self_attn_layer_norm")
    q, k, v = [dense(v, "self_attn." + name + "_proj").reshape(t, b * h, -1).transpose(0, 1)
               for name in "qkv"]
    scores = torch.bmm(q / math.sqrt(d // h), k.transpose(1, 2))
    probs = torch.softmax(scores + bias.repeat(b, 1, 1), dim=-1)
    mix = torch.bmm(probs, v).transpose(0, 1).reshape(t, b, d)
    x = x + dense(norm(mix, "self_attn.ln"), "self_attn.out_proj") * state[prefix + "gamma_1"]
    v = norm(x, "final_layer_norm")
    ffn = dense(v, "audio_ffn.0.wi_1") * F.gelu(dense(v, "audio_ffn.0.wi_0"))
    return x + dense(norm(ffn, "audio_ffn.2"), "audio_ffn.3") * state[prefix + "gamma_2"]


class TestAudioRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = fixture()
        cls.m = AudioEncoder(cls.state, ARCH)
        cls.x = torch.randn(3, 2400, generator=torch.Generator().manual_seed(7))
        cls.x[1].zero_()

    def test_released_shape_contract(self):
        spec = audio_shapes()
        self.assertEqual(len(spec), 883)
        self.assertEqual(sum(math.prod(v) for k, v in spec.items() if not k.endswith("rp_bucket")),
                         1532581424)
        tensors = {k: torch.empty(v, dtype=torch.long if k.endswith("rp_bucket") else torch.float,
                                  device="meta") for k, v in spec.items()}
        y = AudioEncoder(tensors)(torch.empty(2, 2400, device="meta"))
        self.assertEqual(y.shape, (2, 1536))

    def test_per_frame_normalization(self):
        expected = torch.stack([F.layer_norm(row, (2400,)).repeat(10) for row in self.x])
        torch.testing.assert_close(preprocess_frames(self.x), expected)
        with self.assertRaises(ValueError):
            self.m(self.x[:, :-1])

    def test_explicit_attention_and_retrieval(self):
        tok = self.m._tokens(preprocess_frames(self.x))
        self.assertEqual(tok.shape, (3, 75, ARCH.width))
        idx = self.state[ADAPTER + "rp_bucket"][:75, :75]
        table = self.state[ADAPTER + "rel_pos_table_list.0.weight"]
        bias = table[idx].permute(2, 0, 1)
        torch.testing.assert_close(self.m._bias(75)[0], bias)
        x = tok.transpose(0, 1)
        for j in range(ARCH.layers):
            x = explicit_block(x, self.state, j, bias)
        cls = F.layer_norm(x[0], (ARCH.width,), self.state[FUSION + "audio_layer_norm.weight"],
                           self.state[FUSION + "audio_layer_norm.bias"])
        p = cls @ self.state["audio_proj.weight"].T + self.state["audio_proj.bias"]
        y = self.m(self.x)
        self.assertFalse(y.requires_grad)
        torch.testing.assert_close(y, p / p.norm(dim=-1, keepdim=True), atol=3e-6, rtol=2e-5)
        torch.testing.assert_close(y.norm(dim=-1), torch.ones(3))

    def test_periodic_convolution(self):
        shortcut = AudioEncoder(self.state, ARCH, periodic=True)
        inp = preprocess_frames(self.x)
        torch.testing.assert_close(shortcut._tokens(inp), self.m._tokens(inp),
                                   atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(shortcut(self.x), self.m(self.x), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(self.m(self.x), torch.cat([self.m(row[None]) for row in self.x]),
                                   atol=2e-5, rtol=2e-5)

    def test_checkpoint_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.pt"
            torch.save(dict(model=self.state, cfg={"unused": 1}), path)
            net = load_audio_model(path, arch=ARCH)
            self.assertEqual(set(net.state_dict()), set(audio_shapes(ARCH)))
            torch.testing.assert_close(net(self.x), self.m(self.x))
            del net
        bad = self.state.copy()
        del bad["audio_proj.bias"]
        with self.assertRaisesRegex(ValueError, "audio_proj.bias"):
            audio_state_dict(bad, ARCH)

    def test_per_tensor_npys(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            for key, tensor in self.state.items():
                np.save(Path(tmp) / (key + ".npy"), tensor.numpy(), allow_pickle=False)
            net = load_audio_model(tmp, periodic=True, arch=ARCH)
            torch.testing.assert_close(net(self.x), self.m(self.x), atol=2e-5, rtol=2e-5)
            del net


if __name__ == "__main__":
    unittest.main()
