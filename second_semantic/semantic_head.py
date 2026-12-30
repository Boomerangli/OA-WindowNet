"""Framewise sound-event detection on frozen ONE-PEACE embeddings.

fit(x, y, device='cuda', seed=123, epochs=20) returns a CPU tensor dictionary.
predict(model, x, device='cuda') returns float32 NumPy probabilities [N,50,13].
Supply only the training partition to fit, and refit for every validation split.
No file, label lookup, model download, sample ID or validation metric is used.

This model handles concurrent classes but predicts no event count or location.
Neighbourhoods and the bidirectional GRU stay within a single five-second clip.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


FRAMES, INPUTS, CLASSES = 50, 1536, 13
BATCH = 96


def _check_x(x):
    if not isinstance(x, np.ndarray) or x.ndim != 3 or x.shape[1:] != (FRAMES, INPUTS):
        raise ValueError("x must be a NumPy array of shape [clips, 50, 1536]")
    if x.dtype.kind != "f":
        raise ValueError("x must contain floating-point embeddings")


def _moments(x, y):
    """Training-only moments, with bounded working memory for memory-mapped arrays."""
    count = len(x) * FRAMES
    sums = np.zeros(INPUTS, np.float64)
    squares = np.zeros(INPUTS, np.float64)
    for i in range(0, len(x), BATCH):
        block = np.asarray(x[i:i + BATCH], dtype=np.float32)
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite training embedding")
        sums += block.sum(axis=(0, 1), dtype=np.float64)
        squares += np.einsum("btf,btf->f", block, block, dtype=np.float64)
    mean = sums / count
    std = np.sqrt(np.maximum(0.0, squares / count - mean**2))
    inv_std = 1.0 / np.maximum(std, max(1e-6, 0.03 * float(std.mean())))
    positive = y.sum(axis=(0, 1), dtype=np.int64)
    # Smoothed frequency initializes the event bias. With no variation in a
    # training class, do not extrapolate a classifier from the other classes.
    prior = (positive + 0.5) / (count + 1.0)
    log_odds = np.log(prior) - np.log1p(-prior)
    weight = np.clip(np.exp(-0.25 * log_odds), 1.0, 4.0)
    return dict(
        mean=torch.tensor(mean, dtype=torch.float32),
        inv_std=torch.tensor(inv_std, dtype=torch.float32),
        prior_logit=torch.tensor(log_odds, dtype=torch.float32),
        positive_weight=torch.tensor(weight, dtype=torch.float32),
        supported=torch.tensor((positive > 0) & (positive < count), dtype=torch.bool),
    )


def _time_mask(x):
    # A single span of 1-3 frames on 35% of clips, roughly 1.4% of all frames.
    b, t, _ = x.shape
    width = torch.randint(1, 4, (b, 1), device=x.device)
    start = (torch.rand(b, 1, device=x.device) * (t + 1 - width)).long()
    selected = torch.rand(b, 1, device=x.device) < 0.35
    pos = torch.arange(t, device=x.device)[None]
    mask = selected & (pos >= start) & (pos < start + width)
    return x.masked_fill(mask[..., None], 0.0)


class _Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(INPUTS))
        self.register_buffer("inv_std", torch.ones(INPUTS))
        self.register_buffer("prior_logit", torch.zeros(CLASSES))
        self.register_buffer("positive_weight", torch.ones(CLASSES))
        self.register_buffer("supported", torch.ones(CLASSES, dtype=torch.bool))
        self.project = nn.Sequential(nn.Linear(INPUTS, 128), nn.LayerNorm(128),
                                     nn.GELU(), nn.Dropout(0.20))
        self.conv = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.local = nn.Sequential(nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.15))
        self.gru = nn.GRU(128, 96, batch_first=True, bidirectional=True)
        self.readout = nn.Sequential(nn.Dropout(0.20), nn.Linear(192, CLASSES))

    def forward(self, x):
        x = ((x - self.mean) * self.inv_std).clamp(-8.0, 8.0)
        if self.training:
            x = _time_mask(x)
        z = self.project(x)
        local = self.conv(z.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(z + self.local(local))
        logits = self.readout(h) + self.prior_logit
        return torch.where(self.supported, logits, self.prior_logit)


def _objective(logits, y, positive_weight):
    """Weighted BCE with the population log-odds shift removed.

    For conditional positive probability p and weight w, weighted BCE has
    optimum logit(p)+log(w). Applying this offset inside the loss leaves the
    unshifted logit targeting logit(p). Actual finite-sample calibration is
    empirical and must be checked using out-of-fold predictions.
    """
    return F.binary_cross_entropy_with_logits(
        logits + positive_weight.log(), y, pos_weight=positive_weight)


def _batch(x, idx, device):
    # Copy only this batch, even if the backing array is read-only or strided.
    data = np.array(x[idx], dtype=np.float32, order="C", copy=True)
    return torch.from_numpy(data).to(device)


def fit(x, y, device="cuda", seed=123, epochs=20):
    """Train without early stopping. Return a checkpoint safe for weights_only=True."""
    _check_x(x)
    if not len(x):
        raise ValueError("Empty training set")
    if not isinstance(y, np.ndarray) or y.shape != (len(x), FRAMES, CLASSES) or y.dtype != np.bool_:
        raise ValueError("y must be a boolean NumPy array of shape [clips, 50, 13]")
    if not isinstance(epochs, (int, np.integer)) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    stats = _moments(x, y)
    dev = torch.device(device)
    devices = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(int(seed))
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(int(seed))
        model = _Detector()
        for name, tensor in stats.items():
            getattr(model, name).copy_(tensor)
        model.to(dev).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=2e-5)
        for _ in range(int(epochs)):
            order = rng.permutation(len(x))
            losses = []
            for start in range(0, len(order), BATCH):
                ids = order[start:start+BATCH]
                inputs = _batch(x, ids, dev)
                labels = _batch(y, ids, dev)
                opt.zero_grad(set_to_none=True)
                loss = _objective(model(inputs), labels, model.positive_weight)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                losses.append(torch.stack((loss.detach(), norm.detach())))
                opt.step()
            if not torch.isfinite(torch.stack(losses)).all():
                raise FloatingPointError("Nonfinite loss or gradient in the semantic detector")
            schedule.step()
        return {k: v.detach().to("cpu", copy=True).contiguous() for k, v in model.state_dict().items()}


@torch.inference_mode()
def predict(model, x, device="cuda"):
    """Predict independent class probabilities for each frame of each clip."""
    _check_x(x)
    if not isinstance(model, dict) or not all(
            isinstance(k, str) and torch.is_tensor(v) for k, v in model.items()):
        raise ValueError("Expected a pure tensor state dictionary")
    dev = torch.device(device)
    with torch.random.fork_rng(devices=[]):
        detector = _Detector()
    detector.load_state_dict(model, strict=True)
    detector.to(dev).eval()
    out = np.empty((len(x), FRAMES, CLASSES), dtype=np.float32)
    for start in range(0, len(x), BATCH):
        sl = slice(start, start+BATCH)
        if not np.isfinite(x[sl]).all():
            raise ValueError("Nonfinite inference embedding")
        out[sl] = torch.sigmoid(detector(_batch(x, sl, dev))).cpu().numpy()
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite event probability")
    return out
