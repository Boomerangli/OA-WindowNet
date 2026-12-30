"""Class-specific angular-window probabilities for a frozen ReCoOP frontend.

fit() receives ONLY training-room arrays selected by the caller. No file or
metadata lookup is used. predict() takes the returned plain tensor dictionary.
Scores are P(event) * P(any reference within 20 degrees | event), on the
37 centres -90, -85, ..., 90 degrees. They are not a softmax distribution.
"""
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


GRID = tuple(range(-90, 91, 5))
TRAIN_BATCH = 96
PRED_BATCH = 48
SPLICE_PROB = .35
CLASS_FRACTION = .25


def _validate(x, emb, y=None):
    n = len(x)
    pairs = [(x, (n, 7, 251, 64)), (emb, (n, 50, 1536))]
    if y is not None:
        pairs.append((y, (n, 50, 6, 4, 13)))
    for data, shape in pairs:
        if not isinstance(data, np.ndarray) or data.shape != shape or data.dtype.kind != 'f':
            raise ValueError(f'Expected NumPy floating point input {shape}')
    if y is not None and n == 0:
        raise ValueError('Empty training fold')


def _tensor(array, device, dtype=torch.float32):
    block = np.asarray(array)
    if not np.isfinite(block).all():
        raise ValueError('Nonfinite input block')
    if not block.flags.writeable or not block.flags.c_contiguous:
        block = block.copy(order='C')
    return torch.from_numpy(block).to(device=device, dtype=dtype)


def _target(y):
    """Union over all active ADPIT slots, including same-class overlaps."""
    on = y[:, :, :, 0] > .5
    # With front/back folding, atan2(y, |x|) yields the folded azimuth.
    degrees = torch.rad2deg(torch.atan2(y[:, :, :, 2], y[:, :, :, 1].abs()))
    grid = torch.arange(-90, 91, 5, device=y.device)
    # Accommodate float32 cos/sin conversion at the inclusive 20-degree boundary.
    near = (degrees.unsqueeze(-1) - grid).abs() <= 20.0001
    return (near & on.unsqueeze(-1)).any(dim=2)


def _mirror(x):
    out = x.clone()
    out[:, 0], out[:, 1] = x[:, 1], x[:, 0]
    out[:, 4].neg_()
    return out


class _Temporal(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout(.12),
            nn.Conv1d(width, width, 1))

    def forward(self, x):
        return x + self.net(x)


class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('supported', torch.ones(13, dtype=torch.bool))
        self.register_buffer('centres', torch.deg2rad(torch.arange(-90., 91., 5.)).sin())
        # Each output retains all 64 frequency locations. Only time is pooled.
        self.map = nn.Sequential(
            nn.Conv2d(8, 32, (5, 3), stride=(5, 1), padding=(0, 1), bias=False),
            nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=(1, 2), dilation=(1, 2), bias=False),
            nn.BatchNorm2d(32), nn.SiLU())
        self.mask = nn.Conv2d(32, 13, 1)
        self.local_event = nn.Linear(32, 1)
        self.semantic = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, 96),
                                      nn.SiLU(), nn.Dropout(.20))
        self.event = nn.Sequential(nn.Conv1d(224, 160, 1), _Temporal(160, 1),
                                   _Temporal(160, 3), _Temporal(160, 6), nn.Conv1d(160, 13, 1))
        self.slot = nn.Linear(32 + len(GRID), 64)
        self.class_embedding = nn.Parameter(.02 * torch.randn(1, 1, 13, 64))
        self.direction = nn.Sequential(_Temporal(64, 1), _Temporal(64, 3),
                                       nn.Conv1d(64, len(GRID), 1))

    def forward(self, x, emb):
        b = len(x)
        # Five 20 ms hops per label, dropping only the extra centre at 5 s.
        raw = x[:, :, :250]
        power = ((raw[:, :4] + 40.) / 24.).clamp(-3., 4.)
        i = raw[:, 4].clamp(-1., 1.)
        u = i / (1. + torch.sqrt((1. - i.square()).clamp_min(0.)))
        inputs = torch.cat((power, raw[:, 4:7], u[:, None]), dim=1)
        z = self.map(inputs)
        # Class-specific, same-frame attention over individual frequency bins.
        masks = self.mask(z).permute(0, 2, 1, 3).reshape(-1, 13, 64).softmax(-1)
        values = z.permute(0, 2, 3, 1).reshape(-1, 64, 32)
        slots = torch.bmm(masks, values).reshape(b, 50, 13, 32)

        # Preserve distinct peaks via a soft histogram in horizontal projection
        # space. The projection is only a cue in reverberant/elevated scenes.
        conf = .25 + .375 * (raw[:, 5] + raw[:, 6]).clamp(0., 2.)
        weight = conf.reshape(b, 50, 5, 64)
        u = (u.reshape(b, 50, 5, 64) * weight).sum(2) / weight.sum(2)
        basis = (1 - 3. * (u.reshape(-1, 64, 1) - self.centres).abs()).relu()
        vote = torch.bmm(masks, basis).reshape(b, 50, 13, len(GRID))
        q = self.slot(torch.cat((slots, vote), dim=-1)) + self.class_embedding
        q = q.permute(0, 2, 3, 1).reshape(b * 13, 64, 50)
        angles = self.direction(q).reshape(b, 13, len(GRID), 50).permute(0, 3, 1, 2)
        # No semantic features feed the angular branch.
        coarse = F.avg_pool2d(z, (1, 16)).permute(0, 2, 1, 3).reshape(b, 50, 128)
        event_input = torch.cat((coarse, self.semantic(emb.float())), -1)
        activity = self.event(event_input.transpose(1, 2)).transpose(1, 2)
        activity = activity + self.local_event(slots).squeeze(-1)
        return activity.float(), angles.float()


def _sampling(presence):
    # Draw uniformly over nonempty classes, then over clips containing that
    # class. A uniform component preserves silent and polyphonic backgrounds.
    presence = presence.double()
    counts = presence.sum(0)
    if not (counts > 0).any():
        raise ValueError('No active training labels')
    mix = (presence / counts.clamp_min(1.)).sum(1)
    return mix / mix.sum()


def _epoch(distribution, rng):
    n = len(distribution)
    n_class = round(n * CLASS_FRACTION)
    special = torch.multinomial(distribution, n_class, replacement=True,
                                generator=rng) if n_class else torch.empty(0, dtype=torch.long)
    normal = torch.randperm(n, generator=rng)[:n-n_class]
    ids = torch.cat((special, normal))[torch.randperm(n, generator=rng)]
    # Inverse inclusion weights recover the original clip distribution in
    # expectation; the activity loss separately corrects positive weighting.
    importance = 1. / ((n - n_class) / n + n_class * distribution[ids])
    return ids, importance.float()


def _augment(x, e, target, sample_weight, rng):
    # Batch tensors are private index_select results, never mutable source views.
    n = len(x)
    flips = torch.rand(n, generator=rng).to(x.device) < .5
    x = torch.where(flips[:, None, None, None], _mirror(x), x)
    target = torch.where(flips[:, None, None, None], target.flip(-1), target)
    weights = sample_weight[:, None].expand(-1, 50).clone()
    # Align all modalities at 100 ms boundaries. Never splice outside the
    # supplied training fold. Ignore both labels touching the artificial seam.
    if n > 1 and torch.rand((), generator=rng).item() < SPLICE_PROB:
        cut = int(torch.randint(10, 41, (), generator=rng))
        for array, dim, frame in ((x, 2, cut*5), (e, 1, cut), (target, 1, cut), (weights, 1, cut)):
            tail = array.narrow(dim, frame, array.size(dim) - frame)
            tail.copy_(tail.roll(1, dims=0))
        weights[:, cut-1:cut+1] = 0.
    return x, e, target, weights


def _loss(event, location, target, frame_weight, positive_weight, supported):
    on = target.any(-1).float()
    # The loss sees a shifted logit; sigmoid(event) estimates the unweighted
    # probability at the population optimum of weighted cross entropy.
    hit = F.binary_cross_entropy_with_logits(
        event + positive_weight.log(), on, pos_weight=positive_weight, reduction='none')
    w = frame_weight[..., None] * supported.float()
    event_loss = (hit * w).sum() / (w * (1 + on * (positive_weight - 1))).sum().clamp_min(1.)
    angular = F.binary_cross_entropy_with_logits(location, target.float(), reduction='none').mean(-1)
    loc_weight = w * on * positive_weight.sqrt()
    return event_loss + (angular * loc_weight).sum() / loc_weight.sum().clamp_min(1.)


def _stage(x, emb, y, device):
    # At N=5051 the full FP32 features, FP16 tokens and Boolean windows
    # together need about 3 GiB. Transfer once, not on every training epoch.
    n = len(x)
    z = torch.empty((n, 7, 251, 64), device=device)
    e = torch.empty((n, 50, 1536), dtype=torch.float16, device=device)
    t = torch.empty((n, 50, 13, len(GRID)), dtype=torch.bool, device=device)
    for i in range(0, n, TRAIN_BATCH):
        sl = slice(i, i + TRAIN_BATCH)
        z[sl] = _tensor(x[sl], device)
        e[sl] = _tensor(emb[sl], device, torch.float16)
        t[sl] = _target(_tensor(y[sl], device))
    return z, e, t


def _amp_dtype(device):
    if device.type != 'cuda':
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def fit(x, emb, y, device='cuda', seed=202503, epochs=20):
    """Fit on the supplied fold only; return a CPU state_dict of tensors."""
    _validate(x, emb, y)
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError('epochs must be positive')
    d = torch.device(device)
    dtype = _amp_dtype(d)
    devices = [d.index if d.index is not None else torch.cuda.current_device()] if d.type == 'cuda' else []
    rng = torch.Generator(device='cpu').manual_seed(seed)
    z, e, t = _stage(x, emb, y, d)
    active = t.any(-1)
    distribution = _sampling(active.any(1).cpu())
    count = active.sum(dim=(0, 1)).float()
    pos = ((len(z)*50 - count) / count.clamp_min(1)).sqrt().clamp(1., 12.)
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(d):
                torch.cuda.manual_seed(seed)
        net = _Head().to(d).train()
        net.supported.copy_(count > 0)
        opt = torch.optim.AdamW(net.parameters(), lr=.0018, weight_decay=.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00015)
        scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
        started = time.monotonic()
        for epoch in range(epochs):
            order, importance = _epoch(distribution, rng)
            order, importance = order.to(d), importance.to(d)
            losses = []
            for start in range(0, len(order), TRAIN_BATCH):
                ix = order[start:start+TRAIN_BATCH]
                batch = _augment(z.index_select(0, ix), e.index_select(0, ix), t.index_select(0, ix),
                                 importance[start:start+len(ix)], rng)
                inputs, tokens, target, w = batch
                opt.zero_grad(set_to_none=True)
                with torch.autocast(d.type, dtype=dtype, enabled=dtype != torch.float32):
                    event, location = net(inputs, tokens)
                loss = _loss(event, location, target, w, pos, net.supported)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
                scaler.step(opt)
                scaler.update()
                losses.append(loss.detach())
            schedule.step()
            avg = float(torch.stack(losses).mean())
            if not math.isfinite(avg):
                raise FloatingPointError('Nonfinite angular-window training loss')
            if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
                print('sector', epoch+1, 'loss', round(avg, 5),
                      'elapsed', round(time.monotonic()-started, 1), flush=True)
        return {k: value.detach().cpu().clone() for k, value in net.state_dict().items()}


@torch.inference_mode()
def predict(model, x, emb, device='cuda'):
    """Return float32 [N,50,13,37] scores. Inference is per clip and mirror averaged."""
    _validate(x, emb)
    d = torch.device(device)
    with torch.random.fork_rng(devices=[]):
        net = _Head()
    net.load_state_dict(model, strict=True)
    net.to(d).eval()
    result = np.empty((len(x), 50, 13, len(GRID)), np.float32)
    for i in range(0, len(x), PRED_BATCH):
        sl = slice(i, i + PRED_BATCH)
        v, e = _tensor(x[sl], d), _tensor(emb[sl], d)
        # Run the final probability path in FP32 to avoid quantized ranking ties.
        active, sector = net(torch.cat((v, _mirror(v))), torch.cat((e, e)))
        prob = active.sigmoid().unsqueeze(-1) * sector.sigmoid()
        a, b = prob.chunk(2)
        out = 0.5 * (a + b.flip(-1)) * net.supported[None, None, :, None]
        result[sl] = out.cpu().numpy()
        if not np.isfinite(result[sl]).all():
            raise FloatingPointError('Nonfinite angular-window score')
    return result
