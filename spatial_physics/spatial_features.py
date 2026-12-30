"""NumPy-only left/right cues for one 5 s chunk. No fitting or file access.

Input channels are raw L/R/M/S log-Mel powers in dB, signed I_MS, MSC_LR
and EIG_COH. For one direct horizontal source, u = Y/W = sin(azimuth)
where positive is left. A common scale in the stereo matrix cancels out.
With a vertical component, u instead represents a horizontal projection.
These are regression features, not guaranteed source-specific directions.
"""
import numpy as np


_GLOBAL = (
    "u", "u_intensity", "u_side", "u_projection", "u_sd", "u_abs",
    "eig", "msc", "agreement", "power_relative", "intensity", "support",
)
_BAND = ("u", "u_intensity", "u_side", "u_sd", "msc", "power_fraction")
_PERCENTILES = (10, 25, 50, 75, 90)
_OFFSETS = (-2, -1, 1, 2)
NAMES = (
    _GLOBAL
    + tuple(f"band{b}_{name}" for b in range(4) for name in _BAND)
    + tuple(f"u_q{p}" for p in _PERCENTILES)
    + tuple(f"mass_{k/4:+.2f}" for k in range(-4, 5))
    + tuple(f"hop{k}_u" for k in range(5))
    + tuple(f"hop{k}_power_fraction" for k in range(5))
    + tuple(f"u_frame{dt:+d}" for dt in _OFFSETS)
)
DIM = len(NAMES)


def mirror(f):
    """Map [...,64] features to the swapped stereo view, without changing time."""
    f = np.asarray(f)
    if f.ndim < 1 or f.shape[-1] != DIM or f.dtype.kind != "f":
        raise ValueError("Expected floating-point features with last axis 64")
    out = f.copy()
    out[..., :4] *= -1
    out[..., 10] *= -1
    for b in range(12, 36, 6):
        out[..., b:b+3] *= -1
    out[..., 36:41] = -f[..., 36:41][..., ::-1]  # q_p(-u) = -q_(1-p)(u)
    out[..., 41:50] = f[..., 41:50][..., ::-1]
    out[..., 50:55] *= -1
    out[..., 60:64] *= -1
    return out


def _divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def _quantiles(u, weights):
    # Use midpoints at exact CDF cuts. Canonicalize by the strongest signed
    # cue to ensure identical accumulation order for mirrored input.
    u = u.reshape(*u.shape[:2], -1)
    w = weights.reshape(u.shape)
    k = np.argmax(np.abs(u) * w, axis=-1, keepdims=True)
    reverse = np.take_along_axis(u, k, axis=-1) < 0
    values = np.where(reverse, -u, u)
    order = np.argsort(values, axis=-1, kind="stable")
    cumulative = np.take_along_axis(w, order, axis=-1).cumsum(axis=-1, dtype=np.float64)
    total = cumulative[..., -1:]
    q = []
    for percentile in _PERCENTILES:
        cut = total * (percentile / 100.)
        lower = np.argmax(cumulative >= cut, axis=-1, keepdims=True)
        upper = np.argmax(cumulative > cut, axis=-1, keepdims=True)
        ix = np.take_along_axis(order, np.concatenate((lower, upper), axis=-1), axis=-1)
        q.append(np.take_along_axis(values, ix, axis=-1).mean(axis=-1, keepdims=True))
    q = np.concatenate(q, axis=-1)
    return np.where(total > 0, np.where(reverse, -q[..., ::-1], q), 0.)


def _location(u, inv, side, msc, weight):
    total = weight.sum(axis=(-2, -1))
    def avg(a):
        return _divide((weight * a).sum(axis=(-2, -1)), total)
    center = avg(u)
    sd = np.sqrt(avg(np.square(u - center[..., None, None])))
    return center, avg(inv), avg(side), sd, avg(msc), avg


def features(x):
    """Convert [N,7,251,64] to contiguous float32 [N,50,64], 1 <= N <= 32.

    Columns 0:12 describe the full band, 12:36 four 16-bin subbands, 36:41
    weighted quantiles, 41:50 a triangular direction histogram, 50:60 five
    within-frame hops and 60:64 nearby frame means. See NAMES for each column.
    The four final columns are noncausal and never cross a clip boundary.
    """
    x = np.asarray(x)
    if (x.ndim != 4 or x.shape[1:] != (7, 251, 64) or not 1 <= len(x) <= 32
            or x.dtype.kind != "f" or not np.isfinite(x).all()):
        raise ValueError("Expected raw finite float [N,7,251,64], 1 <= N <= 32")
    # The centre at 5.00 s is not a new target frame. Assign the five hops
    # at t+0,20,...,80 ms to the label covering [t,t+100 ms).
    z = x[:, :, :250].astype(np.float32, copy=False).reshape(len(x), 7, 50, 5, 64)
    lr = z[:, :2]
    peak = lr.max(axis=(1, 2, 3, 4), keepdims=True)
    # Excluding the absolute dB floor avoids turning pure silence into a peak.
    power = np.exp(np.clip(lr - peak, -100., 0.) * np.float32(np.log(10.) / 10))
    power[lr <= -100.] = 0.
    power = power.sum(axis=1)
    i = np.clip(z[:, 4], -1., 1.)
    msc = np.clip(z[:, 5], 0., 1.)
    eig = np.clip(z[:, 6], 0., 1.)

    # For one real direct component, I = 2u/(1+u^2). The rationalized
    # inverse stays well conditioned around zero. The second cue uses the
    # dB difference to recover |S/M|, with its sign supplied by I.
    inv = i / (1 + np.sqrt(np.maximum(0., 1 - i*i)))
    ratio = np.exp(np.clip(z[:, 3] - z[:, 2], -80., 80.) * np.float32(np.log(10.) / 20))
    side = np.sign(i) * np.minimum(1., ratio)
    # Re(M S*) / P_M = I (1 + P_S/P_M) / 2, clipped to physical bounds.
    projection = np.clip(0.5 * i * (1 + np.square(ratio)), -1., 1.)
    agreement = np.exp(-3 * np.abs(inv - side)) / np.maximum(1., ratio)
    u = inv + (side - inv) * (0.5 * agreement)
    # Square-root power limits domination by narrow spectral peaks. Keep
    # weak support at extreme azimuths where one channel nearly vanishes.
    weight = np.sqrt(power) * (0.20 + 0.35 * msc + 0.45 * eig) * (0.25 + 0.75 * agreement)
    energy = power.sum(axis=(-2, -1))
    total = weight.sum(axis=(-2, -1))
    center, from_i, from_side, sd, coh, avg = _location(u, inv, side, msc, weight)
    support = _divide(total**2, np.square(weight).sum(axis=(-2, -1)) * 320.)
    out = np.empty((len(x), 50, DIM), np.float32)
    out[..., :12] = np.stack((center, from_i, from_side, avg(projection), sd,
                              avg(np.abs(u)), avg(eig), coh, avg(agreement),
                              _divide(energy, energy.max(axis=1, keepdims=True)),
                              avg(i), np.minimum(support, 1.)), axis=-1)
    for b in range(4):
        band = slice(b*16, (b+1)*16)
        cues = _location(*(a[..., band] for a in (u, inv, side, msc, weight)))
        mass = _divide(power[..., band].sum(axis=(-2, -1)), energy)
        out[..., 12+6*b:18+6*b] = np.stack((*cues[:5], mass), axis=-1)
    out[..., 36:41] = _quantiles(u, weight)
    for j in range(9):
        out[..., 41+j] = avg(np.maximum(0., 1 - np.abs(4*u - (j-4))))
    out[..., 50:55] = _divide((weight * u).sum(axis=-1), weight.sum(axis=-1))
    out[..., 55:60] = _divide(power.sum(axis=-1), energy[..., None])
    for j, dt in enumerate(_OFFSETS):
        out[..., 60+j] = center[:, np.clip(np.arange(50) + dt, 0, 49)]
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite spatial feature")
    return out
