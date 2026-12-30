"""Training-only, label-blind stereo mixture stress test.

Each fold-3 clip is used as the primary exactly once. Pair it with another
complete 5 s scene from the same site and room but a different source mix.
Use integer positions in the supplied clip list, never a file or label.
Both original timelines start at t=0. When scoring, preserve every event and
use disjoint source IDs for the two original scenes (including coincident
events of the same class). Nothing here moves an angle, distance or timestamp.

This adds already recorded reverberant scenes, not a new impulse-response
simulation. Each component keeps its own recorded sound field. The common
equalizer has zero group delay. Different source gains can change audibility.
The synthesized scenes are a training-data diagnostic, not independent rooms.
"""

import operator

import numpy as np


VERSION = "room-pair-v1"
SHAPE = (2, 120000)
SECONDARY_DB = -3.0
PEAK_LIMIT = 0.98
TONE_DB = 1.0


def _identifier(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, int, np.integer)):
        raise ValueError("Expected a nonempty string or integer group identifier")
    text = str(value).strip()
    if not text:
        raise ValueError("Empty group identifier")
    return text


def _partners(groups, rng):
    """Return aligned primary and secondary indices for one room."""
    if len(groups) < 2:
        raise ValueError("Each room needs two or more different recording clusters")
    chunks = [np.asarray(groups[k], dtype=np.int64) for k in sorted(groups)]
    n = sum(map(len, chunks))
    largest = int(np.argmax([len(c) for c in chunks]))
    longest = len(chunks[largest])
    if 2 * longest > n:
        # A bijection is impossible. Every large-cluster clip must draw from
        # the smaller pool. Balance that reuse and avoid any other repeats.
        major = rng.permutation(chunks.pop(largest))
        minor = rng.permutation(np.concatenate(chunks))
        first = np.concatenate((major, minor))
        second = np.concatenate((np.resize(minor, longest), rng.permutation(major)[:len(minor)]))
        return first, second
    # Keep each cluster contiguous in the pairing list, and choose an offset
    # whose distance in either direction is at least the longest block. This
    # permutes clip IDs only. Waveforms and reference frames are never rotated.
    order = rng.permutation(len(chunks))
    first = np.concatenate([rng.permutation(chunks[i]) for i in order])
    pool = np.concatenate([rng.permutation(chunks[i]) for i in order])
    gap = int(rng.integers(longest, n - longest + 1))
    return first, pool[(np.arange(n) + gap) % n]


def make_plan(clips, seed=202603):
    """Return JSON-ready rows. row['a'] and row['b'] index the supplied clips.

    The only fields accessed are fold, site, room and cluster_id. A room with
    only one cluster is rejected instead of silently pairing across rooms.
    """
    seed = operator.index(seed)
    if seed < 0 or not len(clips):
        raise ValueError("Expected a nonnegative seed and at least one room")
    rng = np.random.Generator(np.random.PCG64(seed))
    rooms = {}
    for i, c in enumerate(clips):
        if c["fold"] != 3:
            raise ValueError("Only fold 3 is permitted")
        room = (_identifier(c["site"]), _identifier(c["room"]))
        group = _identifier(c["cluster_id"])
        rooms.setdefault(room, {}).setdefault(group, []).append(i)
    rows = [None] * len(clips)
    for room in sorted(rooms):
        primary, partner = _partners(rooms[room], rng)
        # The two gentle spectral tilts occur equally often within each room,
        # with a random extra sign for odd counts.
        signs = 1 - 2 * (rng.permutation(len(primary)) % 2)
        signs *= int(rng.choice((-1, 1)))
        for a, b, sign in zip(primary, partner, signs):
            rows[int(a)] = dict(a=int(a), b=int(b), version=VERSION, seed=seed,
                                secondary_db=SECONDARY_DB, tone_db=int(sign) * TONE_DB,
                                peak_limit=PEAK_LIMIT)
    return rows


def mix(a, b, row):
    """Return stereo float32 without mutating either input or its plan row.

    Use z=(a+g*b)/sqrt(1+g^2), g=10^(-3/20). This is a fixed relative gain,
    not a target SNR. No waveform-dependent balancing or per-channel gain is
    used. The symmetric kernel [c,1-2c,c] has unit DC gain and prescribed
    Nyquist gain 1-4c. Both channels share one final attenuation if needed.
    """
    if (row.get("version") != VERSION or row["secondary_db"] != SECONDARY_DB
            or row["tone_db"] not in (-TONE_DB, TONE_DB) or row["peak_limit"] != PEAK_LIMIT
            or row["a"] == row["b"]):
        raise ValueError("Invalid or incompatible mixture plan")
    for x in (a, b):
        if not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.shape != SHAPE:
            raise ValueError("Expected float32 stereo [2,120000] at 24 kHz")
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite PCM")
    gain = 10.0 ** (row["secondary_db"] / 20.0)
    z = (a.astype(np.float64) + gain * b.astype(np.float64)) / np.sqrt(1 + gain**2)
    c = (1.0 - 10.0 ** (row["tone_db"] / 20.0)) / 4.0
    # Mirror only the neighbouring sample at each boundary, never wrap from
    # the opposite end. Centring the FIR preserves the timeline and length.
    edge = np.pad(z, ((0, 0), (1, 1)), mode="reflect")
    z = (1.0 - 2.0 * c) * z + c * (edge[:, :-2] + edge[:, 2:])
    peak = float(np.max(np.abs(z)))
    # Round the upper bound down to the next representable float32 number.
    cap = float(np.nextafter(np.float32(row["peak_limit"]), np.float32(0)))
    if peak > cap:
        z *= cap / peak
    return np.ascontiguousarray(z, dtype=np.float32)
