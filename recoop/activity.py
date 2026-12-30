"""Conservative activity selection on top of the calibrated ReCoOP decoder.

Only call fit_activity with the original fold3 calibration clips and labels,
after calibrate.fit. Select the rule on disjoint mixing clusters before
refitting its shared coefficients on all the supplied fold3 clips. This is
an internal check, not independent validation of the pretrained networks.

No file access, content from other clips/classes, class indicator or cluster
identifier is used as a predictor. At inference only the binary decision
changes. Keep the angles and metres given by calibrate.adjust.
"""

import numpy as np

from recmetrics import Truth, _fold, score_arrays


VERSION = "recoop-activity-v1"
SEED = 202512
MIN_GROUPS = 4
MAX_ROWS = 120000
FEATURES = ("bias", "doa_p", "sde_p", "branch_gap", "swap_gap",
            "angular_disagreement", "range_disagreement", "norm_error",
            "neighbours", "local_peak", "local_dip", "edge",
            "direction_change")


def _check(views, cfg):
    v = np.asarray(views)
    if v.ndim != 5 or v.shape[1:] != (2, 50, 13, 5) or v.dtype.kind != "f":
        raise ValueError("Expected floating-point views [N,2,50,13,5]")
    for k in ("doa_weight", "threshold"):
        a = np.asarray(cfg[k], np.float32)
        if a.shape != (13,) or not np.isfinite(a).all() or ((a < 0) | (a > 1)).any():
            raise ValueError(f"Invalid {k}")
    for start in range(0, len(v), 256):
        block = v[start:start+256]
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite ReCoOP output")
        p = block[..., :2]
        if (p < 0).any() or (p > 1).any() or (block[..., 4] < 0).any():
            raise ValueError("Invalid probabilities or distances")
    return v


def _split(truth):
    # The grouping labels are the manifest's (site, room, mix) clusters.
    groups = np.unique(truth.cluster)
    rng = np.random.default_rng(SEED)
    held = rng.permutation(groups)[:max(1, len(groups) // 4)]
    return np.isin(truth.cluster, held)


def _subset(truth, mask):
    keys, cluster = np.unique(truth.cluster[mask], return_inverse=True)
    old_clip = truth.cells // 650
    rows = mask[old_clip]
    new_clip = (np.cumsum(mask) - 1)[old_clip[rows]]
    cells = new_clip * 650 + truth.cells[rows] % 650
    return Truth(truth.keys[keys], cluster, truth.stop[mask], cells,
                 truth.angles[rows], truth.cm[rows], truth.compat[rows])


def _geometry(v, cfg):
    # Import lazily so the CLI can import activity before defining fit().
    from calibrate import aggregate, temporal, adjust
    return adjust(temporal(aggregate(v)), cfg)


def _labels(truth, angles, meters):
    # A positive must pass BOTH spatial thresholds. If more than one source
    # of this class is present, choose the first closest angular match.
    target = np.zeros(angles.size, dtype=bool)
    c = truth.cells
    if c.size:
        err = np.abs(truth.angles - _fold(np.rint(angles.flat[c].astype(float))))
        starts = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
        minimum = np.minimum.reduceat(err, starts)
        ties = np.flatnonzero(err == np.repeat(minimum, np.diff(np.r_[starts, c.size])))
        chosen = ties[np.r_[True, np.diff(c[ties]) != 0]]
        delta = np.abs(np.rint(meters.flat[c[chosen]].astype(float) * 100) - truth.cm[chosen])
        target[c[chosen]] = (minimum <= 20) & (delta <= truth.cm[chosen])
    return target.reshape(angles.shape)


def _evidence(v):
    # Two activities per view. Both scores are already sigmoid outputs.
    return 0.5 * (v[:, 0, ..., :2] + v[:, 1, ..., :2])


def _support(target, groups):
    counts = target.sum(axis=1, dtype=float)
    effective = counts.sum(axis=0)**2 / np.maximum(1, (counts**2).sum(axis=0))
    seen = np.array([len(np.unique(groups[counts[:, k] > 0])) for k in range(13)])
    # Cap the influence of correlated frames. Disable adaptation altogether
    # if fewer than four independent mixes or eight effective clips contribute.
    return np.where((seen >= MIN_GROUPS) & (effective >= 8), effective / (effective + 32), 0.)


def _features(v, p, cells):
    # All time offsets stop at the boundaries of the SAME clip and class.
    i, t, k = np.unravel_index(cells, p.shape[:-1])
    a, b = v[i, 0, t, k], v[i, 1, t, k]
    doa, sde = p[i, t, k].T
    central = (doa + sde) * 0.5

    def activity(offset):
        return p[i, np.clip(t + offset, 0, 49), k].mean(axis=1)

    def angle(x):
        return _fold(np.degrees(np.arctan2(x[:, 3], x[:, 2])))

    left, right = activity(-1), activity(1)
    nearby = (left + right) * 0.5
    contrast = central - (nearby + 0.5 * (activity(-2) + activity(2))) * 0.5
    direction = np.minimum(np.abs(angle(a) - angle(b)) / 40, 1)
    distance = np.abs(a[:, 4] - b[:, 4]) / (a[:, 4] + b[:, 4] + 0.1)
    unit_error = (np.abs(1 - np.hypot(a[:, 2], a[:, 3]))
                  + np.abs(1 - np.hypot(b[:, 2], b[:, 3]))) * 0.5
    # Mirrored y is already sign-corrected by views.py.
    drift = np.zeros_like(central)
    for dt, conf in ((-1, left), (1, right)):
        j = np.clip(t + dt, 0, 49)
        for view, x in enumerate((a, b)):
            other = angle(v[i, view, j, k])
            drift += 0.25 * conf * np.minimum(1, np.abs(angle(x) - other) / 40)
    return np.column_stack((np.ones_like(doa), doa, sde, np.abs(doa - sde),
                            np.abs(a[:, :2] - b[:, :2]).mean(axis=1),
                            direction, distance, unit_error, nearby,
                            np.maximum(contrast, 0), np.maximum(-contrast, 0),
                            np.abs(left - right), drift))


def _estimate(v, truth, cfg):
    target = _labels(truth, *_geometry(v, cfg))
    support = _support(target, truth.cluster)
    if not support.any():
        return None
    p = _evidence(v)
    # A near-silent cell remains off. This also avoids fitting millions
    # of trivially separable silent frames. Sampling is label-independent.
    eligible = (p[..., 0] + p[..., 1] >= 0.10) & (support > 0)
    cells = np.flatnonzero(eligible)
    if len(cells) > MAX_ROWS:
        cells = np.random.default_rng(SEED).choice(cells, MAX_ROWS, replace=False)
    y = target.flat[cells].astype(float)
    if min(y.sum(), len(y) - y.sum()) < 20:
        return None
    x = _features(v, p, cells).astype(float)
    # Shared logistic model with an unpenalized intercept. Ridge penalty
    # scales with sample size because neighbouring frames are correlated.
    ridge = np.full(x.shape[1], len(x) * 0.001)
    ridge[0] = 0
    beta = np.zeros(x.shape[1])
    for _ in range(12):
        logit = np.einsum("ij,j->i", x, beta)
        q = 1 / (1 + np.exp(-np.clip(logit, -30, 30)))
        grad = np.einsum("ij,i->j", x, q - y) + ridge * beta
        h = np.einsum("ij,i,ik->jk", x, q * (1 - q), x) + np.diag(ridge)
        step = np.linalg.solve(h, grad)
        beta -= step
        if abs(step).max() < 1e-6:
            break
    if not np.isfinite(beta).all():
        raise ValueError("Invalid fitted activity coefficients")
    return dict(beta=beta.tolist(), support=support.tolist(), examples=len(cells))


def _margins(v, cfg, learned):
    p = _evidence(v)
    w = np.asarray(cfg["doa_weight"], np.float32)
    margin = p[..., 0] * w + p[..., 1] * (1 - w) - np.asarray(cfg["threshold"], np.float32)
    score = np.zeros_like(margin)
    if learned is not None:
        cells = np.flatnonzero(p[..., 0] + p[..., 1] >= 0.10)
        beta = np.asarray(learned["beta"], float)
        logit = np.einsum("ij,j->i", _features(v, p, cells), beta)
        score.flat[cells] = 1 / (1 + np.exp(-np.clip(logit, -30, 30)))
    return margin, score


def _decision(margin, score, strength, cutoff):
    return (1 - strength) * margin + strength * (score - cutoff) > 0


def _summary(truth, active, spatial):
    stats = score_arrays(truth, active, *spatial)[1].sum(axis=0)
    tp, fp, bad, fn, matched, ang, _, rel = stats
    f = 2 * tp / np.maximum(1, 2 * (tp + bad) + fp + fn)
    return f, matched, ang / np.maximum(matched, 1), rel / np.maximum(matched, 1)


def fit_activity(views, truth, cfg):
    """Fit only on fold3. Return a JSON-serializable rule and selection audit."""
    from calibrate import fit
    v = _check(views, cfg)
    if (len(truth.cluster) != len(v) or len(truth.stop) != len(v)
            or cfg.get("fold3_clips", len(v)) != len(v)):
        raise ValueError("Calibration inputs do not describe the same clips")
    if (not np.isfinite(truth.angles).all() or not np.isfinite(truth.cm).all()
            or (truth.cm < 0).any() or (truth.cells < 0).any()
            or (truth.cells >= len(v) * 650).any() or (np.diff(truth.cells) < 0).any()):
        raise ValueError("Invalid calibration labels")
    held = _split(truth)
    params = dict(version=VERSION, seed=SEED, fit_clips=len(v),
                  train_groups=len(np.unique(truth.cluster[~held])),
                  valid_groups=len(np.unique(truth.cluster[held])),
                  features=list(FEATURES), candidates=[], blend=0., cutoff=0.5, learned=None)
    if params["train_groups"] < MIN_GROUPS or params["valid_groups"] < 2:
        return params
    train, valid = _subset(truth, ~held), _subset(truth, held)
    if not train.cells.size or not valid.cells.size:
        return params
    # No full-fold parameters enter internal validation.
    x = v[~held]
    inner = fit(x, train)
    core = _estimate(x, train, inner)
    del x
    if core is None:
        return params
    x = v[held]
    spatial = _geometry(x, inner)
    pieces = [_margins(x[i:i+128], inner, core) for i in range(0, len(x), 128)]
    margin, score = (np.concatenate(z) for z in zip(*pieces))
    base = _summary(valid, margin > 0, spatial)
    common = base[1] > 0
    if not common.any():
        return params
    best_gain = 0.001  # minimum 0.1 percentage point gain in macro F20
    for mix, cut in ((0., 0.5), (0.4, 0.30), (0.4, 0.40), (0.8, 0.30), (0.8, 0.40)):
        active = _decision(margin, score, mix * np.array(core["support"]), cut)
        f, count, angle, relative = _summary(valid, active, spatial)
        gain = float(f.mean() - base[0].mean())
        # Compare both errors on the same set of classes and reject a loss
        # of localization coverage. This is a validation guard, not a guarantee.
        matched = count > 0
        ok = bool(matched[common].all()
                  and angle[common].mean() <= base[2][common].mean()
                  and relative[common].mean() <= base[3][common].mean()
                  and angle[matched].mean() <= base[2][common].mean()
                  and relative[matched].mean() <= base[3][common].mean())
        params["candidates"].append(dict(blend=mix, cutoff=cut, macro_f20=float(f.mean()),
            doae=float(angle[matched].mean()) if matched.any() else None,
            rde=float(relative[matched].mean()) if matched.any() else None,
            valid_classes=int(matched.sum()), passes_guard=ok))
        if ok and gain > best_gain:
            best_gain = gain
            params.update(blend=mix, cutoff=cut)
    if params["blend"]:
        params["learned"] = _estimate(v, truth, cfg)
        if params["learned"] is None:
            params.update(blend=0., cutoff=0.5)
    return params


def select_activity(views, cfg, params):
    """Make independent per-clip decisions using frozen coefficients only."""
    v = _check(views, cfg)
    core = params["learned"]
    mix, cut = params["blend"], params["cutoff"]
    if (params["version"] != VERSION or params["features"] != list(FEATURES)
            or not 0 <= mix <= 1 or not 0 <= cut <= 1 or (mix > 0 and core is None)):
        raise ValueError("Invalid activity rule")
    strength = 0.
    if core is not None:
        support = np.asarray(core["support"], float)
        beta = np.asarray(core["beta"], float)
        if (support.shape != (13,) or (support < 0).any() or (support > 1).any()
                or beta.shape != (len(FEATURES),) or not np.isfinite(beta).all()
                or not np.isfinite(support).all()):
            raise ValueError("Invalid activity model")
        strength = mix * support
    out = np.empty((len(v), 50, 13), bool)
    for i in range(0, len(v), 128):
        out[i:i+128] = _decision(*_margins(v[i:i+128], cfg, core), strength, cut)
    return out
