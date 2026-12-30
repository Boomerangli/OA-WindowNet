"""Paired, recording-cluster analysis of a 2 x 2 ReCoOP ablation.

Python 3.10+, NumPy. Reads archived sufficient statistics only, without any
training, prediction or label access. Example from the project root:
  python tawl_stats.py --record recoop_results --out factorial_tables

Cells, in order: Track = 00, Routed = 10, TAWLOnly = 01, Window = 11.
For each model, aggregate counts before scoring. Use the SAME multinomial
weights for every cell. Compute contrasts within draws before percentiles.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


CELLS = {
    "Track": ("motion", 0, 0),
    "Routed": ("router", 1, 0),
    "TAWLOnly": ("tawl_only", 0, 1),
    "Window": ("proxy", 1, 1),
}
REFERENCES = {"full_50_frames": 935869, "official_compat": 915884}
CONTRASTS = {
    "Window-Routed": ("simple", "TAWL", "OADE=1", (0, -1, 0, 1)),
    "Window-TAWLOnly": ("simple", "OADE", "TAWL=1", (0, 0, -1, 1)),
    "TAWLOnly-Track": ("simple", "TAWL", "OADE=0", (-1, 0, 1, 0)),
    "Routed-Track": ("simple", "OADE", "TAWL=0", (-1, 1, 0, 0)),
    "Window-Track": ("joint", "OADE+TAWL", "11-00", (-1, 0, 0, 1)),
    "Window-Routed-TAWLOnly+Track": ("interaction", "OADE*TAWL", "11-10-01+00", (1, -1, -1, 1)),
    "OADE_main": ("main", "OADE", "equal average over TAWL=0,1", (-.5, .5, -.5, .5)),
    "TAWL_main": ("main", "TAWL", "equal average over OADE=0,1", (-.5, -.5, .5, .5)),
}
UNITS = dict(f20_pct="pp", doae_deg="deg", diste_m="m", rde_ratio="ratio", tp="event_frames")
METRICS = ("f20_pct", "doae_deg", "diste_m", "rde_ratio")
SEED, N, B = 202503, 78, 2000
EPS = np.finfo(np.float64).eps
SOUNDS = ["女声", "男声", "拍手声", "电话声", "笑声", "家庭生活声", "脚步声",
          "开关门声", "音乐", "乐器声", "水龙头声", "铃声", "敲击声"]


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def read_tables(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_npz(path, policy):
    with np.load(path, allow_pickle=False) as z:
        keys, a = z["keys"], z["stats"]
    require(keys.shape == (N,) and keys.dtype.kind == "U" and np.unique(keys).size == N
            and np.all(np.char.strip(keys) != ""), f"{path}: need 78 distinct recording clusters")
    require(a.shape == (N, 8, 13) and a.dtype == np.float64 and np.isfinite(a).all()
            and (a >= 0).all(), f"{path}: invalid statistic shape, type or value")
    require(np.equal(np.floor(a[:, :5]), a[:, :5]).all(), f"{path}: noninteger counts")
    require(np.array_equal(a[:, 0] + a[:, 2], a[:, 4]), f"{path}: invalid match totals")
    require(int(a[:, (3, 4)].sum()) == REFERENCES[policy], f"{path}: wrong reference total")
    require(not ((a[:, 4] == 0) & (a[:, 5:].sum(axis=1) != 0)).any(),
            f"{path}: localization error without a match")
    order = np.argsort(keys)
    return keys[order], a[order]


def scores(t):
    """Return [1+B,13] class and [1+B] macro values in project units."""
    tp, fp, bad, fn, matched, angle, distance_cm, rel = t.transpose(1, 0, 2)
    valid = matched > 0
    count = valid.sum(axis=1)
    f = tp / (EPS + tp + bad + 0.5 * (fp + fn))
    each = dict(f20_pct=100*f, tp=tp)
    macro = dict(f20_pct=100*f.mean(axis=1), tp=tp.sum(axis=1))
    for metric, error, unit in (("doae_deg", angle, 1.0), ("diste_m", distance_cm, 100.0),
                                ("rde_ratio", rel, 1.0)):
        per_class = np.where(valid, error / (matched + EPS), 0.0)
        each[metric] = np.where(valid, per_class / unit, np.nan)
        macro[metric] = per_class.sum(axis=1) / np.where(count > 0, count, np.nan) / unit
    return macro, each


def interval(samples):
    finite = samples[1:][np.isfinite(samples[1:])]
    if finite.size == 0:
        return "", "", 0
    lo, hi = np.percentile(finite, (2.5, 97.5))
    return float(lo), float(hi), int(finite.size)


def counts(stat):
    tp, fp, bad, fn, matches = map(int, stat[:5])
    return dict(ground_truth=matches + fn, predicted=matches + fp, matched=matches,
                tp=tp, fp=fp, fn=fn, spatial=bad)


def level_row(arm, policy, v, stat, class_id=None):
    _, oade, tawl = CELLS[arm]
    row = dict(variant=arm, policy=policy, OADE=oade, TAWL=tawl)
    if class_id is not None:
        row.update(class_id=class_id, sound=SOUNDS[class_id])
    row.update(nclips=13786, nclusters=N, **counts(stat))
    for key in METRICS:
        values = v[key] if class_id is None else v[key][:, class_id]
        row[key] = float(values[0]) if np.isfinite(values[0]) else ""
        row[key+"_lower"], row[key+"_upper"], row[key+"_valid_draws"] = interval(values)
    return row


def effects(policy, values, per_class=False):
    for contrast, (kind, factor, conditional, coefficients) in CONTRASTS.items():
        for metric, unit in UNITS.items():
            # Skip zero coefficients, so unused cells cannot introduce NaN.
            parts = [coef * values[arm][metric] for coef, arm in zip(coefficients, CELLS) if coef]
            draws = sum(parts)
            for i in (range(13) if per_class else (None,)):
                series = draws[:, i] if per_class else draws
                lo, hi, valid = interval(series)
                row = dict(policy=policy, contrast=contrast, kind=kind, factor=factor,
                           condition=conditional)
                if i is not None:
                    row.update(class_id=i, sound=SOUNDS[i])
                yield dict(**row, metric=metric, unit=unit,
                           diff=float(series[0]) if np.isfinite(series[0]) else "",
                           lower=lo, upper=hi, valid_draws=valid, draws=B, seed=SEED,
                           nclusters=N)


def regression(root, summary, paired, hashes):
    """Cross-check prior aggregate rows plus point and both endpoints per old contrast."""
    checks = []
    saved = {(r["policy"], r["variant"]): r for r in summary}
    pairs = {(r["policy"], r["contrast"], r["metric"]): r for r in paired}
    for arm, (folder, _, _) in CELLS.items():
        if arm == "TAWLOnly":
            continue
        path = root / folder / "summary.csv"
        hashes[path.relative_to(root).as_posix()] = filehash(path)
        for policy in REFERENCES:
            old = [r for r in read_tables(path) if r["policy"] == policy and r["variant"] == arm]
            require(len(old) == 1, f"{path}: missing or ambiguous {arm} {policy}")
            for key in METRICS:
                delta = abs(saved[policy, arm][key] - float(old[0][key]))
                require(delta < 1e-8, f"Summary mismatch: {policy}, {arm}, {key}: {delta}")
                checks.append(delta)
    archived_pairs = []
    for arm, ref in (("Window", "Routed"), ("Routed", "Track")):
        folder = CELLS[arm][0]
        for name in (folder, folder + "_analysis"):
            path = root / name / "paired.csv"
            if name != folder and not path.exists():
                continue
            key = path.relative_to(root).as_posix()
            hashes[key] = filehash(path)
            archived_pairs.append(key)
            rows = read_tables(path)
            for policy in REFERENCES:
                for metric in METRICS:
                    old = [r for r in rows if (r["variant"], r["vs"], r["policy"], r["metric"])
                           == (arm, ref, policy, metric)]
                    require(len(old) == 1 and int(old[0]["draws"]) == B and int(old[0]["seed"]) == SEED,
                            f"Invalid reference contrast: {key}, {arm}-{ref}, {policy}, {metric}")
                    row = pairs[policy, arm+"-"+ref, metric]
                    for field in ("diff", "lower", "upper"):
                        diff = abs(float(old[0][field]) - row[field])
                        require(diff < 1e-8, f"Reference mismatch: {key}, {metric} {field}: {diff}")
                        checks.append(diff)
    return dict(reference_files=archived_pairs, values_checked=len(checks),
                maximum_absolute_difference=max(checks), tolerance=1e-8, passed=True)


def run(record, out):
    root, dest = Path(record).resolve(strict=True), Path(out).resolve()
    require(dest not in {root, *(root / item[0] for item in CELLS.values())},
            "Choose a dedicated result directory, not one of the input folders")
    rng = np.random.default_rng(SEED)
    weights = np.vstack((np.ones(N), rng.multinomial(N, np.full(N, 1/N), size=B)))
    summary, classwise, paired, per_class = [], [], [], []
    hashes, invariants = {}, {}
    ids = None
    for policy in REFERENCES:
        macro, by_class, raw = {}, {}, {}
        for arm, (folder, _, _) in CELLS.items():
            file = root / folder / f"{arm}_{policy}.npz"
            keys, a = read_npz(file, policy)
            hashes[file.relative_to(root).as_posix()] = filehash(file)
            if ids is None:
                ids = keys
            require(np.array_equal(ids, keys), f"Different recording clusters: {file}")
            raw[arm] = a
            # Equal per-cluster/class reference totals are essential for matching.
            ref = raw["Track"]
            require(np.array_equal(a[:, 3]+a[:, 4], ref[:, 3]+ref[:, 4]),
                    f"Reference counts differ by class/cluster: {file}")
            totals = (weights @ a.reshape(N, -1)).reshape(B + 1, 8, 13)
            agg, each = scores(totals)
            macro[arm], by_class[arm] = agg, each
            summary.append(dict(**level_row(arm, policy, agg, totals[0].sum(axis=1)),
                                valid_loc_classes=int(np.count_nonzero(totals[0, 4]))))
            for i in range(13):
                classwise.append(level_row(arm, policy, each, totals[0, :, i], i))
        invariants[policy] = dict(
            same_fp_fn_matched=all(np.array_equal(v[:, (1,3,4)], raw["Track"][:, (1,3,4)])
                                   for v in raw.values()),
            same_angle_sums_without_TAWL=bool(np.allclose(raw["Track"][:,5], raw["Routed"][:,5],
                                                         atol=1e-8, rtol=0)),
            same_angle_sums_with_TAWL=bool(np.allclose(raw["TAWLOnly"][:,5], raw["Window"][:,5],
                                                      atol=1e-8, rtol=0)))
        require(all(invariants[policy].values()),
                f"Factor controls fail at cluster/class level: {policy} {invariants[policy]}")
        paired.extend(effects(policy, macro))
        per_class.extend(effects(policy, by_class, per_class=True))
    check = regression(root, summary, paired, hashes)
    verification = dict(
        schema=1, seed=SEED, draws=B, clusters=N, reference_counts=REFERENCES,
        design={k:dict(OADE=oade, TAWL=tawl) for k,(_,oade,tawl) in CELLS.items()},
        column_order=list(CELLS), coefficients={k:list(v[3]) for k,v in CONTRASTS.items()},
        invariants=invariants, regression=check, sources_sha256=hashes,
        interval="95% percentile, paired with replacement over the 78 recording clusters",
        note="Cluster checks are not proof of identical per-frame predictions. F20 averages "
             "13 classes, zero for absent classes. Localization means exclude classes with "
             "no matches. Classwise localization intervals exclude undefined draws. "
             "TP is a count of successful event frames, distinct from macro F20. "
             "Results are conditional on the observed rooms without multiplicity correction.")
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in (("summary", summary), ("paired", paired), ("classwise", classwise),
                       ("classwise_effects", per_class)):
        write_csv(dest / f"{name}.csv", rows)
    (dest / "verification.json").write_text(json.dumps(verification, indent=2, allow_nan=False)+"\n",
                                            encoding="utf-8")
    print(json.dumps(check, indent=2))
    for r in summary:
        print(r["policy"], r["variant"], r["tp"], *[f"{r[k]:.7f}" for k in METRICS])
    for r in paired:
        if r["metric"] == "f20_pct":
            print(r["policy"], r["contrast"], "F20 pp", r["diff"], r["lower"], r["upper"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True, help="record or recoop_results")
    parser.add_argument("--out", type=Path, required=True, help="Dedicated directory for CSV and audit")
    args = parser.parse_args()
    run(args.record, args.out)
