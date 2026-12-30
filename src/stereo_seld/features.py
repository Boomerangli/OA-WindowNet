"""Extract the seven audio channels, ADPIT targets and train-only scaler."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import scipy
import soundfile as sf
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from tqdm import tqdm

from .config import AUDIO, CHANNEL_NAMES
from .splits import SPLITS, load_split_manifest

FEATURE_VERSION = "v1"
E_FLOOR = 1e-12
FEATURE_SHAPE = (len(CHANNEL_NAMES), AUDIO["feature_frames"], AUDIO["nb_mels"])
LABEL_SHAPE = (AUDIO["label_frames"], 6, 4, AUDIO["nb_classes"])
Labels = dict[int, list[list[float]]]


def load_stereo_wav(path: str | Path, sr: int = 24000, n_samples: int = 120000) -> np.ndarray:
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if samples.shape[1] != 2:
        raise ValueError(f"Expected stereo audio: {path}")
    audio = samples.T
    if rate != sr:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=sr)
    if audio.shape[1] < n_samples:
        audio = np.pad(audio, ((0, 0), (0, n_samples - audio.shape[1])))
    return np.ascontiguousarray(audio[:, :n_samples])


def _smooth(arr: np.ndarray) -> np.ndarray:
    return uniform_filter1d(arr, size=5, axis=0, mode="nearest")


def _smooth_power(power: np.ndarray) -> np.ndarray:
    smoothed = _smooth(power)
    # A rolling sum can retain roundoff after loud audio exits the window.
    if not power.all():
        silent = maximum_filter1d(power, size=5, axis=0, mode="nearest") == 0
        smoothed[silent] = 0
    return smoothed


def _ratio(num: np.ndarray, den: np.ndarray, floor: float = E_FLOOR) -> np.ndarray:
    return np.divide(num, den, out=np.zeros_like(num), where=den > floor)


def extract_7ch_features(audio: np.ndarray, sr: int = 24000) -> np.ndarray:
    if sr != AUDIO["sr"] or audio.shape != (2, AUDIO["n_samples"]):
        raise ValueError("Expected stereo (2, 120000) at 24 kHz")
    spec = librosa.stft(y=audio, n_fft=AUDIO["n_fft"], hop_length=AUDIO["hop_length"],
                        win_length=AUDIO["win_length"], center=True).T
    left, right = spec[..., 0], spec[..., 1]

    def mel(power: np.ndarray) -> np.ndarray:
        return librosa.feature.melspectrogram(S=power, sr=sr, n_mels=AUDIO["nb_mels"])

    def log_pair(power: np.ndarray) -> np.ndarray:
        # The 80 dB cutoff uses a single maximum across the pair.
        db = librosa.power_to_db(mel(power), ref=1.0, amin=1e-10, top_db=80.0)
        return db.transpose(2, 0, 1)

    lr = log_pair(np.abs(spec) ** 2)
    ms = np.stack([0.5 * (left + right), 0.5 * (left - right)], axis=-1)
    mid_side = log_pair(np.abs(ms) ** 2)

    # Accumulate covariance and small energy products in double precision.
    left, right = left.astype(np.complex128), right.astype(np.complex128)
    pl, pr = np.abs(left) ** 2, np.abs(right) ** 2
    # For a single channel librosa expects (frequency, time).
    ml, mr = mel(pl.T).T, mel(pr.T).T
    intensity = _ratio(ml - mr, ml + mr)
    ll, rr = _smooth_power(pl), _smooth_power(pr)
    cross = left.conj() * right
    cross_power = _smooth(cross.real) ** 2 + _smooth(cross.imag) ** 2
    cross_power[(ll == 0) | (rr == 0)] = 0
    energy = ll + rr
    msc = _ratio(cross_power, ll * rr, E_FLOOR ** 2)
    eig = _ratio(np.sqrt((ll - rr) ** 2 + 4 * cross_power), energy)

    weights = librosa.filters.mel(sr=sr, n_fft=AUDIO["n_fft"], n_mels=AUDIO["nb_mels"]).T
    mel_energy = energy @ weights

    def project(coherence: np.ndarray) -> np.ndarray:
        numerator = (energy * coherence.clip(0, 1)) @ weights
        return _ratio(numerator, mel_energy).clip(0, 1)

    return np.stack([*lr, *mid_side, intensity, project(msc), project(eig)]).astype(np.float32)


def load_label_csv(path: str | Path, convert_to_cartesian: bool = True) -> Labels:
    labels = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        next(rows, None)
        for row in rows:
            if not row:
                continue
            frame, cls, source, az, cm, screen = row
            angle = float(az) * np.pi / 180
            direction = [np.cos(angle), np.sin(angle)] if convert_to_cartesian else [float(az)]
            event = [int(cls), int(source), *direction, float(cm), int(screen)]
            labels.setdefault(int(frame), []).append(event)
    return labels


def process_labels_adpit_audio(labels: Labels) -> np.ndarray:
    targets = np.zeros(LABEL_SHAPE, dtype=np.float32)
    for frame, events in labels.items():
        if not 0 <= frame < LABEL_SHAPE[0]:
            continue
        groups = {}
        for cls, _, x, y, cm, _ in events:
            if not 0 <= cls < LABEL_SHAPE[-1]:
                raise ValueError(f"Invalid class: {cls}")
            groups.setdefault(cls, []).append((1, x, y, cm / 100))
        for cls, sources in groups.items():
            # Preserve CSV order within class: A0, B0/B1 or C0/C1/C2.
            count = min(len(sources), 3)
            start = (0, 1, 3)[count - 1]
            targets[frame, start:start + count, :, cls] = sources[:count]
    return targets


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def fit_symmetric_scaler(feat_dir: str | Path, manifest_sha256: str) -> dict:
    root = Path(feat_dir)
    feats = np.load(root / "feats_inner_train.npy", mmap_mode="r")
    if not len(feats) or feats.shape[1:] != FEATURE_SHAPE:
        raise ValueError("Invalid inner_train feature shape")
    # Combine centered block moments to avoid cancellation for nearly constant dB.
    mean = np.zeros(len(CHANNEL_NAMES), dtype=np.float64)
    variance = np.zeros_like(mean)
    for i in range(0, len(feats), 16):
        block = feats[i:i + 16].astype(np.float64)
        center = block.mean(axis=(0, 2, 3))
        center[:2] = center[:2].mean()
        center[4] = 0.0
        block -= center[None, :, None, None]
        moment = np.square(block).mean(axis=(0, 2, 3))
        moment[:2] = moment[:2].mean()
        weight = len(block) / (i + len(block))
        delta = center - mean
        variance = (1 - weight) * variance + weight * moment + weight * (1 - weight) * delta ** 2
        mean += weight * delta
    std = np.maximum(np.sqrt(variance), 1e-6)
    scaler = dict(manifest_sha256=manifest_sha256, feature_version=FEATURE_VERSION,
                  channel_names=CHANNEL_NAMES, dtype=feats.dtype.name, num_train_clips=len(feats),
                  mean=mean.tolist(), std=std.tolist())
    _write_json(root / "scaler_inner_train.json", scaler)
    return scaler


def load_cache_meta(feat_dir: str | Path, manifest_path: str | Path | None = None) -> dict:
    root = Path(feat_dir)
    meta = json.loads((root / "cache_meta.json").read_text(encoding="utf-8"))
    if (meta["channel_names"] != CHANNEL_NAMES or meta["feature_version"] != FEATURE_VERSION
            or meta["dtype"] not in ("float32", "float16")):
        raise ValueError("Incompatible feature cache")
    path = root / "split_manifest.json" if manifest_path is None else Path(manifest_path)
    if manifest_path is not None or path.exists():
        info = load_split_manifest(path)
        if info["manifest_sha256"] != meta["manifest_sha256"] or any(
            len(info["splits"][s]) != meta["split_shapes"][s]["features"][0] for s in SPLITS
        ):
            raise ValueError("Cache and split manifest disagree")
    return meta


def load_symmetric_scaler(feat_dir: str | Path, cache_meta: dict | None = None) -> dict:
    root = Path(feat_dir)
    if cache_meta is None:
        cache_meta = load_cache_meta(root)
    scaler = json.loads((root / "scaler_inner_train.json").read_text(encoding="utf-8"))
    expected = dict(feature_version=FEATURE_VERSION, channel_names=CHANNEL_NAMES,
                    manifest_sha256=cache_meta["manifest_sha256"], dtype=cache_meta["dtype"],
                    num_train_clips=cache_meta["split_shapes"]["inner_train"]["features"][0])
    for key, value in expected.items():
        if scaler.get(key) != value or (key != "num_train_clips" and cache_meta[key] != value):
            raise ValueError(f"Incompatible scaler: {key}")
    mean, std = np.asarray(scaler.get("mean")), np.asarray(scaler.get("std"))
    if (mean.shape != (7,) or std.shape != (7,) or not np.isfinite([mean, std]).all()
            or (std < 1e-6).any() or mean[0] != mean[1] or std[0] != std[1] or mean[4] != 0):
        raise ValueError("Invalid symmetric scaler statistics")
    return scaler


def extract_dataset_cache(data_root: str | Path, feat_dir: str | Path, manifest_path: str | Path,
                          cache_dtype: str = "float32", workers: int = 1, *,
                          exp_id: str | None = None) -> dict:
    if cache_dtype not in ("float32", "float16") or (exp_id == "M0" and cache_dtype != "float32"):
        raise ValueError("Expected float32 or float16 cache (M0 requires float32)")
    if workers < 1:
        raise ValueError("workers must be positive")
    data, root = Path(data_root), Path(feat_dir)
    manifest = load_split_manifest(manifest_path)
    root.mkdir(parents=True, exist_ok=True)
    # Publish metadata only once all six arrays and the scaler are complete.
    meta_path = root / "cache_meta.json"
    meta_path.unlink(missing_ok=True)
    shapes = {}
    for split in SPLITS:
        clips = manifest["splits"][split]
        feats = np.lib.format.open_memmap(root / f"feats_{split}.npy", mode="w+",
                                          dtype=cache_dtype, shape=(len(clips), *FEATURE_SHAPE))
        labels = np.lib.format.open_memmap(root / f"labels_{split}.npy", mode="w+",
                                           dtype="float32", shape=(len(clips), *LABEL_SHAPE))

        def write_clip(i: int) -> None:
            clip = clips[i]
            feats[i] = extract_7ch_features(load_stereo_wav(data / clip["wav"]))
            labels[i] = process_labels_adpit_audio(load_label_csv(data / clip["csv"]))

        # Workers write disjoint rows. No queued future holds a feature array.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in tqdm(pool.map(write_clip, range(len(clips))), total=len(clips), desc=split):
                pass
        feats.flush()
        labels.flush()
        shapes[split] = dict(features=list(feats.shape), labels=list(labels.shape))
        del feats, labels

    digest = manifest["manifest_sha256"]
    fit_symmetric_scaler(root, digest)
    meta = dict(feature_version=FEATURE_VERSION, manifest_sha256=digest,
                channel_names=CHANNEL_NAMES, dtype=cache_dtype, split_shapes=shapes,
                librosa_version=librosa.__version__, scipy_version=scipy.__version__)
    _write_json(meta_path, meta)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--feat-dir", type=Path, default=Path("features"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--cache-dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--exp-id")
    args = parser.parse_args()
    manifest = args.manifest or args.feat_dir / "split_manifest.json"
    extract_dataset_cache(args.data_root, args.feat_dir, manifest, args.cache_dtype,
                          args.workers, exp_id=args.exp_id)


if __name__ == "__main__":
    main()
