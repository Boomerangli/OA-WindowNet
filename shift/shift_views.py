"""Optional ReCoOP half-clip rotation. No label reader or parameter fitting."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from checkpoints import _FILES, load_pair
from make_semantic import plans
from views import extract
from wav_archive import StereoAudio


MANIFEST = 'bcaac1f948d8d38b7ac22100f8da18b57c4f380acfdc3828c0f59f114334f3bf'
SIZES = {'cal': 5051, 'test': 13786}
SHIFT = 25
ROW = (2, 50, 13, 5)


class RotatedAudio:
    """Let the existing paired extractor recompute both spectra after rolling."""
    def __init__(self, source):
        self.source = source

    def load(self, name):
        x = self.source.load(name)
        if x.shape != (2, 120000) or x.dtype != np.float32:
            raise ValueError('Expected 5 s of stereo float32 at 24 kHz')
        return np.roll(x, SHIFT * 2400, axis=-1)


@torch.inference_mode()
def predict(spatial, semantic, nets, device):
    """Rotate the 100 ms tokens, infer both views, then restore time and y."""
    n = len(spatial)
    if spatial.shape != (n, 2, 6, 251, 64) or semantic.shape != (n, 50, 1536):
        raise ValueError('Unexpected ReCoOP batch dimensions')
    if not np.isfinite(spatial).all() or not np.isfinite(semantic).all():
        raise ValueError('Nonfinite input values in a completed row')
    x = torch.from_numpy(spatial).flatten(0, 1).to(device=device, dtype=torch.float32)
    mono = torch.from_numpy(semantic).to(device=device, dtype=torch.float32)
    mono = mono.roll(SHIFT, dims=1).repeat_interleave(2, dim=0)
    doa, sde = nets[0](x, mono), nets[1](x)
    if doa.shape != (2*n, 50, 39) or sde.shape != (2*n, 50, 52):
        raise ValueError('Unexpected ReCoOP output shape')
    pair = torch.stack((doa[..., :13], sde[..., :13], doa[..., 13:26],
                        doa[..., 26:39], sde[..., 39:52]), dim=-1)
    pair = pair.reshape(n, *ROW).roll(-SHIFT, dims=2)
    pair[:, 1, :, :, 3].neg_()
    values = pair.float().cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite shifted prediction')
    return values


def _read_flags(path, n):
    flags = np.load(path, allow_pickle=False)
    if flags.shape != (n,) or flags.dtype != np.uint8 or (flags > 1).any():
        raise ValueError(f'Invalid progress bitmap: {path}')
    return flags.astype(bool)


def _read_rows(path, shape, dtype):
    data = np.load(path, mmap_mode='r', allow_pickle=False)
    if data.shape != shape or data.dtype != dtype:
        raise ValueError(f'Unexpected array shape or dtype: {path}')
    return data


def _ready(args, n):
    stage = args.stage
    semfile = args.semantic / f'{stage}.npy'
    flags = args.semantic / f'{stage}_done.npy'
    if not flags.exists():
        return None, None
    done = _read_flags(flags, n)
    if not semfile.exists() and not done.any():
        return None, None
    sem = _read_rows(semfile, (n, 50, 1536), np.float16)
    if args.base is not None:
        flags = args.base / f'{stage}_done.npy'
        if not flags.exists():
            return None, None
        base_done = _read_flags(flags, n)
        basefile = args.base / f'{stage}_views.npy'
        if not basefile.exists() and not base_done.any():
            return None, None
        _read_rows(basefile, (n, *ROW), np.float32)
        done &= base_done
    return sem, done


def _outputs(args, n):
    # Do not adopt an unknown cache, even if it happens to have the same layout.
    root = args.out.resolve()
    protected = [args.semantic, args.audio_root, args.weights, args.base]
    for parent in protected:
        if parent is not None and root.is_relative_to(parent.resolve()):
            raise ValueError(f'Shifted cache must be separate from {parent}')
    root.mkdir(parents=True, exist_ok=True)
    info = args.semantic / 'precision.json'
    if not info.exists() or json.loads(info.read_text(encoding='utf8')).get('manifest') != MANIFEST:
        raise ValueError('Semantic cache lacks matching precision metadata')
    identity = dict(version='recoop-shift-v1', frames=SHIFT, manifest=MANIFEST,
                    precision=hashlib.sha256(info.read_bytes()).hexdigest(),
                    checkpoints={name: sha for name, _, sha in _FILES})
    stamp = root / 'shift_identity.json'
    if stamp.exists():
        if json.loads(stamp.read_text(encoding='utf8')) != identity:
            raise ValueError('Shifted cache identity mismatch')
    else:
        if any(root.iterdir()):
            raise ValueError('Choose an empty output directory for the new shifted views')
        with stamp.open('x', encoding='utf8') as f:
            json.dump(identity, f, sort_keys=True)
    data = root / f'{args.stage}_views.npy'
    flags = root / f'{args.stage}_done.npy'
    if flags.exists():
        _read_flags(flags, n)
        if not data.is_file():
            raise ValueError('Shifted progress bitmap has no prediction file')
    if data.exists():
        _read_rows(data, (n, *ROW), np.float32)
    if data.is_symlink() or flags.is_symlink():
        raise ValueError('Shifted cache files must be local to the new output directory')
    out = np.lib.format.open_memmap(data, mode='r+' if data.exists() else 'w+',
                                    dtype=np.float32, shape=(n, *ROW))
    done = np.lib.format.open_memmap(flags, mode='r+' if flags.exists() else 'w+',
                                     dtype=np.uint8, shape=(n,))
    return out, done


def infer(args):
    if args.batch < 1 or args.workers < 1:
        raise ValueError('Batch size and workers must be positive')
    raw = args.manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError('Unexpected split manifest')
    clips = plans(json.loads(raw))[args.stage]
    n = len(clips)
    fold = 3 if args.stage == 'cal' else 4
    if (n != SIZES[args.stage] or any(c['fold'] != fold for c in clips)
            or len({c['wav'] for c in clips}) != n):
        raise ValueError('Wrong split, duplicate recording or unexpected clip count')
    sem, ready = _ready(args, n)
    if ready is None or not ready.any():
        print('Waiting for ready input rows:', args.stage, flush=True)
        return 0
    out, done = _outputs(args, n)
    source = StereoAudio(args.audio_root, args.partial)
    shifted = RotatedAudio(source)
    take = [i for i in np.flatnonzero(ready & ~done.astype(bool))
            if source.has(clips[i]['wav'])]
    print('Shift', args.stage, 'ready', len(take), 'done', int(done.sum()), 'of', n, flush=True)
    if not take:
        return 0

    torch.set_num_threads(1)
    nets = load_pair(args.weights, args.device)
    started = time.monotonic()
    with threadpool_limits(limits=1, user_api='blas'), ThreadPoolExecutor(args.workers) as pool:
        for start in range(0, len(take), args.batch):
            ix = take[start:start+args.batch]
            pair = np.stack(list(pool.map(lambda j: extract(clips[j], shifted), ix)))
            values = predict(pair, sem[ix], nets, args.device)
            out[ix] = values
            out.flush()
            done[ix] = 1
            done.flush()
            if start % (args.batch * 40) == 0 or start + len(ix) == len(take):
                rate = (start + len(ix)) / max(1e-6, time.monotonic() - started)
                print(args.stage, int(done.sum()), '/', n, round(rate, 2), 'clips/s', flush=True)
    return len(take)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('manifest', 'audio-root', 'weights', 'semantic', 'out'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--base', type=Path, help='Also require corresponding unshifted rows')
    parser.add_argument('--stage', choices=('cal', 'test'), required=True)
    parser.add_argument('--partial', action='store_true', help='Support partially received audio archives')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--device', default='cuda')
    infer(parser.parse_args())


if __name__ == '__main__':
    main()
