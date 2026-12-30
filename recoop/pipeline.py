"""ReCoOP paired inference and fold3-only calibration, with streaming cache support.

See README for the canonical v1.1.0 command. Source paths can be read-only.
The scratch and report directories must be specific to this run.
"""
from pathlib import Path
import argparse,hashlib,sys,json,subprocess,time
import numpy as np
from checkpoints import _FILES, _verify

MANIFEST = 'bcaac1f948d8d38b7ac22100f8da18b57c4f380acfdc3828c0f59f114334f3bf'
STAGES = ('cal', 'test')

def run(script,*args):
    print(time.strftime("%H:%M:%S"),script,*args,flush=True)
    subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(script)),*map(str,args)],check=True)
def file_hash(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def _publish(path, text):
    pending = path.with_name(path.name + '.tmp')
    pending.write_text(text, encoding='utf-8')
    pending.replace(path)


def _pair_ready(root, stream):
    # The source may be read-only. A marker alone never authorizes a load.
    for name, size, _ in _FILES:
        path = root / name
        got = path.stat().st_size if path.is_file() else 0
        if got < size and stream and not (root / 'verified').exists():
            return False
        if got != size:
            raise ValueError(f'{path}: expected {size} bytes, found {got}')
    for name, size, digest in _FILES:
        _verify(root / name, size, digest)
    return True


def _progress(root, stage, n, views=False):
    flags = root / f'{stage}_done.npy'
    data = root / (stage + ('_views.npy' if views else '.npy'))
    if data.exists():
        array = np.load(data, mmap_mode='r', allow_pickle=False)
        shape = (n, 2, 50, 13, 5) if views else (n, 50, 1536)
        dtype = np.float32 if views else np.float16
        if array.shape != shape or array.dtype != dtype or not array.flags.c_contiguous:
            raise ValueError(f'Incompatible cache array: {data}')
    if not flags.exists():
        return np.zeros(n, dtype=bool)
    done = np.load(flags, allow_pickle=False)
    if done.shape != (n,) or done.dtype != np.uint8 or (done > 1).any():
        raise ValueError(f'Invalid cache flags: {flags}')
    if done.any() and not data.is_file():
        raise ValueError(f'Flags without cache data: {data}')
    return done.astype(bool)


def _completion(path, complete):
    if path.is_file():
        if path.read_text(encoding='utf-8').strip() != MANIFEST or not complete:
            raise ValueError(f'Inconsistent completion marker: {path}')
    elif complete:
        # A process can stop after flushing the final row but before the marker.
        _publish(path, MANIFEST)


def _identity(a, sem, views):
    precision = a.cache / 'precision.json'
    if precision.is_file():
        report = json.loads(precision.read_text(encoding='utf-8'))
        if (report.get('manifest') != MANIFEST or not .985 < report.get('mean_cosine', 0) < 1.001
                or not .93 < report.get('min_cosine', 0) < 1.001):
            raise ValueError('Incompatible semantic cache precision record or manifest')
    elif sem.any():
        raise ValueError('Semantic rows lack their precision/manifest record')
    if (views & ~sem).any():
        raise ValueError('Predicted rows without matching semantic cache rows')
    _completion(a.cache / 'complete', bool(sem.all()))
    identity = dict(protocol='recoop-mirror-v1', manifest=MANIFEST,
                    semantic_precision=file_hash(precision) if precision.is_file() else None,
                    checkpoints={name: sha for name, _, sha in _FILES})
    stamp = a.folder / 'view_identity.json'
    if stamp.is_file():
        if json.loads(stamp.read_text(encoding='utf-8')) != identity:
            raise ValueError('Prediction cache manifest, precision record or checkpoint changed')
    elif views.any():
        raise ValueError('Unidentified prediction cache. Use a fresh --folder, keeping --cache.')
    _completion(a.folder / 'views-complete', bool(views.all()))
    return identity


def _frozen(folder, cal_complete):
    path = folder / 'frozen.json'
    if not path.is_file():
        return False
    lock = json.loads(path.read_text(encoding='utf-8'))
    if (not cal_complete or lock.get('manifest') != MANIFEST or lock.get('folds') != [3]
            or lock.get('cal_views') != file_hash(folder / 'cal_views.npy')
            or lock.get('model_sha256') != file_hash(folder / 'fitted.joblib')):
        raise ValueError('Frozen model and calibration cache do not match')
    return True


def _due(done, pending, ncal, minimum):
    # Trigger at the batch minimum, or when the remaining work can finish
    # a stage. A previously cached row is not evidence that its WAV is local.
    if not pending.any():
        return False
    can_finish = done | pending
    return (pending.sum() >= minimum or can_finish.all()
            or (pending[:ncal].any() and can_finish[:ncal].all()))


def _process(a, audio, plans_):
    ncal = len(plans_['cal'])
    ordered = plans_['cal'] + plans_['test']
    opt = ['--partial'] if a.stream else []
    verified = False
    fit_verified = False
    previous = None
    fit_args = ('--folder',a.folder,'--manifest',a.manifest,'--data-root',a.data_root)
    while True:
        # If the last package is published during a scan, refresh again next
        # iteration rather than considering a just-arrived file to be missing.
        final_audio = not a.stream or (a.audio_root / 'archive_verified').is_file()
        audio.refresh()
        sem = np.concatenate([_progress(a.cache, k, len(plans_[k])) for k in STAGES])
        have = np.concatenate([_progress(a.folder, k, len(plans_[k]), True) for k in STAGES])
        identity = _identity(a, sem, have)
        if previous is not None:
            job, old = previous
            if job == 'fit':
                if not (a.folder / 'frozen.json').is_file():
                    raise RuntimeError('Fitting did not publish a model')
            elif (sem if job == 'semantic' else have).sum() <= old:
                raise RuntimeError(f'No progress from {job} worker. Check WAV inventory and cache paths.')
            previous = None
        cal_done = bool(have[:ncal].all())
        if cal_done and not (a.folder / 'frozen.json').is_file():
            run('evaluate.py', *fit_args, '--stage', 'fit')
            previous = ('fit', 0)
            continue
        if (a.folder / 'frozen.json').is_file():
            if not fit_verified or (have.all() and final_audio):
                fit_verified = _frozen(a.folder, cal_done)
            if a.only_fit:
                return
            if have.all() and final_audio:
                run('evaluate.py', *fit_args, '--stage', 'test')
                print('COMPLETE', time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
                return

        available = np.fromiter((audio.has(c['wav']) for c in ordered), bool, count=len(ordered))
        need_sem = available & ~sem
        need_view = available & sem & ~have
        def split_count(array):
            return [int(array[:ncal].sum()), int(array[ncal:].sum())]
        print(time.strftime('%H:%M:%S'), 'ready', split_count(available), 'embedded', split_count(sem),
              'inferred', split_count(have), 'pending', int(need_sem.sum()), int(need_view.sum()), flush=True)

        if final_audio and ((~available) & ~have).any():
            raise ValueError('Audio marked complete but a required WAV is missing')
        if (a.stream or sem.all()) and _due(have, need_view, ncal, 128):
            verified = verified or _pair_ready(a.weights, a.stream)
            if verified:
                stamp = a.folder / 'view_identity.json'
                if not stamp.exists():
                    _publish(stamp, json.dumps(identity, sort_keys=True))
                run('views.py','--manifest',a.manifest,'--audio-root',a.audio_root,'--semantic',a.cache,
                    '--weights',a.weights,'--out',a.folder,*opt)
                previous = ('views', int(have.sum()))
                continue
        if _due(sem, need_sem, ncal, 180):
            if a.stream and not a.sem_weights.is_file() and not (a.sem_weights/'complete').is_file():
                time.sleep(12)
                continue
            run('make_semantic.py','--manifest',a.manifest,'--audio-root',a.audio_root,
                '--weights',a.sem_weights,'--out',a.cache,*opt)
            previous = ('semantic', int(sem.sum()))
            continue
        if not a.stream:
            raise ValueError('Incomplete input')
        time.sleep(25)

def main():
    p=argparse.ArgumentParser()
    for flag in ('data-root','audio-root','manifest','weights','sem-weights','cache','folder'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--stream',action='store_true',help='Wait for selected audio packages with per-record CRCs and an archive_verified inventory marker')
    p.add_argument('--only-fit',action='store_true',help='Stop before opening any fold4 labels')
    a=p.parse_args()
    a.folder.mkdir(exist_ok=True,parents=True)
    a.cache.mkdir(exist_ok=True,parents=True)
    if a.cache.resolve() == a.folder.resolve():raise ValueError('--cache and --folder must be different')
    if file_hash(a.manifest)!=MANIFEST:raise ValueError('Mismatched split file')
    if not a.stream and (a.audio_root/'stereo_dev.zip').exists():
        with (a.audio_root/'stereo_dev.zip').open('rb') as f:
            if hashlib.file_digest(f,'md5').hexdigest()!='801ce0507b57316f9dc2d886847d17c9':raise RuntimeError('Archive mismatch')
    from wav_archive import StereoAudio
    from make_semantic import plans
    audio=StereoAudio(a.audio_root,partial=a.stream)
    plans_=plans(json.loads(a.manifest.read_text()))
    if len(plans_['cal'])!=5051 or len(plans_['test'])!=13786:raise ValueError('Unexpected split sizes')
    _process(a,audio,plans_)
if __name__=='__main__':main()
