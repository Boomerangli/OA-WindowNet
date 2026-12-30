"""Rebuild the same controlled mixtures and extract the existing seven-channel input."""
import argparse,numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
from pathlib import Path
from make_proxy import sha,safe_file,msg,calibrated_data
from stereo_seld.features import extract_7ch_features
from augment import mix,make_plan
from wav_archive import StereoAudio
import json
def run(a):
    plan=json.loads((a.out/'mixtures.json').read_bytes())
    spec=json.loads((a.out/'frontend.json').read_bytes())
    assert sha(a.out/'mixtures.json')==spec['pairing']
    assert sha(Path(__file__).with_name('augment.py'))==spec['augmentation']
    clips=calibrated_data(a)['cal']
    assert plan==make_plan(clips,seed=spec['seed'])
    wave=StereoAudio(a.audio_root if a.audio_root is not None else a.work,partial=True)
    path=a.work/'mix_x.npy'
    if path.is_file() and (a.out/'mix_x.json').is_file():
        assert sha(path)==json.loads((a.out/'mix_x.json').read_bytes())['array']
        return
    y=np.lib.format.open_memmap(path.with_suffix('.part'),mode='w+',shape=(5051,7,251,64),dtype='float32')
    def one(k):
        row=plan[k]
        return extract_7ch_features(mix(wave.load(clips[row['a']]['wav']),wave.load(clips[row['b']]['wav']),row))
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=a.workers) as pool:
        y[0]=one(0)
        for start in range(1,len(y),32):
            sl=range(start,min(len(y),start+32))
            features=np.stack(list(pool.map(one,sl)))
            assert np.isfinite(features).all()
            y[start:start+len(sl)]=features
            if start%512==1:msg('mixed inputs',start+len(sl),len(y))
    y.flush();del y
    path.with_suffix('.part').replace(path)
    safe_file(a.out/'mix_x.json',dict(array=sha(path),shape=[5051,7,251,64],plan=spec['pairing']))
    msg('mixture spatial inputs ready')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['work','manifest','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--audio-root',type=Path,help='Same root used by make_proxy (defaults to --work)')
    run(p.parse_args())
