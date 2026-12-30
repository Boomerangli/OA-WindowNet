"""Retrieve only the audio encoder from the author's full archive and verify its ZIP CRCs."""
import os,subprocess as sp,io,time,struct,zipfile,hashlib,concurrent.futures as cf,zlib
from pathlib import Path
from describe_op import Descriptor
import numpy as np

URL='https://one-peace-shanghai.oss-accelerate.aliyuncs.com/one-peace.pt'
LENGTH=15556854388
EA='6D40078154FCC32B4DED6942F2FF3596-400'
ROOT=Path('audio_tensors')
ROOT.mkdir(exist_ok=True)

def get(start,end):
    size=end+1-start
    for attempt in range(5):
        r=sp.run(['curl','-sfSL','--max-filesize',str(size),'--connect-timeout','12','--max-time','150',
            '--range',f'{start}-{end}','-H',f'If-Match: "{EA}"',URL],stdout=sp.PIPE,stderr=sp.PIPE)
        if r.returncode==0 and len(r.stdout)==size:return r.stdout
        print('Retry',start,end,r.returncode,len(r.stdout),r.stderr[:100],flush=True)
        time.sleep(3+attempt*3)
    raise RuntimeError('Range download incomplete')

tail=get(LENGTH-230000,LENGTH-1)
class Tail(io.BytesIO):
    def tell(self):return super().tell()+LENGTH-len(tail)
    def seek(self,n,w=0):
        if w==0:n-=LENGTH-len(tail)
        return super().seek(n,w)+LENGTH-len(tail)
with zipfile.ZipFile(Tail(tail)) as z:
    archive={r.filename:r for r in z.infolist()}
data_entry=archive['archive/data.pkl']
prefix=get(0,data_entry.file_size+255)
h=struct.unpack_from('<4sHHHHHIIIHH',prefix,data_entry.header_offset)
start=data_entry.header_offset+30+h[9]+h[10]
assert data_entry.compress_type==0
meta=prefix[start:start+data_entry.file_size]
Path('data-info.bin').write_bytes(meta)
assert zlib.crc32(meta)==archive['archive/data.pkl'].CRC
d=Descriptor(io.BytesIO(meta)).load()['model']
pick={}
for k,v in d.items():
    if k.startswith(('encoder_wrapper.audio_adapter.','encoder_wrapper.fusion_model.','audio_proj.')) and not any(s in k for s in ['text_','image_']):
        name='archive/data/'+v['storage'][1]
        info=archive[name]
        assert info.compress_type==0 and v['offset']==0
        assert info.file_size==v['storage'][3]*(8 if v['storage'][0]=='LongStorage' else 4)
        pick[k]=(info,v)
groups=[]
for key,(r,v) in sorted(pick.items(),key=lambda o:o[1][0].header_offset):
    a=r.header_offset;b=a+r.file_size+255
    if not groups or a>groups[-1][1]+1000000 or b-groups[-1][0]>48000000:
        groups.append([a,b,[key]])
    else:
        groups[-1][1]=b
        groups[-1][2].append(key)
print('Tensors / requests / GB',len(pick),len(groups),sum((b-a) for a,b,_ in groups)/1e9,flush=True)
def run(g):
    a,b,names=g
    if all((ROOT/(name+'.npy')).exists() for name in names):return 0
    buf=get(a,min(b,LENGTH-1))
    for name in names:
        r,v=pick[name]
        h=r.header_offset-a
        assert buf[h:h+4]==b'PK\x03\x04'
        fileN,extra=struct.unpack_from('<HH',buf,h+26)
        p=h+30+fileN+extra
        chunk=memoryview(buf)[p:p+r.file_size]
        assert len(chunk)==r.file_size and zlib.crc32(chunk)==r.CRC,name
        tp=np.dtype('<i8' if v['storage'][0]=='LongStorage' else '<f4')
        data=np.ndarray(v['shape'],tp,buffer=chunk,strides=tuple(tp.itemsize*i for i in v['stride']))
        target=ROOT/(name+'.npy')
        with target.with_suffix('.part').open('wb') as f:np.save(f,data,allow_pickle=False)
        target.with_suffix('.part').replace(target)
    return b-a+1
t0=time.time()
with cf.ThreadPoolExecutor(5) as pool:
    size=0
    for n,f in enumerate(cf.as_completed([pool.submit(run,g) for g in groups]),1):
        size+=f.result()
        if n%20==0:print(n,len(groups),round(size/1e6,1),'MB',round(size/1e6/(time.time()-t0),2),'MB/s',flush=True)
assert len(list(ROOT.glob('*.npy')))==len(pick)
print('Complete',time.time()-t0,flush=True)
ROOT.joinpath('complete').write_text(EA)
