"""Download public author checkpoints through GitHub's Git LFS Batch API with SHA-256 verification."""
import argparse,hashlib,time,subprocess,urllib.request as u,urllib.parse,json,concurrent.futures as cf
from pathlib import Path

LFS="https://github.com/mohrsalt/SELD_For_Stereo_Audio.git/info/lfs/objects/batch"
items={"doa":("ec8a9154d8487c1350c7442230b53dd442d8112d1be65ee5c101b8c1370daed4",175607810),
       "sde":("c6aaf4079a7b58781462a78845875ea2b5f59f6bc72f2c20f04634325221a6f8",141485782)}
def href(oid,size):
    body=json.dumps(dict(operation='download',transfers=['basic'],objects=[dict(oid=oid,size=size)])).encode()
    req=u.Request(LFS,data=body,headers={'User-Agent':'git-lfs/3.6','Content-Type':'application/vnd.git-lfs+json','Accept':'application/vnd.git-lfs+json'})
    with u.urlopen(req,timeout=18) as r:record=json.load(r)['objects'][0]
    url=record['actions']['download']['href']
    parsed=urllib.parse.urlparse(url)
    assert record['oid']==oid and parsed.scheme=='https' and parsed.hostname.endswith('.githubusercontent.com')
    return url
def fetch(name,output):
    oid,size=items[name]
    final=output/(name+'.pth')
    if final.exists():
        assert hashlib.sha256(final.read_bytes()).hexdigest()==oid
        return
    chunk=4*1024**2
    n=(size+chunk-1)//chunk
    for attempt in range(4):
        try:
            url=href(oid,size)
        except Exception as e:
            print('LFS metadata:',type(e).__name__,flush=True)
            time.sleep(5)
            continue
        def part(i):
            lo=i*chunk
            hi=min(lo+chunk,size)-1
            path=output/(name+'-%03d.tmp'%i)
            for retry in range(3):
                available=path.stat().st_size if path.exists() else 0
                begin=lo+available
                if begin==hi+1:return
                try:
                    req=u.Request(url,headers={'Range':f'bytes={begin}-{hi}'})
                    with u.urlopen(req,timeout=38) as r:
                        if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {begin}-{hi}/{size}':raise ValueError('range')
                        with path.open('ab') as f:
                            while b:=r.read(65536):f.write(b)
                except Exception as e:
                    print('Range retry',name,i,retry,type(e).__name__,flush=True)
                    time.sleep(1+retry*3)
                if path.exists() and path.stat().st_size==hi+1-lo:return
            raise ValueError('Incomplete download')
        print('Start',name,flush=True)
        start=time.monotonic()
        with cf.ThreadPoolExecutor(max_workers=5) as pool:
            done=[pool.submit(part,j) for j in range(n)]
            for k,task in enumerate(cf.as_completed(done),1):
                if k%5==0:print(name,k,n,round(time.monotonic()-start,1),flush=True)
        if not all(t.exception() is None for t in done):continue
        data=b''.join((output/(name+'-%03d.tmp'%i)).read_bytes() for i in range(n))
        if hashlib.sha256(data).hexdigest()!=oid:raise ValueError('Checkpoint checksum mismatch')
        final.write_bytes(data)
        print('VERIFIED',name,oid,flush=True)
        return
    raise RuntimeError(name+' download incomplete')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    root=parser.parse_args().directory
    root.mkdir(exist_ok=True,parents=True)
    for name in items:fetch(name,root)
