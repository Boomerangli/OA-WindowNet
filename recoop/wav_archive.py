"""Read each completed WAV from the Zenodo recording archive, with CRC checks."""
from pathlib import Path
import os,struct,zlib
import numpy as np
import threading
import io
import soundfile as sf

class StereoAudio:
    def __init__(self,root,partial=False):
        self.root=Path(root)
        # Match stereo_seld.features and the split manifest. Never mix an
        # extracted tree with older clips/ZIP files in the same data root.
        self.extracted=(self.root/'stereo_dev').is_dir()
        self.partial=partial
        self.chunk=16*1024*1024
        self.archive=self.root/'stereo_dev.zip'
        self.entries={}
        self.volumes={}
        self.read_volumes=set()
        self.pos=0
        self.handle=threading.local()
        self.refresh()
    def refresh(self):
        if self.extracted:
            return 0
        if (self.root/'parts').is_dir():
            for path in sorted((self.root/'parts').glob('*.clips')):
                if path in self.read_volumes:continue
                with path.open('rb') as f:
                    while True:
                        header=f.read(30)
                        if not header:break
                        h=struct.unpack('<4sHHHHHIIIHH',header)
                        assert h[0]==b'PK\x03\x04' and h[2]==0 and h[3] in (0,8)
                        name=f.read(h[9]).decode('utf-8')
                        assert name not in self.entries and name.endswith('.wav')
                        start=f.tell()+h[10]
                        self.entries[name]=(start,h[7],h[3],h[6])
                        self.volumes[name]=path
                        f.seek(start+h[7])
                self.read_volumes.add(path)
            return len(self.entries)
        if self.archive.exists():
            all_bytes=self.archive.stat().st_size
            if self.partial:
                i=0
                while (self.root/f'done{i}').is_file():i+=1
                all_bytes=min(all_bytes,i*self.chunk)
            with self.archive.open('rb') as f:
                while self.pos+30<=all_bytes:
                    f.seek(self.pos)
                    h=struct.unpack('<4sHHHHHIIIHH',f.read(30))
                    if h[0] in (b'PK\x01\x02',b'PK\x05\x06'):break
                    assert h[0]==b'PK\x03\x04' and h[2]==0 and h[3] in (0,8),h
                    name=f.read(h[9]).decode('utf-8')
                    start=self.pos+30+h[9]+h[10]
                    end=start+h[7]
                    if end>all_bytes:break
                    if name.endswith('.wav'):
                        self.entries[name]=(start,h[7],h[3],h[6])
                    self.pos=end
            return len(self.entries)
        return 0
    def has(self,wav):
        return wav in self.entries or (self.root/wav).is_file()
    def load(self,wav):
        if wav in self.entries:
            offset,n,method,crc=self.entries[wav]
            with self.volumes.get(wav,self.archive).open('rb') as f:
                f.seek(offset)
                data=f.read(n)
            if method==8:data=zlib.decompress(data,-15)
            if zlib.crc32(data)!=crc:raise ValueError('WAV checksum '+wav)
            src=io.BytesIO(data)
        else:src=self.root/wav
        s,r=sf.read(src,dtype='float32',always_2d=True)
        assert s.shape==(120000,2) and r==24000
        return np.ascontiguousarray(s.T)
