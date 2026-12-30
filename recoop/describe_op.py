"""Inspect tensor metadata only, without resolving arbitrary pickle globals."""
from collections import OrderedDict, Counter
import pickle,json,io,zipfile
from pathlib import Path
class Descriptor(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('collections','OrderedDict'): return OrderedDict
        if (module,name)==('torch._utils','_rebuild_tensor_v2'):
            return lambda s,o,shape,stride,*args:dict(storage=s,offset=o,shape=shape,stride=stride)
        if module=='torch' and name in ('LongStorage','FloatStorage'):return name
        raise ValueError((module,name))
    def persistent_load(self,ref):
        if ref[0]!='storage':raise ValueError
        return tuple(ref[1:])
p=Path(__file__).resolve().parent
if __name__=='__main__':
    d=Descriptor(io.BytesIO((p/'data-info.bin').read_bytes())).load()
    print(d.keys())
    print(d['cfg'].keys())
    m=d['model']
    (p/'weights.json').write_text(json.dumps(m))
    (p/'modelcfg.json').write_text(json.dumps(d['cfg']['model'],indent=2))
    print(len(m))
    print([(k,v['shape']) for k,v in m.items() if k.startswith('encoder_wrapper.fusion_model.layers.0.') or k.startswith('audio_proj')])
    print(list(m)[-12:])
