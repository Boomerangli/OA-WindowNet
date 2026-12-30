"""用公开标注和随包的匿名逐帧预测重算四种配置。仅依赖 NumPy，无需下载音频。"""
import argparse
import csv
import hashlib
import io
import json
from array import array
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import numpy as np

from recoop.recmetrics import Truth, score_arrays, _fold

ROOT=Path(__file__).resolve().parent
COMBINATIONS={
    'Window':('proxy','angle_window','distance_routed'),
    'Routed':('router','angle_base','distance_routed'),
    'TAWLOnly':('tawl_only','angle_window','distance_full'),
    'Track':('motion','angle_base','distance_full'),
}

def require(test,detail):
    if not test:
        raise ValueError(detail)

def load_reference(folder, index):
    """从官方 metadata_dev.zip 或解压目录加载 fold4，保留原标注顺序。"""
    dirs=folder.is_dir()
    if not dirs:
        require(folder.is_file(),'请通过 --metadata 指定 metadata_dev.zip 或解压后的目录')
        with ZipFile(folder) as z:
            cache={}
            for item in z.infolist():
                parts=PurePosixPath(item.filename).parts
                if len(parts)<2 or not parts[-2].startswith('dev-test-') or not parts[-1].endswith('.csv'):
                    continue
                key='metadata_dev/'+'/'.join(parts[-2:])
                require(key not in cache and item.file_size<5_000_000,'标注重复或异常 '+key)
                cache[key]=z.read(item)
    else:
        base=folder/'metadata_dev' if (folder/'metadata_dev').is_dir() else folder
    labels,clusters=np.unique([c for _,c in index],return_inverse=True)
    require(len(labels)==78,'混音簇个数不符')
    stop=np.zeros(len(index),np.int32)
    cells,az,cm=array('i'),array('d'),array('d')
    for i,(name,_) in enumerate(index):
        rel=PurePosixPath(name)
        require(len(rel.parts)==3 and '..' not in rel.parts and rel.parts[0]=='metadata_dev','无效标注路径')
        if dirs:
            data=base.joinpath(*rel.parts[1:]).read_bytes()
        else:
            require(name in cache,'标注缺失 '+name)
            data=cache[name]
        reader=csv.reader(io.StringIO(data.decode('utf-8-sig')))
        next(reader,None)
        for row in reader:
            if not row:continue
            t,k=int(row[0]),int(row[1])
            require(t>=0 and 0<=k<13,'标签超出范围')
            stop[i]=max(stop[i],t)
            if t<50:
                cells.append((i*50+t)*13+k)
                az.append(float(row[3]));cm.append(float(row[4]))
    order=np.argsort(np.asarray(cells),kind='stable')
    cells=np.asarray(cells)[order]
    mask=(cells//13)%50<stop[cells//650]
    require(len(cells)==935869 and mask.sum()==915884,'标注数量不符，请使用 v1.1.0')
    return Truth(labels,clusters,stop,cells,_fold(np.asarray(az)[order]),np.asarray(cm)[order],mask)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT/'逐帧复算')
    a=p.parse_args()
    require(not (a.out.resolve()==ROOT/'recoop_results' or a.out.resolve().is_relative_to((ROOT/'recoop_results').resolve())),'输出目录不能覆盖随包统计')
    base=ROOT/'predictions'
    manifest=json.loads((base/'index.json').read_bytes())
    for name in ['fold4.tsv','fold4.npz']:
        require(hashlib.sha256((base/name).read_bytes()).hexdigest()==manifest['sha256'][name],'文件变化 '+name)
    idx=[row.split('\t') for row in (base/'fold4.tsv').read_text('utf8').splitlines()]
    require(len(idx)==13786 and len({s for s,_ in idx})==len(idx),'索引错误')
    with np.load(base/'fold4.npz',allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    cells=data['indices']
    shape=(len(idx),50,13)
    require(len(cells)==759282 and np.all(np.diff(cells)>0) and 0<=cells[0]<cells[-1]<np.prod(shape),'活动索引错误')
    active=np.zeros(shape,bool);active.flat[cells]=True
    angle=np.zeros(shape,np.float32);distance=np.zeros(shape,np.float32)
    gt=load_reference(a.metadata,idx)
    print('标注已核对。开始按片段、帧和类别重新匹配。')
    report=[]
    for model,(folder,angkey,distkey) in COMBINATIONS.items():
        angle.flat[cells]=data[angkey]
        distance.flat[cells]=data[distkey].astype(np.float64)/100.
        for policy in ('official_compat','full_50_frames'):
            name=model+'_'+policy+'.npz'
            keys,stats=score_arrays(gt,active,angle,distance,policy)
            with np.load(ROOT/'recoop_results'/folder/name,allow_pickle=False) as old:
                np.testing.assert_array_equal(keys,old['keys'])
                np.testing.assert_allclose(stats,old['stats'],rtol=1e-12,atol=1e-10)
            tp,fp,bad,fn,matched,ae,de,re=stats.sum(0)
            f20=100*(tp/(tp+bad+0.5*(fp+fn))).mean()
            row=[model,policy,int(tp.sum()),float(f20),float((ae/matched).mean()),float((de/matched).mean()/100),float((re/matched).mean())]
            report.append(row)
            print(model,policy,'F1=%.5f%%, DOAE=%.5f, MAE=%.5f, RDE=%.5f'%tuple(row[3:]))
    a.out.mkdir(parents=True,exist_ok=True)
    dest=a.out/'逐帧复算.csv'
    stream=io.StringIO(newline='')
    writer=csv.writer(stream)
    writer.writerow(['模型','计分口径','联合命中','F1(%)','DOAE(度)','MAE(m)','RDE'])
    writer.writerows(report)
    buf=stream.getvalue().encode('utf-8-sig')
    if dest.exists():
        require(dest.read_bytes()==buf,'已有结果不同，请指定新 --out')
    else:
        with dest.open('xb') as f:f.write(buf)
    print('已核实四种配置、两种口径的 78 × 8 × 13 逐簇统计。')
if __name__=='__main__':
    main()
