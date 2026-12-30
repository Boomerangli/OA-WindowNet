"""Recompute the ReCoOP paired-mixture controls using only additive per-cluster data.

python proxy/verify_proxy.py RECORD [--out NEW_DIRECTORY] [--manifest SPLIT_MANIFEST]
Requires only the standard library and NumPy. An optional manifest lets the
verifier cross-check calibration metadata without reading label files or audio.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

REFERENCES = ("Author", "Routed", "DualRange")
CANDIDATES = ("Level", "Window", "Hit", "Selected")
NAMES = REFERENCES + CANDIDATES
FULL, SHORT = POLICIES = ("full_50_frames", "official_compat")
METRICS = ("f20_pct", "doae_deg", "diste_m", "rde_ratio")
DRAWS, SEED = 2000, 202503
# Expected split from the original v1.1.0 split_manifest.json. Hash the exact
# bytes, including line endings, as in the training run's reproducibility lock.
MANIFEST = "bcaac1f948d8d38b7ac22100f8da18b57c4f380acfdc3828c0f59f114334f3bf"
ROOMS = {"sony_room23": 14, "sony_room24": 16, "tau_room2": 6, "tau_room8": 9,
         "tau_room10": 9, "tau_room15": 10, "tau_room16": 14}
KEYS = sorted(f"{room}_mix{m+1}" for room, count in ROOMS.items() for m in range(count))
# Reference-event totals (DE_TP + FN) agree across the 35 original checkpoints.
# Counts include each coincident same-class event individually.
REFS = {
    FULL: (170349, 239945, 1446, 5509, 23572, 95204, 27558, 3153, 186004, 158672, 17728, 6422, 307),
    SHORT: (166664, 234654, 1398, 5368, 23033, 93282, 26919, 3056, 182237, 155315, 17352, 6312, 294),
}
# SHA256 of the 78 x 13 untrimmed reference counts in sorted cluster order
# (little-endian int64). Cross-checked against nine archived fold4 runs.
TRUTH = "d958d7f27f54d066d60506bac3b04086613c15cb2c4d7de9a48067db915139b1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_stats(path, policy):
    with np.load(path, allow_pickle=False) as z:
        require(sorted(z.files) == ["keys", "stats"], path.name+" 压缩包内容异常")
        ids, s = z["keys"], z["stats"]
    require(ids.dtype.kind == "U" and ids.tolist() == KEYS, path.name+" 第 4 折混音簇或顺序错误")
    require(s.shape == (78, 8, 13) and s.dtype == np.float64 and
            np.isfinite(s).all() and (s >= 0).all(), path.name+" 非法统计量")
    counts, errors = s[:, :5], s[:, 5:]
    require(np.equal(counts, np.floor(counts)).all(), path.name+" 计数不是整数")
    tp, _, bad, fn, matched = counts.transpose(1, 0, 2)
    require(np.array_equal(tp + bad, matched), path.name+" TP + FP_spatial 与配对数不符")
    require((errors[:, 0] <= 180 * matched).all() and
            not np.any((matched == 0) & np.any(errors != 0, axis=1)), path.name+" 定位误差无效")
    refs = matched + fn
    require(np.array_equal(refs.sum(axis=0), REFS[policy]), path.name+" 逐类参考数不符")
    if policy == FULL:
        require(refs.sum() == 935869 and hashlib.sha256(refs.astype("<i8").tobytes()).hexdigest() == TRUTH,
                path.name+" 第 4 折逐簇参考计数不符")
    return s


def metrics(s):
    """Recompute macro metrics from [..., statistic, class] totals.

    F is twice the number of hits divided by all reference and predicted
    objects. Zero-support classes count as zero F, but have no mean errors.
    """
    tp, fp, _, fn, matches, ang, cm, rel = np.moveaxis(s, -2, 0)
    classes = (matches > 0).sum(axis=-1)
    def mean_error(total):
        averages = np.divide(total, matches, where=matches > 0, out=np.zeros_like(total))
        return averages.sum(axis=-1) / np.where(classes > 0, classes, np.nan)
    return dict(f20_pct=100 * np.mean(2 * tp / np.maximum(1, 2 * matches + fp + fn), axis=-1),
                doae_deg=mean_error(ang), diste_m=mean_error(cm) / 100,
                rde_ratio=mean_error(rel), valid_loc_classes=classes)



def csv_check(path, expected, keyfields):
    items = {tuple(str(r[k]) for k in keyfields):r for r in expected}
    require(len(items) == len(expected), "重复的待核键")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = csv.DictReader(stream)
        fields = set(expected[0])
        require(fields == set(records.fieldnames or []) and len(records.fieldnames) == len(fields),
                f"{path} 列名不符")
        for r in records:
            idx = tuple(r[k] for k in keyfields)
            require(idx in items, f"{path} 重复行或意外数据 {idx}")
            for k, target in items.pop(idx).items():
                value = r[k]
                if isinstance(target, str):
                    ok = value == target
                else:
                    ok = np.isclose(float(value), target, atol=1e-10, rtol=1e-10, equal_nan=True)
                require(ok, f"{path} {idx} {k} 实际 {value}，复算 {target}")
    require(not items, f"{path} 缺少 {len(items)} 行")



def verify_lock(folder):
    path = folder / "locked.json"
    checksum = sha(path)
    require((folder/"complete").read_text("utf8").strip() == checksum, "完成标记与冻结参数摘要不一致")
    record = json.loads(path.read_bytes())
    expected = dict(folds=[3], n_cal=5051, primary="Selected", manifest=MANIFEST)
    for field, target in expected.items():
        require(record[field] == target, f"冻结声明 {field} 不符")
    return checksum


UPSTREAM = dict(Author="out/audit", Routed="router", DualRange="router")


def load_bundle(root):
    locations = {v:root/d for v,d in UPSTREAM.items()}
    folder = root/"proxy"
    matrices, hashes, warnings = {}, {}, []
    for variant in NAMES:
        for policy in POLICIES:
            file = locations.get(variant,folder)/f"{variant}_{policy}.npz"
            s = load_stats(file,policy)
            for earlier in NAMES[:NAMES.index(variant)]:
                other = matrices[earlier,policy]
                require(np.array_equal(s[:,3]+s[:,4], other[:,3]+other[:,4]),
                        f"{policy} 的 {variant} 与 {earlier} 参考量不匹配")
                if np.array_equal(s, other):
                    warnings.append(f"{policy} 的 {variant} 与 {earlier} 全部统计相同，应记录为无变化")
            matrices[variant,policy] = s
            hashes[file.relative_to(root).as_posix()] = sha(file)
        require(np.all(matrices[variant,FULL] + 1e-8 >= matrices[variant,SHORT]),
                variant+" 兼容口径统计超过全帧口径")
    for p in POLICIES:
        window, ref = matrices["Window",p], matrices["Routed",p]
        require(np.array_equal(window[:,1]+window[:,4],ref[:,1]+ref[:,4]),
                f"Window {p} 逐簇逐类活动数与 Routed 不一致")
        require(np.array_equal(window[:,[1,3,4]],ref[:,[1,3,4]]),
                f"Window {p} 未配对或匹配数发生变化")
    return matrices, hashes, warnings



def comparisons(variant,ref,policy,a,b):
    result = []
    for k in METRICS:
        delta = a[k]-b[k]
        require(np.isfinite(delta).all(),f"{variant} 与 {ref} 的 {policy} {k} 差值含无效抽样")
        lo,hi = np.percentile(delta[1:],(2.5,97.5))
        result.append(dict(variant=variant,vs=ref,policy=policy,metric=k,diff=delta[0],
                           lower=lo,upper=hi,draws=DRAWS,seed=SEED))
    return result


def breakdown(policy, matrices):
    """Region/class point estimates, including a same-support check for localization."""
    groups = np.array([key.split("_mix")[0] for key in KEYS])
    records = {"classwise":[], "rooms":[], "leave_one_out":[]}
    for part,rows in records.items():
        for item in (range(13) if part=="classwise" else ROOMS):
            if part=="classwise":
                data = {v:s[:,:,item:item+1].sum(axis=0) for v,s in matrices.items()}
                meta = dict(class_id=item)
            else:
                keep = groups==item if part=="rooms" else groups!=item
                data = {v:s[keep].sum(axis=0) for v,s in matrices.items()}
                meta = dict(room=item, n_clusters=int(keep.sum()))
            obs = {v:metrics(s) for v,s in data.items()}
            for v in CANDIDATES:
                for ref in REFERENCES:
                    x,y = data[v],data[ref]
                    shared = (x[4]>0)&(y[4]>0)
                    shared_scores = [metrics(s[:,shared]) for s in (x,y)] if shared.any() else None
                    row = dict(variant=v,vs=ref,policy=policy,**meta,reference_events=int((x[3]+x[4]).sum()),
                               matched=int(x[4].sum()),matched_ref=int(y[4].sum()),
                               valid_loc_classes=obs[v]["valid_loc_classes"],
                               valid_loc_classes_ref=obs[ref]["valid_loc_classes"],
                               shared_loc_classes=int(shared.sum()))
                    for k in METRICS:
                        row[k],row[k+"_ref"] = obs[v][k],obs[ref][k]
                        row["diff_"+k] = obs[v][k] - obs[ref][k]
                        if k!="f20_pct":
                            row["shared_diff_"+k] = (shared_scores[0][k]-shared_scores[1][k]
                                                        if shared_scores else np.nan)
                    rows.append(row)
    return records


def recalc(matrices):
    fields = dict(summary=[],paired=[],rooms=[],leave_one_out=[],classwise=[])
    # Row zero gives the point estimate. Each bootstrap draw gives identical
    # cluster multiplicities to every model, metric and evaluation policy.
    counts = np.random.default_rng(SEED).multinomial(78,np.full(78,1/78),size=DRAWS)
    for policy in POLICIES:
        samples = {}
        study = {v:matrices[v,policy] for v in NAMES}
        for v,s in study.items():
            reps = np.einsum("nc,ckt->nkt",counts,s)
            points = metrics(np.concatenate((s.sum(axis=0,keepdims=True),reps)))
            samples[v]=points
            fields["summary"].append(dict(variant=v,policy=policy,**{k:t[0] for k,t in points.items()}))
        for v in CANDIDATES:
            for ref in REFERENCES:
                fields["paired"].extend(comparisons(v,ref,policy,samples[v],samples[ref]))
        for name,values in breakdown(policy,study).items():
            fields[name].extend(values)
    return fields



CAL_ROOMS = {"sony_room21","sony_room22", *("tau_room"+str(r) for r in [4,6,7,9,12,13,14])}


def group_sets(groups):
    require(isinstance(groups,list) and len(groups)==3 and
            all(isinstance(g,list) and len(g)>0 and all(isinstance(r,str) for r in g) for g in groups),
            "三组房间名单缺失或格式错误")
    flat=[r for g in groups for r in g]
    require(len(flat)==len(set(flat))==9 and set(flat)==CAL_ROOMS,
            "校准房间重复、跨组重叠或不属于约定的 9 间房")
    return {r:j for j,g in enumerate(groups) for r in g}


def check_pairs(plan):
    require(isinstance(plan,list) and len(plan)==5051,"混音计划长度须为 5,051")
    for i,row in enumerate(plan):
        require(isinstance(row,dict) and all(type(row.get(k)) is int and 0<=row[k]<5051
                                           for k in ("a","b")),f"第 {i} 个配对的索引无效")
        require(row["a"]!=row["b"],f"第 {i} 个配对使用了同一片段两次")
        if any(k in row for k in ("version","secondary_db","tone_db","peak_limit")):
            require(row.get("version")=="room-pair-v1" and row.get("seed")==202603
                    and row.get("secondary_db")==-3.0 and row.get("peak_limit")==.98
                    and type(row.get("tone_db")) in (float,int) and row["tone_db"] in (-1.,1.),
                    f"第 {i} 个配对的版本、种子、相对增益或滤波参数异常")
    for name in ("a","b"):
        require(sorted(r[name] for r in plan)==list(range(5051)), name+" 列不是 0–5050 的双射")
    # The sector predictors align with row i of the original calibration split.
    require(all(r["a"]==i for i,r in enumerate(plan)), "a 列不是按原始校准清单顺序排列")


def check_assignments(path,plan,assignment):
    require(sha(path)==MANIFEST, "原始划分清单的 SHA-256 不符")
    parts=json.loads(path.read_bytes())["splits"]
    clips=parts["inner_val"]+parts["inner_train"][::8]
    require(len(clips)==5051 and all(c["fold"]==3 for c in clips),"原始清单的校准折或数量有误")
    require(len({c["wav"] for c in clips})==5051,"校准清单包含重复录音")
    ids=[]
    for c in clips:
        room=f"{c['site']}_room{int(c['room'])}"
        name=f"{room}_mix{int(c['mix'])}"
        require(room in assignment and name==c["cluster_id"],"原始清单的房间或混音编号不符")
        ids.append((room,name))
    require({r for r,_ in ids}==set(assignment),"原始清单与冻结声明的房间集合不一致")
    assigned=[set() for _ in range(3)]
    counts=[0,0,0]
    tilts=dict.fromkeys(CAL_ROOMS,0)
    for i,row in enumerate(plan):
        left,right=ids[row["a"]],ids[row["b"]]
        require(left[0]==right[0] and left[1]!=right[1],f"第 {i} 个配对违反同房间不同源混音要求")
        group=assignment[left[0]]
        assigned[group].update((left[1],right[1]))
        counts[group]+=1
        tilts[left[0]]+=row.get("tone_db",0)
    require(all(assigned[i].isdisjoint(assigned[j]) for i in range(3) for j in range(i)),
            "原始混音簇跨校准分组")
    require(all(abs(x)<=1 for x in tilts.values()),"原始房间的正负频谱倾斜不平衡")
    return counts


def check_plan(root,manifest,source_dir):
    folder=root/"proxy"
    lock=json.loads((folder/"locked.json").read_bytes())
    source=lock["source"]
    groups=group_sets(lock["groups"])
    require(lock["nonoverlap"] is True,"锁文件未声明各组互不重叠")
    plan_path=folder/"mixtures.json"
    checksum=sha(plan_path)
    require(checksum==lock["plan_sha256"],"混音计划与冻结记录不符")
    plan=json.loads(plan_path.read_bytes())
    check_pairs(plan)
    warnings=[]
    require(isinstance(source,dict) and source, "缺少源码摘要字典")
    checked=[]
    for key,value in source.items():
        require(isinstance(value,str) and len(value)==64 and
                all(c in "0123456789abcdef" for c in value),str(key)+" 源码摘要无效")
        name=Path(key).name
        script=source_dir / (name if name.endswith(".py") else name+".py")
        if script.is_file():
            require(sha(script)==value,f"{name} 源码摘要不符")
            checked.append(key)
        else:
            warnings.append(f"未附 {key}，仅核对冻结记录中的摘要格式")
    frontend=folder/"frontend.json"
    if frontend.is_file():
        item=json.loads(frontend.read_bytes())
        require(item["manifest"]==MANIFEST and item["pairing"]==checksum and item["frames"]==50
                and item["seed"]==202603 and item["levels_db"]==[0,-3,3],
                "前端输入、混音计划或电平设置不匹配")
    sector=folder/"sector/spec.json"
    if sector.is_file():
        spec=json.loads(sector.read_bytes())
        require(spec["manifest"]==MANIFEST and spec["cal"]==5051 and spec["folds"]==[3]
                and group_sets(spec["group_rooms"])==groups, "方位窗口的分组或输入不符")
    if manifest is None:
        manifest=next((p for p in [root/"split_manifest.json",root/"features/split_manifest.json",
                                    folder/"split_manifest.json"] if p.is_file()),None)
    assigned = check_assignments(manifest,plan,groups) if manifest is not None else None
    return dict(plan_sha256=checksum,n_pairs=len(plan),groups=lock["groups"],assignment_checked=assigned is not None,
                group_sizes=assigned,checked_sources=checked),warnings


def verify(root,manifest=None,source_dir=None):
    root = Path(root)
    folder = root/"proxy"
    checksum = verify_lock(folder)
    matrices,hashes,warnings = load_bundle(root)
    plan, notes = check_plan(root,manifest,source_dir or Path(__file__).resolve().parent)
    warnings.extend(notes)
    fields = recalc(matrices)
    csv_check(folder/"summary.csv",fields["summary"],("variant","policy"))
    csv_check(folder/"paired.csv",fields["paired"],("variant","vs","policy","metric"))
    for file in ("summary.csv","paired.csv"):
        hashes["proxy/"+file] = sha(folder/file)
    for model,subfolder in UPSTREAM.items():
        path = root/subfolder/"summary.csv"
        if not path.is_file():
            warnings.append(f"{subfolder} 无原始总表，已从 NPZ 核算 {model}")
            continue
        with path.open(encoding="utf-8-sig",newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["variant"]==model]
        require(len(rows)==2, f"{path} 的 {model} 上游行数异常")
        for expected in fields["summary"]:
            if expected["variant"]!=model:
                continue
            found = [r for r in rows if r["policy"]==expected["policy"]]
            require(len(found)==1,f"{path} 的参考行缺失或重复")
            for key in (*METRICS,"valid_loc_classes"):
                require(np.isclose(float(found[0][key]),expected[key],atol=1e-10,rtol=1e-10),
                        f"{path} 的 {model} 原始指标不符：{key}")
        hashes[path.relative_to(root).as_posix()]=sha(path)
    require(verify_lock(folder)==checksum,"复核过程中冻结记录发生变化")
    report=dict(verified=True, plan=plan, primary="Selected", train_fold=3, train_clips=5051,
                manifest=MANIFEST, locked_sha256=checksum, hashes=hashes, warnings=warnings,
                counts={k:len(t) for k,t in fields.items()}, bootstrap_seed=SEED,
                bootstrap_draws=DRAWS, resampling_unit="recording_cluster",
                reference_counts={p:sum(REFS[p]) for p in POLICIES},
                scope="仅核对归档声明与聚合统计。计数相等不能独立证明逐帧活动或逐帧角度相同，也无法证明冻结时序或测试独立性。")
    return fields,report


def save(out, tables, report):
    out.mkdir(exist_ok=True,parents=True)
    paths = {name:out/(name+".csv") for name in tables}
    for file in (*paths.values(),out/"verification.json"):
        require(not file.exists(),f"已有 {file}，请指定新的输出目录")
    for name, table in tables.items():
        with paths[name].open("x",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=tuple(table[0]))
            writer.writeheader()
            writer.writerows(table)
    with (out/"verification.json").open("x",encoding="utf8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)


def show(tables, report):
    print("复算通过。已核对 14 份逐簇统计、14 行总表和 96 项配对差与区间。")
    print("冻结声明为第 3 折 5,051 条校准片段，主方案 Selected。三组共 9 间房，组间不重复。")
    print("混音计划的两列均是 0–5050 的排列，无自配对。Window 与 Routed 的活动计数一致。")
    if report["plan"]["assignment_checked"]:
        print("已对原始清单核查每一对的第 3 折归属、同站点、同房间、不同源混音簇及房间分组。")
    else:
        print("未提供原始划分清单，只验证索引双射与分组声明。无法独立核实各片段的房间、混音簇或组别。")
    print("已核对脚本摘要："+("、".join(report["plan"]["checked_sources"]) or "未附匹配的源码"))
    for warning in report["warnings"]:
        print("注意：" + warning)
    for p in POLICIES:
        print(f"\n{p}       F20 (%)     DOAE (°)    MAE (m)    RDE      定位类数")
        for r in tables["summary"]:
            if r["policy"]==p:
                print(f"{r['variant']:<22}"+ "".join(f"{r[k]:10.5f}" for k in METRICS)
                      +f"{r['valid_loc_classes']:5d}")
        for v in CANDIDATES:
            for ref in REFERENCES:
                def picked(group):
                    return [r for r in tables[group] if (r["policy"],r["variant"],r["vs"])==(p,v,ref)]
                for r in picked("paired"):
                    print(f"  {v:<10} − {ref:<21} {r['metric']:<10} {r['diff']:+.5f} "
                          f"[{r['lower']:+.5f}, {r['upper']:+.5f}]")
                cls = picked("classwise")
                rooms = picked("rooms")
                dropped = picked("leave_one_out")
                delta = [r["diff_f20_pct"] for r in dropped]
                print(f"  F20 提高的类别 {sum(r['diff_f20_pct']>1e-10 for r in cls)}/13，"
                      f"房间 {sum(r['diff_f20_pct']>1e-10 for r in rooms)}/7。"
                      f"留一范围 [{min(delta):+.5f}, {max(delta):+.5f}] 个百分点。")
                if v=="Selected":
                    for title,rec,field in (("类别",cls,"class_id"),("单房间",rooms,"room"),("留一",dropped,"room")):
                        print(f"  {title} ΔF20 "+"  ".join(f"{r[field]}={r['diff_f20_pct']:+.4f}" for r in rec))
    print("\nF20 差值用百分点。95% 区间基于 78 个混音簇的 2,000 次配对重采样，种子 202503。"
          "留一不重训，且留一范围并非区间估计。误差按有匹配的类别求均值，另列双方共同类别的配对差。")
    print(report["scope"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--out",type=Path,help="可选的新目录，用于保存复算总表、配对区间、逐类、分房间与留一房间结果")
    parser.add_argument("--manifest",type=Path,help="可选的原始 split_manifest.json，不打开任何标签文件")
    parser.add_argument("--source-dir",type=Path,help="可选的混音模块源码目录，默认与脚本同目录")
    args=parser.parse_args()
    tables,report=verify(args.root,args.manifest,args.source_dir)
    if args.out:
        save(args.out,tables,report)
    show(tables,report)


if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure") and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf8")
    try:
        main()
    except (ValueError,TypeError,KeyError,IndexError,OSError,csv.Error,BadZipFile) as error:
        sys.exit(f"复核失败。{error}")

