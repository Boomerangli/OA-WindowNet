"""从随包混音簇统计复算 OA-WindowNet 本地对照、双模块消融与配对区间。

在源码包根目录运行 python reproduce_tables.py。只需 Python 3.10+ 和 NumPy。
不读取音频、标签、模型权重或逐帧预测，不启动训练、推理或网络请求。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import zipfile

try:
    import numpy as np
except ImportError:
    raise SystemExit("未找到 NumPy。请在已安装 NumPy 的 Python 3.10 或更高版本环境中运行。")


HERE = Path(__file__).resolve().parent
ENGINE = Path("stats/tawl_only/tawl_stats.py")
RECORD = Path("recoop_results")
POLICY = {"official_compat": "基线兼容（论文）", "full_50_frames": "完整 50 帧复核"}
NAMES = {"Author": "ReCoOP 基线模型", "Window": "OA-WindowNet 完整模型",
         "Routed": "仅重叠感知测距", "TAWLOnly": "仅方位窗口", "Track": "两个模块均关闭"}
EFFECTS = {
    "Window-Author": "完整模型相对基线",
    "Track-Author": "共同处理流程相对基线",
    "Routed-Author": "仅重叠感知测距相对基线",
    "TAWLOnly-Author": "仅方位窗口相对基线",
    "Window-Routed": "开启 OADE 时增加 TAWL",
    "Window-TAWLOnly": "开启 TAWL 时增加 OADE",
    "TAWLOnly-Track": "关闭 OADE 时增加 TAWL",
    "Routed-Track": "关闭 TAWL 时增加 OADE",
    "Window-Track": "同时增加两个模块",
    "Window-Routed-TAWLOnly+Track": "两个模块的交互效应",
    "OADE_main": "OADE 平均主效应",
    "TAWL_main": "TAWL 平均主效应",
}
UNITS = {"f20_pct": "F1（百分点）", "doae_deg": "方位误差（度）",
         "diste_m": "绝对距离误差（米）", "rde_ratio": "相对距离误差（比值）",
         "tp": "联合命中（事件帧）"}
TOL = 1e-8


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load_engine(root):
    path = root / ENGINE
    check(path.is_file(), f"缺少随包计分模块 {ENGINE.as_posix()}，请先完整解压源码包。")
    spec = importlib.util.spec_from_file_location("tawl_stats", path)
    module = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old
    check(tuple(module.CELLS) == ("Track", "Routed", "TAWLOnly", "Window"),
          "计分模块的四格顺序与本脚本不一致。")
    return module


def read_inputs(record, engine, policy, expected_keys, hashes):
    raw = {}
    for arm, directory in {"Author":"out/audit", **{a:v[0] for a,v in engine.CELLS.items()}}.items():
        path = record / directory / f"{arm}_{policy}.npz"
        name = path.relative_to(record).as_posix()
        check(path.is_file(), f"缺少逐簇统计 recoop_results/{name}。")
        ids, data = engine.read_npz(path, policy)
        if expected_keys is None:
            expected_keys = ids
        check(np.array_equal(ids, expected_keys), f"混音簇身份不一致，无法配对。请检查 {name}。")
        raw[arm] = data
        hashes[name] = engine.filehash(path)
    ref = raw["Author"]
    for arm, data in raw.items():
        check(np.array_equal(data[:,3]+data[:,4], ref[:,3]+ref[:,4]),
              f"{arm} 的逐类、逐簇参考数与原版不同。")
    for arm in engine.CELLS:
        check(np.array_equal(raw[arm][:, (1,3,4)], raw["Track"][:, (1,3,4)]),
              f"{arm} 与双关闭组的未配对数或配对数不同。")
    for a,b in (("Track","Routed"), ("TAWLOnly","Window")):
        check(np.allclose(raw[a][:,5], raw[b][:,5], atol=TOL, rtol=0),
              f"{a} 和 {b} 的逐簇方位误差总和不一致。")
    return raw, expected_keys


def present(value, places=5, signed=False):
    if value == "" or not np.isfinite(value):
        return "无配对"
    return format(value, ("+" if signed else "") + f".{places}f")


def paired_row(engine, samples):
    lo, hi, valid = engine.interval(samples)
    return dict(diff=float(samples[0]), lower=lo, upper=hi, valid_draws=valid)


def compute(record, engine):
    # 每一行抽样权重代表一次有放回的整簇抽样。第零行给出未重采样点估计。
    n, b = engine.N, engine.B
    rng = np.random.default_rng(engine.SEED)
    weights = np.vstack((np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=b)))
    hashes, levels, effects = {}, {}, {}
    by_class, local, grid = [], [], []
    expected_keys = None
    for policy, cn in POLICY.items():
        raw, expected_keys = read_inputs(record, engine, policy, expected_keys, hashes)
        scores = {}
        for arm in NAMES:
            totals = (weights @ raw[arm].reshape(n,-1)).reshape(b+1,8,13)
            agg, each = engine.scores(totals)
            scores[arm] = agg
            counts = engine.counts(totals[0].sum(axis=1))
            levels[policy, arm] = {**counts, **{k:float(agg[k][0]) for k in engine.METRICS}}
            for c, sound in enumerate(engine.SOUNDS):
                num = engine.counts(totals[0, :, c])
                by_class.append({
                    "口径":cn, "配置":arm, "类别编号":c, "声音":sound,
                    "参考事件帧":num["ground_truth"], "预测事件帧":num["predicted"],
                    "配对数":num["matched"], "联合命中":num["tp"],
                    **{UNITS[m].replace("百分点","%"):present(each[m][0,c],8)
                       for m in engine.METRICS},
                })
        for arm in engine.CELLS:
            for key in UNITS:
                diff = scores[arm][key]-scores["Author"][key]
                effects[policy,arm+"-Author",key] = paired_row(engine, diff)
        for effect in engine.effects(policy, scores):
            effects[policy,effect["contrast"],effect["metric"]] = {
                k:effect[k] for k in ("diff","lower","upper","valid_draws")}
        for name in NAMES:
            vals = levels[policy,name]
            row = {"口径":cn, "方案":NAMES[name], "记录名":name,
                   "F1（%）":present(vals["f20_pct"]), "方位误差（度）":present(vals["doae_deg"]),
                   "绝对距离误差（米）":present(vals["diste_m"]),
                   "相对距离误差":present(vals["rde_ratio"]),
                   "联合命中":vals["tp"], "配对数":vals["matched"],
                   "预测事件帧":vals["predicted"], "参考事件帧":vals["ground_truth"]}
            if name in ("Author", "Window"):
                local.append({**row, "相对基线F1变化（百分点）":
                              present(vals["f20_pct"]-levels[policy,"Author"]["f20_pct"],5,True)})
            if name in engine.CELLS:
                _, oade, tawl = engine.CELLS[name]
                delta = scores[name]["f20_pct"]-scores["Window"]["f20_pct"]
                lo,hi,_ = engine.interval(delta)
                grid.append({"口径":cn, "OADE":("关","开")[oade], "TAWL":("关","开")[tawl],
                             **{k:v for k,v in row.items() if k!="口径"},
                             "相对完整模型F1变化（百分点）":present(delta[0],5,True),
                             "变化95%区间下限":present(lo,5,True),
                             "变化95%区间上限":present(hi,5,True)})
    pairs = []
    for policy,cn in POLICY.items():
        for effect, description in EFFECTS.items():
            for key,unit in UNITS.items():
                r = effects[policy,effect,key]
                pairs.append({"口径":cn, "比较":description, "差值方向":effect, "指标":unit,
                              "点估计":present(r["diff"],9,True),
                              "95%下限":present(r["lower"],9,True),
                              "95%上限":present(r["upper"],9,True),
                              "有效抽样次数":r["valid_draws"], "抽样次数":b, "种子":engine.SEED})
    return levels, effects, hashes, (local,grid,pairs,by_class)


def verify_saved(record, engine, levels, effects):
    """只在复算完成后读取已有 CSV，避免把参考答案当作计算输入。"""
    checked = {}
    def compare(filename, value, archived):
        err = abs(float(value)-float(archived))
        check(err < TOL, f"与 {filename} 的记录不一致，绝对差为 {err:.3g}。")
        r = checked.setdefault(filename, dict(values=0,max_error=0.0))
        r["values"] += 1
        r["max_error"] = max(r["max_error"], err)
    for folder in ("out/audit","motion","router","proxy","tawl_only","router_analysis","proxy_analysis"):
        for filename in ("summary.csv", "paired.csv"):
            path = record / folder / filename
            if not path.is_file():
                continue
            name = path.relative_to(record).as_posix()
            for r in engine.read_tables(path):
                policy, arm = r["policy"],r["variant"]
                if policy not in POLICY or arm not in NAMES:
                    continue
                if filename == "summary.csv":
                    for metric in engine.METRICS:
                        compare(name, levels[policy,arm][metric],r[metric])
                elif r["metric"] in engine.METRICS:
                    key = (policy, arm+"-"+r["vs"], r["metric"])
                    if key in effects:
                        for field in ("diff", "lower", "upper"):
                            compare(name,effects[key][field],r[field])
    return checked


def explain(engine, levels, effects, checks):
    lines = ["OA-WindowNet 实验结果复算", "",
             "表 1 给出 ReCoOP 基线模型与完整模型的本地同口径结果，表 2 给出双模块消融。",
             "OADE 表示重叠感知测距，TAWL 表示方位窗口。四格共用双视角、声学回归与轨迹平滑。",
             "Track 关闭两个模块。Author 为同条件复测的 ReCoOP 基线，不参与二因子计算。",
             "TAWLOnly 是事后补充的对照，沿用 Track 的活动和距离以及 Window 的方位。"]
    for policy,title in POLICY.items():
        lines += ["",title, "方案 / F1 / 方位误差 / 距离绝对误差 / 相对距离误差 / 联合命中 / 相对完整模型的 F1 变化"]
        for arm in NAMES:
            v = levels[policy,arm]
            gap = v["f20_pct"] - levels[policy,"Window"]["f20_pct"]
            change = "单列基线" if arm == "Author" else f"{gap:+.2f} 个百分点"
            lines.append(f"{arm}  {v['f20_pct']:.2f}%  {v['doae_deg']:.2f}°  "
                         f"{v['diste_m']:.3f} m  {v['rde_ratio']:.4f}  {v['tp']:,}  {change}")
        lines += ["","以下为配对差值及 95% 区间。F1 差值以百分点计，误差差值小于零表示改善。"]
        for effect,metric in (("Window-Author","f20_pct"), ("Window-Track","f20_pct"),
                              ("OADE_main","rde_ratio"), ("TAWL_main","doae_deg"),
                              ("Window-Routed-TAWLOnly+Track","f20_pct")):
            row = effects[policy,effect,metric]
            cross = "，区间包含零" if row["lower"] <= 0 <= row["upper"] else ""
            lines.append(f"{EFFECTS[effect]}，{UNITS[metric]}  {row['diff']:+.6f}  "
                         f"[{row['lower']:+.6f}, {row['upper']:+.6f}]{cross}")
    lines += ["", "复算范围",
              "基线兼容口径只统计最后一个标注帧之前的帧，完整口径统计每段全部 50 帧。",
              "F1 先按类别计算再对 13 类取平均。定位误差仅对有配对的类别取平均。",
              "表 2 的变化为各行减完整模型，用未舍入值计算。配对表按比较名称从左到右作差。",
              "交互效应为 Window − Routed − TAWLOnly + Track。平均主效应对另一模块的开关状态等权平均。",
              f"按 {engine.N} 个原始混音簇配对抽样 {engine.B:,} 次，种子 {engine.SEED}。"
              "每次合并计数后重新计算指标，取差值的 2.5% 和 97.5% 分位数。",
              "仅从归档计数和误差总和复算，不验证音频到逐帧预测的生成过程。",
              "结果来自同一开发集，区间未校正此前的多次探索，不能外推至隐藏评测集。",
              (f"已对照 {len(checks)} 份存档表，共核对 {sum(r['values'] for r in checks.values())} 个数值。"
               if checks else "未附可比对的存档 CSV，已按逐簇数据独立复算。")]
    return "\n".join(lines)+"\n"


def csv_text(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


def run(root, out, record_dir=None):
    engine = load_engine(root)
    record = record_dir.resolve() if record_dir else root / RECORD
    check(not out.is_relative_to(record.resolve()) and not out.is_relative_to((root/"stats").resolve()),
          "请为复算结果指定独立目录，避免写入存档或源码。")
    levels, effects, hashes, tables = compute(record, engine)
    checks = verify_saved(record, engine, levels, effects)
    note = explain(engine,levels,effects,checks)
    names = ("表1_本地对照.csv","表2_双模块消融.csv","配对区间.csv","逐类结果.csv")
    outputs = {name:csv_text(rows).encode("utf-8-sig") for name,rows in zip(names,tables)}
    outputs["复算说明.txt"] = note.encode("utf-8-sig")
    info = dict(seed=engine.SEED, clusters=engine.N, draws=engine.B,
                stats_module_sha256=hashlib.sha256((root/ENGINE).read_bytes()).hexdigest(),
                inputs_sha256=hashes, archive_comparisons=checks,
                tolerance=TOL, numpy_version=np.__version__)
    outputs["核验记录.json"] = (json.dumps(info,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode("utf-8")
    out.mkdir(exist_ok=True, parents=True)
    for name, data in outputs.items():
        target = out / name
        check(not target.is_symlink() and (not target.exists() or target.read_bytes() == data),
              f"{name} 已存在且内容不同。请用 --out 指定新目录。")
    for name, data in outputs.items():
        path = out / name
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
    print(note)
    print(f"已生成 {len(outputs)} 份文件，请打开“{out.name}/复算说明.txt”。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-dir", type=Path, help="另行重跑的结果根目录，覆盖默认 recoop_results")
    parser.add_argument("--root", type=Path, default=HERE, help="源码包根目录，默认为脚本所在目录")
    parser.add_argument("--out", type=Path, help="输出目录，默认在脚本旁创建“复算结果”")
    args = parser.parse_args()
    try:
        run(args.root.resolve(), (args.out or HERE / "复算结果").resolve(), args.record_dir)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        print(f"复算未完成。{e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
