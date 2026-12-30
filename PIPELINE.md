# OA-WindowNet 从公开数据重跑

`run_pipeline.py` 放在源码包根目录。它使用已发表的 ReCoOP 和 ONE-PEACE 权重，重新提取特征、执行冻结主干推理、拟合项目的辅助分支并评分。主干不从头训练。入口不联网，不使用旧实验归档。

## 准备

建议使用 Linux、Python 3.11、支持 BF16 的 NVIDIA GPU、与驱动匹配的 CUDA 版 PyTorch 2.6 或更高版本。为解压数据、语义缓存和混音特征预留充足磁盘空间，建议至少 100 GB。保留项目的 `requirements.txt`，其中应包含 NumPy、SciPy、librosa、soundfile、PyYAML、tqdm、scikit-learn、joblib、threadpoolctl 和 PyTorch。下载辅助脚本另用 curl。只加载已核实来源的权重。

- 从 [DCASE 2025 Task 3 开发集 v1.1.0](https://zenodo.org/records/15559774) 下载并解压 `stereo_dev.zip` 和 `metadata_dev.zip`，分别得到 `data/stereo_dev/dev-{train,test}-{sony,tau}/*.wav` 和 `data/metadata_dev/dev-{train,test}-{sony,tau}/*.csv`。若保留同名 ZIP 在 data 下，入口还会按发布的 MD5 核验两份压缩包。
- 从 [ReCoOP 作者仓库](https://github.com/mohrsalt/SELD_For_Stereo_Audio/tree/8a51fae3405e0cd41be5ea7685c5f0bf39c74f8b) 取得 `checkpoints_doa/OneP8_2_48_2_Best/best_model.pth` 和 `checkpoints_sde/BestSdeModel/best_model.pth`，依次另存为 `weights/doa.pth`、`weights/sde.pth`。入口按 `recoop/checkpoints.py` 核验长度与 SHA-256。
- [ONE-PEACE 官方权重](https://github.com/OFA-Sys/ONE-PEACE/blob/main/checkpoints.md) 可放到 `weights/one-peace.pt`。也可用下面的脚本生成 `weights/audio_tensors/`，这是原实验采用的加载方式。若两者均在，优先读取子集。子集不完整时先修复或移走该目录，再使用完整文件。

可在可联网环境从包根依次执行下列命令准备两组权重。已有文件时可跳过。

```bash
python -m pip install -r requirements.txt
python recoop/get_pair.py weights
(cd weights && python ../recoop/fetch_audio.py)
```

两条下载命令都支持再次执行。ReCoOP 下载器会先校验已有权重，保留未完成的分块。若拼接后的 SHA-256 不符，会隔离这批分块并重新获取。已存在且不匹配的同名权重需先另存，程序不会覆盖。ONE-PEACE 脚本使用官方 ETag 和 ZIP 内的 CRC 检查下载内容，成功后写入 `audio_sha256.json` 和 `complete`。已有子集可用相同命令补齐清单。下载需要网络，运行和离线测试均无需联网。

## 从包根启动

```bash
python run_pipeline.py --dry-run
python -B -m unittest discover -s tests -v
python run_pipeline.py --check-inputs
python run_pipeline.py --execute
```

| 命令 | 输入与检查范围 |
|---|---|
| `--dry-run`（默认） | 仅用标准库检查源码布局与语法，显示 48 个步骤和缺失输入。允许外部数据缺失。 |
| `unittest` | 使用完整依赖做 CPU 测试，覆盖 42 组子命令的参数、权重断点续传、编码器、分流与窗口模块。仅用临时文件和合成样本。 |
| `--check-inputs` | 用 CPU 读取配置、核对 ReCoOP 两份权重和 ONE-PEACE 音频参数，检查划分清单摘要、标注与 30,000 个 WAV 文件头。缺文件或校验失败会返回非零退出码。不会创建 `oa_run/`。 |
| `--execute` | 先检查平台、GPU、输出位置并执行同样的输入预检，随后启动全部计算。 |

张量子集预检会逐个检查 883 个必需数组的形状、类型、字节数、有限值和相对位置索引范围。有 SHA-256 清单时还逐项比对摘要。旧子集没有清单时无法发现所有数值变更。完整 `.pt` 路径检查长度，并以只读方式映射和核对音频参数名、形状及类型。请另行确认下载来源和完整性。若留存原始 ZIP，MD5 校验针对 ZIP 本身。WAV 文件头校验不覆盖解压后的每一个采样值。

所有阶段读取同一份 `data/stereo_dev/`。同目录旧分包或压缩包不会补充、覆盖其录音。仅供独立使用的音频读取器在没有解压目录时仍支持分包和 ZIP。正式流程需同时解压录音与标注。

每次完整执行都需要新的 `oa_run/`。若中途停止，确认旧进程已退出，将旧目录另存后重新执行。入口不会覆盖旧结果，也不会自动从中间步骤续训。请使用未启用 `-O` 的 Python。入口自动设置各源码目录的 PYTHONPATH 和 BLAS 线程上限。

## 执行顺序

1. 生成并核验划分清单，提取 7 通道 float32 声学特征和 ADPIT 标签。第 3 折为 12,758 + 3,456 条，内层校准采用 3,456 条和按训练清单每八条取一条，共 5,051 条。第 4 折为 13,786 条。预处理会读取第 4 折标注，拟合输入按第 3 折限制。
2. 运行冻结主干、镜像与时间移位、距离校正、声学估距。检查本轮缓存完成标记、逐行状态、维度、精度和 SHA-256，生成 `oa_run/results/flags/restore-match.json`。它只证明本轮后续各步使用相同缓存。跨运行一致性需另比对摘要。
3. 运行原项目各上游拟合与校验，固定能量分支混合系数 0.5、全量测距混合系数 0.75 和方位修正强度 1/3。程序要求这些训练侧门控确实给出对应配置。若训练侧检查或单类、重叠分流结果不同，流程停止。随后进行连续轨迹处理、房间分组混音与 20 轮方位窗口学习。混音和测试视角批大小分别为 8 和 16。上游同时生成部分配套对照，以保留原始锁文件和计分检查。
4. 按相同活动索引检查 Track、Routed、Window，取 Track 的距离和 Window 的方位生成 TAWLOnly，再按原口径计分。原项目混音试验预设主项为 Selected，论文关注其固定消融 Window。第 4 折已有开发比较历史，分数不能视为全新的盲测结果。

## 输出与适配

- `oa_run/results/oa_summary.csv` 含 Author、Track、Routed、TAWLOnly、Window 的完整 50 帧与兼容口径。消融的公共起点为 Track。F20 单位是百分数，方位误差为度，绝对距离误差为米，相对距离误差为比值。
- `oa_run/results/oa_paired.csv` 以 variant 减 vs，按 78 个混音簇共享 2,000 次重采样，随机种子 202503，给出差值与双侧 95% 百分位区间。F20 差值为百分点。区间仅反映当前测试房间的重采样波动。
- oa_run/check_proxy/ 核对辅助混音配置。脚本按实际模块路径核对 energy_adapt.py 与 rules.py 的文件摘要。窗口推理对本次 Track 的活动索引逐项核验，不依赖历史固定的预测数。混音特征直接读取输入目录，无需创建符号链接。
- oa_run/report_tables/ 保存最终论文表格、四格消融和交互效应，使用本次运行生成的逐簇统计。若需重做偏差检查，可运行 python reproduce_tables.py --record-dir oa_run/results --out fresh_tables。
- 原训练归档记录的主要版本为 PyTorch 2.6.0+cu124 和 scikit-learn 1.9.1。此次离线测试使用 Python 3.12.4、PyTorch 2.6.0 CPU、NumPy 1.26.4、SciPy 1.13.1、librosa 0.11.0、soundfile 0.13.1 和 scikit-learn 1.5.2。requirements.txt 给出依赖范围，不能保证不同硬件与环境下训练结果逐位相同。

本次打包检查覆盖源码、子命令参数、CPU 模块和阶段间数据传递。下载器用模拟网络响应验证。使用原始权重元数据核对了全部 883 项所需音频参数的定义，尚未在新环境中加载完整的 ONE-PEACE 参数并重跑 GPU 训练。
