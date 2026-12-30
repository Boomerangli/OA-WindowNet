# OA-WindowNet

**基于声源重叠感知与方位窗口学习的立体声声事件定位与检测**

本仓库提供 DCASE 2025 Task 3 纯音频实验的实现、匿名预测和结果复核工具。模型以公开的 ReCoOP 为基线，利用检出类别数选择距离估计器（OADE），根据重叠角窗的命中概率校准方位（TAWL）。仓库内的文件与课程提交的源码包一致。

## 1. 复算论文表格

解压源码包或下载仓库。在包含本文件的目录中运行以下命令。推荐使用 Python 3.11 或 3.12。已有 NumPy 时可以跳过安装。

~~~bash
python -m pip install -r requirements-cpu.txt
python reproduce_tables.py
~~~

这一步无需 GPU、网络、原始音频或权重。脚本以 78 个混音簇的计数和误差总量为输入，先合并计数，再对 13 类分别评分。不会将参考 CSV 当作计算输入。每个配置复用相同的 2,000 次抽样，随机种子为 202503。

请打开生成的 **复算结果** 目录。若已有不同输出，可以使用 `python reproduce_tables.py --out results_new` 另存。

| 生成文件 | 对应内容 |
|---|---|
| 表1_本地对照.csv | ReCoOP 公开权重的本地复测、完整模型和二者差值 |
| 表2_双模块消融.csv | 两模块的四种组合、相对完整模型的得分变化和区间 |
| 配对区间.csv | 配对差值、两个模块各自的平均效应和交互效应 |
| 逐类结果.csv | 13 类声音的配对数、命中数及误差 |
| 复算说明.txt、核验记录.json | 口径说明、统计输入摘要和历史值核验 |

表 1 中官方基线与其他团队的成绩引自 [DCASE 官方榜单](https://dcase.community/challenge2025/task-stereo-sound-event-localization-and-detection-in-regular-video-content-results) 与 [Yeow 等的技术报告表 2](https://dcase.community/documents/challenge2025/technical_reports/DCASE2025_Yeow_10_t3.pdf)。脚本只复算本研究持有预测或统计的系统。

## 2. 按帧重新评分

从 [DCASE2025 Task3 Stereo SELD Dataset v1.1.0](https://zenodo.org/records/15559774) 只下载 metadata_dev.zip。以下命令读取标注和模型输出，重新建立配对并核对四种配置的全部分组统计。此步骤也只需要 Python 与 NumPy。

~~~bash
python rescore_predictions.py --metadata metadata_dev.zip
~~~

也可指定解压后的 metadata_dev 目录。结果写入“逐帧复算/逐帧复算.csv”。predictions/fold4.tsv 记录第 4 折公开片段的相对标注文件名及簇编号。fold4.npz 只存活动索引和计分需要的模型预测，角度与距离分别按原计分器量化为整度和厘米。未附录音、测试标注或训练权重。ReCoOP 基线附逐簇统计，逐帧重算覆盖表 2 的四种开关组合。

四组活动索引相同。关闭 OADE 时选用全量估距器，开启时按帧分流。TAWL 只改变角度。仅 TAWL 组在核对预测索引与两条路径的一致性后，使用 Track 的距离和 Window 的方位重新计分。

## 3. 从公开数据与预训练权重重跑

先在仓库根目录查看执行顺序及缺少的输入。查看计划只需 Python 标准库。

~~~bash
python run_pipeline.py --dry-run
~~~

安装完整依赖后，可以在 CPU 上运行离线测试。测试使用临时数据和小型模型，覆盖主流程参数、配置读取、音频来源、权重下载与校验、编码器、OADE 分流、轨迹处理和 TAWL 窗口学习。测试不会下载数据或启动训练。

~~~bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
~~~

按照 [PIPELINE.md](PIPELINE.md) 准备数据与预训练权重。先运行输入检查，通过后再在支持 BF16 的 Linux CUDA 环境启动完整流程。入口重新提取特征、运行预训练主干、训练辅助模型、组合输出并评测。新结果保存在独立的 oa_run 目录。硬件和依赖版本会影响训练结果。

~~~bash
python run_pipeline.py --check-inputs
python run_pipeline.py --execute
~~~

## 4. 论文口径与核对值

开发集第 4 折含 13,786 段录音。下表采用论文的基线兼容口径。另有完整 50 帧结果，二者在导出的 CSV 中分列标识。兼容口径跳过无标签录音，最后一个标注帧及其后帧不参与评分。相对距离误差以比值表示。

| 配置 | 记录名 | F1（%） | 方位误差（度） | 相对距离误差 |
|---|---|---:|---:|---:|
| 完整模型 | Window | 51.16 | 12.34 | 0.2578 |
| 仅 OADE | Routed | 50.99 | 12.45 | 0.2577 |
| 仅 TAWL | TAWLOnly | 51.09 | 12.34 | 0.2637 |
| 两模块均关闭 | Track | 50.92 | 12.45 | 0.2635 |
| ReCoOP 基线 | Author | 48.21 | 13.29 | 0.3649 |

相对基线的增益按舍入前的分数计算，51.155028 − 48.213964 ≈ 2.94106 个百分点（约 2.94）。两模块均关闭时仍保留双视角融合、声学回归和轨迹平滑。相对该配置，完整模型提升 0.23 个百分点，其 95% 配对区间包含零。开发集曾参与选轮与配置比较，结果不用于推断隐藏评测集排名。

## 5. 主要文件

- src/stereo_seld 负责划分、声学特征和配对计分。recoop 包含主干网络、语义编码与推理。
- configs/experiments.yaml 为 load_config 和 resolve_experiment 提供原始特征配置与早期 M0–M6 参数。论文使用的基线为 ReCoOP，四组模块组合由 run_pipeline.py 组织。早期模型名称仅供配置接口兼容使用。
- acoustic、shift、second_semantic 生成参考距离及相关中间结果。energy_adapt、spatial_physics 训练和验证声学回归器。
- trajectory/router.py 实现 OADE 分流。trajectory/motion.py 负责连续轨迹平滑。
- proxy/sector_head.py 定义角窗监督与卷积网络，proxy/decision.py 完成方位校准。
- recoop_results 保存逐簇统计和用于核验的参考值。stats/tawl_only 提供配对抽样实现。
- [第三方来源及许可说明](THIRD_PARTY_NOTICES.md) 列出代码和外部资源的来源。原项目的私有训练归档与登录凭据不属于复现依赖。
