# 数据、模型与代码来源

本工程在 ReCoOP 公开模型之上实现重叠感知测距和方位窗口校准。完整数据及预训练权重请从原发布方取得，并遵守相应使用条款。

- [ReCoOP](https://github.com/mohrsalt/SELD_For_Stereo_Audio/tree/8a51fae3405e0cd41be5ea7685c5f0bf39c74f8b) 的模型定义已适配为原生 PyTorch，保留检查点参数命名。附 recoop/LICENSE-ReCoOP.txt 与 recoop/recmodels/LICENSE。
- [ONE-PEACE](https://github.com/OFA-Sys/ONE-PEACE) 为外部语义编码器。recoop/opaudio.py 实现固定输入长度的音频分支。语义权重不随包分发。
- [DCASE 2025 官方基线](https://github.com/partha2409/DCASE2025_seld_baseline/tree/42a48b6456b73be35ad0e1a9ffeb6ceef83ae0bd) 提供指标、前后方向折叠与 ADPIT 标签形式的参考。实际单轨计分在 recoop/recmetrics.py。
- [DCASE2025 Task3 Stereo SELD Dataset v1.1.0](https://zenodo.org/records/15559774) 提供音频和标注。包内只附公开片段的顺序索引、模型量化输出及聚合统计，不附音频和标注原件。
- [DCASE 2025 官方结果](https://dcase.community/challenge2025/task-stereo-sound-event-localization-and-detection-in-regular-video-content-results) 和 [Yeow 等技术报告的表 2](https://dcase.community/documents/challenge2025/technical_reports/DCASE2025_Yeow_10_t3.pdf) 是论文表 1 的外部对照来源。这些分数不由本项目计算。


## DCASE 基线的原始署名与许可

- Parthasaarathy Sudarsanam, Audio Research Group, Tampere University — model.py and utils.py
- Kazuki Shimada, Sony Corporation, Tokyo — loss.py
- David Diaz-Guerra, Audio Research Group, Tampere University — metrics.py

## MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

