# Dense-v2 · 密集衍射环的弱源筛选和亚像素修正

2026-12-13。固定 50 轮 YOLO26s 检测器，使用 17 × 17 局部图像判断哪些峰对应真实光源，并预测二维中心偏移。**在新种子评估的 1,296 张多源图上，四通道定位头有 1,223 张完全正确（94.37%）。** 余下 73 张失败中，69 张是三源图。结果只适用于此次仿真分布。

## 数据与独立性

- [Dense-v1](../dense_v1/README.md) 的校准组和原评估组共 2,196 张图用于训练定位头，得到 8,570 个候选峰，其中 4,706 个离真值不超过 3 px。v1 原评估组不能再用于评价新头的泛化能力。
- 本轮另生成 2,196 张 256 × 256 灰度图。413000–413011 共 12 个种子用于校准（732 张），414000–414023 共 24 个种子用于评估（1,464 张）。v1 与 v2 没有重复 PNG。每个种子的 61 张变化图共享部分几何和噪声，不能把每张图视作独立抽样。
- 沿用 v1 的相干衍射、采样、强弱参数、背景与噪声模型。三源从等边改为非等边，第 1、2 源距离 d 为 14、20 或 32 px，第 1、3 源距离为 1.02–1.32 倍 d，两条边夹角在 65°–110° 内抽样。没有把真实源数、传播距离和真值位置提供给推理代码。
- 每幅多源图必须预测数量正确，且每个中心与真值一对一匹配、误差均 ≤ 1 px。FP3 为 3 px 容差下未匹配的预测，可包括严重偏位点。下表的弱源列只统计 20 px 间距、恰有一强一弱的 144 张双源图，检验弱源本身是否在 1 px 内命中。

## 同一评估组上的结果

| 方案 | 多源完全正确 / 1296 | 成功率 | 20 px 弱源 / 144 | 多源 FP3 |
|---|---:|---:|---:|---:|
| YOLO 框中心 | 288 | 22.22% | 9 | 376 |
| v1 固定融合阈值 0.35 | 705 | 54.40% | 4 | 52 |
| 重新校准相对阈值 0.31 | 814 | 62.81% | 24 | 70 |
| 相对阈值 + 线性模板修正 | 831 | 64.12% | 28 | 70 |
| 灰度头，5,187 参数 | 1186 | 91.51% | 136 | 17 |
| 灰度头，16,847 参数 | 1199 | 92.52% | 137 | 10 |
| 光学头只筛峰，同阈值 0.12 | 1131 | 87.27% | 113 | 10 |
| 光学头筛峰并修正坐标，16,851 参数 | **1223** | **94.37%** | **142** | **7** |

- 固定光学头分数阈值和入选候选点，启用坐标修正增加 92 张达标图，即 7.10 个百分点。与近等参数量的灰度头相比，多通过 24 张，即 1.85 个百分点。按 24 个种子配对自助抽样 10,000 次的描述性 95% 区间为 +0.77 至 +2.93 个百分点。较宽灰度头与同阈值对照为首轮评估后补做，原八组结果复跑一致。头部宽度和各自校准阈值不同，不能把全部收益归于光学通道。
- 光学头在 24 张空图、144 张单源图上全部通过。双源 860/864，三源 363/432。多源组 3,024 个真值中，2,953 个在 1 px 内命中，2,995 个在 3 px 内命中。仅对后者统计中位数为 0.107 px，P95 为 0.604 px。还有 29 个源没有 3 px 内匹配。
- 多源组 14、20、32 px 的整图成功数分别为 386、406、431（各 432 张）。三源和小间距仍是下一轮重点。还需在不同光学参数、真实噪声、非标准源形及实测图上做独立复核。

## 算法与校准

1. YOLO26s 冻结，保留环类别置信度 ≥ 0.25 的框。在框并集内沿用 [v1 光学响应](../dense_localize.py) 的径向梯度与三模板融合、相对强度 ≥ 0.05 预筛、亚像素插值和 9 px 抑制。允许一个框包含多个峰。
2. 在每个候选点中心双线性采样。灰度头只读去均值灰度块，四通道头增加径向响应、线性相位响应和融合响应。所有定位头共用光学候选，灰度对照没有去掉候选生成阶段的光学先验。局部均值池化后通过两层全连接隐层，输出真峰分数和二维位移。训练 32 轮，使用二元交叉熵和正样本 Smooth L1，推理平均 8 种翻转和转置的结果。
3. 在校准集上，以全部图平均 FP3 ≤ 0.05 为约束，最大化多源严格成功数，平局依次比较 3 px 成功数、较少 FP3 和较高阈值。box 和 v1_fixed 固定；score_at_xy 复用 optical_xy 的阈值。optical_score 单独校准到 0.50，达标 1,135 张。局部中位数绝对偏差方案 local_mad 在本次网格与误报预算下退化为全部拒绝，不能用作有效的弱源定位方案。所有结果均保留在汇总表。
4. v2 的 1 px 严格成功率衡量整图定位，不能直接与 2048 整图检测 mAP 比较。只有一次训练随机种子，配对区间不包含对训练随机性的估计。

## 文件与复核

- [分组结果](results/summary.csv) · [逐图中心](results/centers.jsonl.gz) · [校准扫描](results/sweep.csv) · [冻结参数与摘要](results/lock.json)
- [输入归档](inputs.zip) 保存两份 CSV 真值、图像校验值和冻结框。逐图中心文件每行是 JSON 数组，依次为方法、图像标识、预测坐标列表。像素中心为半整数。summary.csv 的 all 含空图和单源图，count 按源数分组，其余分组仅含多源图。
- [光学头参数](models/head4.npz) · [训练记录](models/fit.json) · [单图定位入口](../weak_predict.py)。原始 best.pt 的 SHA-256 为 2d84638734f925ed66e7fe21eddb5291d9162d5c605746d3f84880d994d70826。
- DenseRings_v2_2196.zip 的 SHA-256 为 7cdabb355fcd2cbf80c306f88f1881d066a9a81ba556e7f06719bc42cdce250d。完整 PNG 可以使用下面的命令重建。若使用下载包，可直接解压到 runs/replay/v2-data，跳过对应的 render 命令。

以下命令从 training 目录运行。仅复核已有结果，无需图像或 YOLO 权重。

```bash
python weak_audit.py
python -m unittest discover -s . -p 'test_*.py' -v
```

完整复现使用 [v1 的软件版本](../dense_v1/README.md)。建议在同版本 Linux 环境中重建，PNG 编码器差异也会改变摘要。以下示例在新目录中运行，保留已发布的结果。先还原检测缓存，再生成图像，避免将 v2-data 中的标签重复写入生成目录。

```bash
set -e
mkdir -p runs/replay
python -m zipfile -e dense_v2/inputs.zip runs/replay/archive
python dense_dataset.py --out runs/replay/v1-data
python dense_v2_data.py render --data runs/replay/v2-data
python weak_predict.py runs/replay/v2-data/eval/414000_100_20_CW.png runs/replay/archive/v2-boxes/eval.json
python weak_features.py --v1 runs/replay/v1-data --v2 runs/replay/v2-data --boxes runs/replay/archive/v2-boxes --out runs/replay/cache
python weak_head.py --cache runs/replay/cache --out runs/replay/models
for stage in calibrate evaluate; do
    python weak_evaluate.py "$stage" --cache runs/replay/cache --models runs/replay/models --data runs/replay/v2-data --boxes runs/replay/archive/v2-boxes --out runs/replay/results
done
```

如需重跑冻结检测，执行 `python dense_v2_data.py detect --data runs/replay/v2-data --weights "$RUN/weights/best.pt" --boxes runs/replay/new-boxes`，在特征和评估命令中同步替换 boxes 目录。单图输出依次是 x、y 和峰分数，分数不是校准后的物理概率。当前只支持与仿真采样一致的 256 像素灰度图和模型给出的环框。
