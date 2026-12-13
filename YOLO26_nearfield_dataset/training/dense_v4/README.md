# Dense-v4 · 混合透射与亚像素环心定位

2026-12-13。在同一批 1,920 张多源仿真图上，冻结的 Dense-v3 通过 984 张，新流程通过 1,858 张（96.77%）。整图通过要求源数正确、逐个一一匹配且每个环心欧氏误差 ≤ 1 px。另做的纯光学对照通过 1,863 张。**这些 256 × 256 的仿真裁片没有显示 YOLO 初始化带来明确优势。** 尚未验证实拍图或大视场整图。

## 设计与方法

[数据生成](../mixed_data.py) 沿用径向 Fresnel 积分与软边圆形透射屏，波长 351 nm，像素间距 16 µm，半径 45–75 µm，每像素 4 × 4 积分。每个种子各取 84–102 mm、118–138 mm 内一个整数距离，近邻间距 12 或 20 px。相同种子的几何、背景和噪声固定，改变透射方式。每组含 80 张多源、20 张单源和 3 张空场（噪声倍率 1、3、8）。校准用 613000–613011，评估用 614000–614023。合计 3,708 张、9,360 个源。源坐标见 CSV，左上像素中心为 (0.5,0.5)。空场文件名的第三个数字表示噪声倍率。

| 多源场景 | 透射规则 | v3 通过数 / 384 | v4 通过数 / 384 |
|---|---|---:|---:|
| A 纯吸收 | 振幅透射率 0.45 / 0.80，相移 0 | 370 | 375 |
| P 正纯相位 | 振幅 1，相移 +0.35 / +0.20 rad | 85 | 382 |
| N 负纯相位 | 振幅 1，相移 −0.35 / −0.20 rad | 0 | 345 |
| B 振幅和相位共同变化 | 同时使用 A 的振幅和 P 的相移 | 374 | 378 |
| H 异质组合 | 随机排列纯相位、吸收和复透射，扰动强度与相移符号 | 155 | 378 |

大写为强源，小写为弱源。以 P 为例，多源组合为 Pp、pPp、ppp、PpPp。纯小写组合在文件名中加 weak_，防止 Windows 解压时覆盖同名文件。逐图参数见 [inputs.zip](inputs.zip)，其中还包含检测框和校验摘要。四轮共 10,620 张原始 PNG 的 SHA-256 互不重复，同种子场景仍属配对数据。

固定 AutoDL 50 轮 YOLO26s 的 best.pt（置信度 0.25）、v2 定位头与 v3 联合拟合，不重新训练。推理只读取像素和可选的环框，不使用真实源数、坐标、传播距离或透射类型。

1. [联合拟合](../joint_fit.py) 在行列下标之和为偶数的采样点上优化坐标和复振幅，保留相干交叉项、残差补峰与背景修正。
2. [候选筛选](../mixed_fit.py) 在半径 5–16 px 的奇数采样点上做步长 2 px 的二阶差分。逐个移除拟合源，比较移除前后的条纹残差均方。以误差增量正部的平方根评分，允许正负相移。候选生成与背景估计仍使用整图，奇数点不能视为独立测试集。
3. 若检测器或定位头没有给出初值，用 5 个二次相位模板搜索全图最强峰，再从残差中补峰。最外侧 18 px 不参与该初始化。纯光学对照强制每张图都走这条路径。
4. [校准](results/calibration.csv) 要求平均 FP3 ≤ 0.05 且空场无误报，依次优先多源整图 1 px 成功数、3 px 成功数、较少 FP3 和较高阈值。新分数阈值为 0.004，调过的幅值对照阈值为 0.070。[冻结记录](results/lock.json) 固定代码、数据、框和扫描摘要。所有新分数分支共用一个阈值。

## 消融与失败分析

| 同组多源图 | 整图通过数 / 1920 | ≤ 1 px 中心 / 5760 | FP3 |
|---|---:|---:|---:|
| v2 光学定位头 | 637 | 3688 | 670 |
| 正虚部 ≥ 0.018，未修正背景 | 980 | 3790 | 80 |
| 正虚部 ≥ 0.018，修正背景（v3） | 984 | 3802 | 72 |
| 幅值 ≥ 0.030，未修正背景 | 1402 | 5252 | 451 |
| 幅值 ≥ 0.030，修正背景 | 1479 | 5359 | 446 |
| 幅值 ≥ 0.070，修正背景 | 312 | 2794 | 114 |
| 新条纹分数，无初值时返回空 | 1789 | 5463 | 25 |
| **新条纹分数，缺初值时全图搜索** | **1858** | **5693** | **26** |
| 追加对照，始终全图搜索 | 1863 | 5703 | 16 |

FP3 是 3 px 内无法一一匹配的预测总数。完整流程在 5,702 个 3 px 匹配中的中位误差为 0.116 px，P95 为 0.342 px。72 张空场与 480 张单源均通过。背景修正在固定虚部门限下只增加 4 张成功图，改变筛峰依据贡献更大。

- 对 24 个评估种子进行 10,000 次配对自助重采样。较 v3 提升 45.52 个百分点，95% 区间为 42.66 至 48.39。相对纯光学对照差 −0.26 个百分点，区间为 −1.25 至 +0.73。该区间仅反映这些配对仿真组的变异。
- 缺少初值的 73 张多源图中找回 69 张，包括 13 张完全没有框的图中的 10 张。62 张失败图里，56 张为 12 px 间距，46 张为四源，39 张为负纯相位，这些集合有重叠。26 个 FP3 全部出现在四源组。
- [历史回测](results/history_summary.csv) 在 v3 原多源图上通过 1,511/1,512，全部 4,536 个中心命中，新增 1 个误报。原来没有框的 4 张单源和多源图均恢复。
- [FFT 配对复测](results/fft.csv) 复现 v3 的 384 张历史对照，逐张比对旧分支坐标后再计算新结果。纯相位圆形和椭圆形合计由 30/192 升至 192/192。含吸收圆形保持 96/96，**含吸收椭圆形从 96/96 降至 88/96，出现 9 个 FP3**。历史样本用于诊断，未加入新评估分母。

下一轮优先检查椭圆模型失配和负相位四源的误报。在大视场、边缘截断、空背景和多簇场景上再比较有无检测器，单独保留真实采集的测试集。

## 复现与单图推理

从 YOLO26_nearfield_dataset/training 执行。仅核对指标需要 NumPy 和 SciPy。运行 [独立复核](../mixed_audit.py) 可从[逐图坐标](results/eval.jsonl.gz)用线性分配重算 19,776 条主实验预测和 [352 行分组汇总](results/eval_summary.csv)，并验证纯光学、历史及 FFT 对照。

```bash
python mixed_audit.py
```

完整流程沿用 [v3 实验环境](../dense_v3/README.md)，另需确保安装 threadpoolctl。Linux 下使用新的运行目录。可将 DenseRings_v4_3708.zip 直接解压至 runs/mixed/v4-data，跳过生成命令。压缩包 SHA-256 为 `b5c80e6ae9200b4186ee0a3741485fc84ba78b197aba14b6918bf2aa316a0b7a`。若重新生成，PNG 编码版本会影响校验摘要。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 YOLO_OFFLINE=true
mkdir -p runs/mixed
python -m zipfile -e dense_v4/inputs.zip runs/mixed/archive
python mixed_data.py runs/mixed/v4-data --workers 3
boxes=runs/mixed/archive/v4-boxes
for split in cal eval; do
  python mixed_run.py "$split" --data runs/mixed/v4-data --boxes "$boxes" --out runs/mixed/results --workers 3
done
python mixed_controls.py runs/mixed/v4-data --out runs/mixed/controls --workers 3
img=runs/mixed/v4-data/eval/614000_96_12_PpPp.png
python mixed_predict.py "$img" --boxes "$boxes/eval.json"
python mixed_predict.py "$img" --optical
```

[单图入口](../mixed_predict.py) 接收原生 256 × 256 单通道 8 位图，输出初始化方式及 xy 坐标。光学模式无需 YOLO 权重。复核历史 v3 时，准备 v3 图像至 runs/joint/v3-data 并解压 dense_v3/inputs.zip 至 runs/joint/archive。

```bash
python mixed_controls.py runs/joint/v3-data --v3-boxes runs/joint/archive/v3-boxes --out runs/mixed/controls --workers 3
```

如需重跑检测器或 FFT，请令 RUN 指向原 AutoDL 训练目录。重建的框应另选目录，在其上重新校准和评估。

```bash
python mixed_data.py runs/mixed/v4-data --weights "$RUN/weights/best.pt" --boxes runs/mixed/new-boxes
python mixed_predict.py "$img" --weights "$RUN/weights/best.pt"
python mixed_fft.py --weights "$RUN/weights/best.pt" --out runs/mixed/fft.csv
```
