# Dense-v3 · 相干联合拟合、残差补峰与适用边界

2026-12-13。冻结 AutoDL 第一次 50 轮训练的 YOLO26s best.pt 和 Dense-v2 光学定位头。在相同的 1,512 张多源仿真图上，源数正确且全部中心误差 ≤ 1 px 的图像由 1,034 张增至 1,509 张。**这一结果限于当前含吸收的透射模型。** 去掉吸收的配对试验中，完整流程只通过 30/192 张。尚未做实拍验证。

## 研究问题与数据

[Dense-v2](../dense_v2/README.md) 原评估有 69 张三源图未达标，其中 38 张数量正确但存在 1–3 px 偏差，25 张少报，6 张多报。本轮分别检查坐标修正、补峰和旁瓣误报。v2 曾用于诊断问题，下表所有算法均重新在 v3 上评分。

- 使用 [场景设计](../joint_data.py) 和 [径向 Fresnel 积分](../pair_distance_study.py) 生成 2,520 张 256 × 256 灰度图，共 7,020 个中心。波长 351 nm，像素间距 16 µm，4 × 4 子采样，软边半径 45–75 µm。C 和 W 的振幅透射率分别为 0.45 和 0.80，相移为 0.35 和 0.20 rad。
- 校准组 513000–513011，共 840 张。评估组 514000–514023，共 1,680 张。两个分组与 v1、v2 的种子分离。每个种子共享几何、背景和噪声，含 1 张空场、6 张单源、63 张多源。独立评估单元是 24 个种子。
- 多源组合为 CW、WC、CWC、WCW、WWW、CWCW、WCCW。前两源间距 14、20、26 px，第三源方向夹角 68°–108°，第四源取扰动后的平行四边形顶点。传播距离 90、110、130 mm，均有别于 v1/v2 的 80、100、120 mm。130 mm 超出旧范围，但已在 v3 校准组出现。

## 冻结流程与消融

YOLO26s 仅保留环类且置信度 ≥ 0.25 的框。以 v2 的光学峰为初值，从图像估计共享二次相位系数。使用带衰减的圆孔包络，联合估计连续坐标、包络宽度、复振幅和共享系数。相干模型计算 |1 + Σ Eᵢ|²。推理不输入真实源数、传播距离、半径或坐标。无初值时返回空列表。

在检测框内对拟合残差做正交模板相关，屏蔽已有中心周围 9 px，最多新增 4 个候选，再联合拟合。初版按复振幅模长过滤，在 0.010–0.060 的校准网格上没有通过误报预算的阈值，见[原始扫描](results/initial_amplitude_sweep.csv)。因此利用当前吸收模型的正虚部分量筛峰。背景修正先除去拟合条纹，再平滑背景并重新拟合。

[阈值扫描](results/calibration.csv) 仅使用 840 张校准图。要求每图平均 FP3 ≤ 0.05，按多源整图 1 px、3 px 成功数、较少 FP3、较高阈值依次选择。[冻结记录](results/lock.json) 中残差分支阈值 0.016，背景修正分支 0.018。两者在校准组均为 0 个 FP3。幅值 0.030 保留为诊断对照。

| 同一批多源图上的算法 | 整图 ≤ 1 px / 1512 | 命中中心 ≤ 1 px / 4536 | FP3 | 中位误差 / P95 (px) |
|---|---:|---:|---:|---:|
| 冻结 v2 | 1034 | 3956 | 81 | 0.269 / 1.310 |
| 固定数量，去掉源间交叉项 | 1317 | 4343 | 72 | 0.184 / 0.540 |
| 固定数量，相干联合拟合 | 1321 | 4345 | 73 | 0.178 / 0.497 |
| 残差补峰，幅值过滤 | 1336 | 4523 | 231 | 0.179 / 0.493 |
| 残差补峰，正虚部过滤 | 1500 | 4519 | 1 | 0.179 / 0.492 |
| 加入背景修正 | **1509** | **4529** | **0** | **0.114 / 0.314** |

整图达标要求数量相等并在 1 px 内一一匹配。FP3 为无法在 3 px 内一一匹配的预测总数。误差分位数仅统计 3 px 内的匹配。相干交叉项在固定数量时只多通过 4 张，主要增益来自坐标联合优化和补峰筛选。按 24 个种子配对重采样 10,000 次，完整流程较 v2 提升 31.42 个百分点，95% 自助法区间为 29.76–32.94 个百分点，仅反映本组仿真条件下的变化。

- 双源由 364 增至 430/432，三源由 480 增至 647/648，四源由 190 增至 432/432。弱源命中由 2,025 增至 2,588/2,592。空场 24/24，单源 143/144。
- 剩余失败为 514000_130_14_WCW、514016_130_14_CW、514023_130_14_WC 和单源 514020_90_0_W。四张图的检测框均为空。多源失败集中在 130 mm、14 px。
- [逐图坐标](results/eval_points.jsonl.gz) 每行记录算法名、场景名和坐标列表。[评估汇总](results/eval_summary.csv) 和 [校准汇总](results/cal_summary.csv) 包含按种子、源数、间距、距离和组合的分组数据。

## 追加检查 · 更换传播算法和透射条件

冻结后使用另 12 个种子 515000–515011，采用带边界填充的二维 FFT Fresnel 传播。每组含 14、20 px 间距及四种三源或四源组合，传播距离从 85–135 mm 采样。圆形和等面积椭圆形（轴比 1.35）共享几何和噪声。纯相位对照只把振幅透射率改成 1，保留原相移。每格满分 96 张。

| 条件 | v2 | 固定数量相干拟合 | 补峰后幅值过滤 | 完整流程 |
|---|---:|---:|---:|---:|
| 含吸收，圆 | 54 | 70 | 未测 | 96 |
| 含吸收，椭圆 | 49 | 70 | 未测 | 96 |
| 纯相位，圆 | 37 | 75 | 94 | 15 |
| 纯相位，椭圆 | 34 | 76 | 95 | 15 |

[含吸收对照](results/fft_controls.csv) 和 [纯相位对照](results/phase_only.csv) 都是追加的仿真实验。纯相位组只有一张没有检测框，但完整流程漏掉大量中心。复振幅虚部的过滤规则对透射模型敏感。幅值分支在纯相位组通过 189/192，原多源评估却有 231 个 FP3。两个分支同时存在背景修正差异，不能把全部差距归因于单个步骤。下一轮应在新种子上独立控制背景修正，测试混合透射和无框候选召回，保留空场与单源误报约束。

## 复核和复现

从 YOLO26_nearfield_dataset/training 目录执行。只复核结果需要 NumPy 和 SciPy。[独立复核](../joint_audit.py) 读取归档真值和预测坐标，用线性分配重新计算指标，核对 10,080 条预测、264 行汇总及两组 FFT 对照。

```bash
python joint_audit.py
```

完整实验环境为 Linux、Python 3.12、PyTorch 2.11.0+cpu、torchvision 0.26.0+cpu、Ultralytics 8.4.12、NumPy 2.3.5、SciPy 1.17.0、OpenCV 4.11.0、Pillow 13.0.0、threadpoolctl 3.6.0。使用已有训练环境时补装 threadpoolctl。PNG 编码或数值库差异可能改变文件摘要。以下命令用 [归档清单和冻结检测框](inputs.zip)，无需权重。生成数据和校准必须使用新的输出目录。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 YOLO_OFFLINE=true
mkdir -p runs/joint
python -m zipfile -e dense_v3/inputs.zip runs/joint/archive
python joint_data.py --data runs/joint/v3-data --workers 3
for split in cal eval; do
  python joint_run.py "$split" --data runs/joint/v3-data --boxes runs/joint/archive/v3-boxes --out runs/joint/new --workers 3
done
python joint_predict.py runs/joint/v3-data/eval/514000_110_20_CWCW.png --boxes runs/joint/archive/v3-boxes/eval.json
```

也可直接将 DenseRings_v3_2520.zip 解压至 runs/joint/v3-data 代替生成命令。该压缩包 SHA-256 为 `1590861f97b447819d651e3e1c31bb026943c1da8629c20a1aa5d90236d03b46`。单图输出为 [x,y] 数组列表，左上角像素中心为 (0.5,0.5)。空数组也可能源于检测失败。

若从检测器开始，令 RUN 指向原始 50 轮实验目录。best.pt 的 SHA-256 为 `2d84638734f925ed66e7fe21eddb5291d9162d5c605746d3f84880d994d70826`。以下第一条命令生成新框，此后把上述校准及评估命令中的框目录换为 runs/joint/v3-boxes，并另选新输出目录。

```bash
python joint_data.py --data runs/joint/v3-data --weights "$RUN/weights/best.pt" --boxes runs/joint/v3-boxes
python joint_predict.py runs/joint/v3-data/eval/514000_110_20_CWCW.png --weights "$RUN/weights/best.pt"
python joint_stress.py --weights "$RUN/weights/best.pt" --out runs/joint/fft.csv
python joint_stress.py --weights "$RUN/weights/best.pt" --phase-only --out runs/joint/phase.csv
```
