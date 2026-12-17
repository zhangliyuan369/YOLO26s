# 单盘误拆、双环定位与纯相位测试

2026-12-17 · [文献取舍](reading.md) · [实验方案](protocol.md) · [判据结果](results/results.csv) · [间距与背景](results/subgroups.csv) · [误拆及再标定](results/phase_summary.csv) · [配对单盘](results/matched.csv)

这里复用原实验 C，另生成纯相位圆盘 P。各组均有 72 组几何、1 152 幅双扰动、576 幅单扰动及 288 幅空场。每组几何生成的不同视窗存在相关性。处理流程和坐标不随判据改变。数值模拟，未使用仪器实拍图。

## 原阈值的迁移

每种方法在原标定组 B 的 576 幅单环图中允许 6 次误拆。完整定位要求预测两个中心且经一一匹配后两点误差均不超过 1 像素。坐标超差只计保留两点且至少一处超差的双扰动图。下列三列分别是完整定位数、单环误拆数、保留超差数。

| 判据 | C 完整 | C 误拆 | C 超差 | P 完整 | P 误拆 | P 超差 |
|---|---:|---:|---:|---:|---:|---:|
| 拟合增益 |722|3|83|688|164|355|
| 信息准则型分数 |817|6|70|639|142|238|
| 投影 |924|2|115|692|7|234|
| HOG 线性核，步长 4 |139|6|13|72|3|33|
| HOG 径向基核，步长 4 |326|3|16|147|32|40|
| HOG 线性核，步长 8 |163|6|16|87|5|42|
| HOG 径向基核，步长 8 |362|3|19|178|41|49|

固定原阈值时，P 组投影减增益的完整定位率差为 0.35 个百分点，按几何重采样的 95% 区间为 −0.43 至 1.22。单环误拆率差为 −27.26 个百分点，区间为 −30.56 至 −23.96。两种判据在 P 组均只得到 699 对合格坐标。投影法的失败中，453 幅在判别前已无合格坐标，另有 7 幅舍弃了合格坐标。P 组 288 幅孤立弱盘图中，114 幅在前置筛选时被判为空场。见[前置筛选统计](results/screen.csv)。

HOG 在 72 组独立几何生成的 1 728 个训练视窗内，仅使用进入判别的 185 幅单环和 1 129 幅双环。裁剪和特征参数见方案。没有复现整套检测器，不与原论文的 mAP 排名。HOG 只读局部灰度块，投影还用到两组模型的拟合信息，两者输入存在差别。

## 两项事后检查

原测试 P 的 164 次增益误拆中 163 次来自孤立强圆盘。对这 288 个视窗生成同一几何、背景与改变量模长的振幅圆盘。与纯相位图共用读出噪声，用二项抽稀或独立泊松增量耦合光子噪声。增益法从 6 次误拆变为 163 次，投影均为 4 次，但两次误拆的视窗不重合。以下是平滑背景内部视窗中满足振幅图增益法未误拆、相位图仅增益误拆的 60 个案例按相位图增益排序后的第 31 个。图中显示一致灰度范围 110–175。

![配对单圆盘例图](results/example.png)

再用另外 72 组几何的 576 张纯相位单环图单独标定两种阈值，各自允许 6 次误拆，复用同一 P 测试。增益阈值从 0.1240 升至 0.3968，误拆降至 8，完整定位降至 390。投影阈值从 0.2573 升至 0.2685，误拆降至 4，完整定位降至 688，但接受了 227 幅坐标超差的双扰动图，增益法为 79 幅。该分析是在观察 P 后设计，独立的是标定图，P 没有变成第二个独立测试。

![原标定与再标定](results/tradeoff.png)

横轴为单环误拆率，采用反双曲正弦刻度展开低误拆区。纵轴为双环完整定位率。折线由测试分数扫描得到，仅圆点和方块使用独立标定阈值。数字标出完整定位数，水平虚线为两点坐标均合格的比率。

## 复算

在 YOLO26_nearfield_dataset/training 目录运行。依赖原实验环境，另需 scikit-learn、Matplotlib。验证时使用 Python 3.12.16、PyTorch 2.11.0 CPU、OpenCV 4.11、NumPy 2.3.5、SciPy 1.17.0、scikit-learn 1.8.0。以下命令检查存档，不需要重新推断。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=dense_v12/hog
python "$p/check.py"
python "$p/analyze.py" "$p/results"
python "$p/summary.py"
python "$p/plot.py"
python "$p/example.py"
```

从头运行时，将脚本复制到临时同级目录，独立生成结果，保留原存档。分析脚本校验标定、训练与测试之间的图像哈希隔离，同时核对原图和原有记录。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=$(mktemp -d dense_v12/replay.XXXXXXXX)
cp dense_v12/hog/*.py "$p/"
python "$p/simulate.py" "$p/work"
python "$p/analyze.py" "$p/work" "$p/results"
python "$p/audit.py" "$p/work" "$p/results"
python "$p/check.py" "$p/work" "$p/results"
python "$p/phase_check.py"
python "$p/summary.py"
python "$p/plot.py"
python "$p/example.py"
diff -u dense_v12/hog/results/results.csv "$p/results/results.csv"
diff -u dense_v12/hog/results/phase_summary.csv "$p/results/phase_summary.csv"
diff -u dense_v12/hog/results/matched.csv "$p/results/matched.csv"
```

统计表中 C、P 为测试组名，逐图数据中 state 的 C、W、CW 分别为孤立强盘、孤立弱盘和双盘。空分数表示没有进入单、双环二选一。置信区间条件为模型与阈值给定，重采样种子 1217，故 C 组区间末位可能与以往重采样不同。每个候选保留分数与像素 SHA-256 见 [逐图存档](results/scores.csv.gz) 和 [相位复核](results/phase_check.csv.gz)。
