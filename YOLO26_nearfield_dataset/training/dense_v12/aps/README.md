# 等半径圆盘相位对照与环心判别实验

[相位统计](phase.csv) · [配对视窗](shared.csv) · [判据对照](methods.csv)

## 数据与解释

- [判别示例](cases.png)、[候选得分](paired.png)和[判据对照](methods.csv) 复用[实验 C 的逐图记录](../results/confirm.jsonl.gz)。示例在测试后选取。两个主判据共用拟合解，标定时各自允许 576 幅单环中的 6 幅误拆。测试时在 1 152 幅双扰动图中，拟合增益和投影分别完整定位 722、924 幅。判为双环且两点误差均不超过 1 像素才算完整定位。投影法还多接受了 32 幅坐标超差的图。
- [阈值变化](methods.csv)中差值为原图投影减去对应方法，以百分点计。区间固定标定阈值，按 72 组几何配对重采样 10 000 次。信息准则、无投影和恢复图投影为事后对照。[小间距实验](orders.png)的[解析场计算](orders.csv)仅检验小间距展开的阶次。
- [相位对照](phase.png)新增[等半径相位仿真记录](phase.jsonl.gz)。24 组几何、两种背景、两个视窗、两个间距和三个相位共 576 幅。相位组内共用读出噪声，光子计数用泊松增量耦合。不同相位分别拟合坐标，再在同一幅图上比较两种判据。[全部视窗](phase.csv)和[三个相位下均有合格坐标的视窗](shared.csv)分开统计。后一项用于考察判别环节，不能用作总体成功率。补充实验沿用既定阈值，未并入实验 C。
- 数据均为模拟。6 像素是圆盘测试的最小间距。结果不能据此确定仪器分辨极限。

## 复核

从仓库的 YOLO26_nearfield_dataset/training 目录运行。使用与实验 C 相同的 Python 环境，计算和绘图需 PyTorch、OpenCV、NumPy、SciPy、threadpoolctl、Matplotlib 及 Pillow。脚本将更新本目录中的统计表和图像。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python dense_v12/aps/controls.py
python dense_v12/aps/report.py
python dense_v12/aps/plots.py
```

在 Linux 上从头重跑相位实验并比较解压后的逐行记录。程序会先校验既有推断代码和权重的指纹。新文件名必须尚未使用。

```bash
mkdir -p runs
python dense_v12/aps/paired_phase.py runs/phase_check.jsonl.gz
cmp <(gzip -dc runs/phase_check.jsonl.gz) <(gzip -dc dense_v12/aps/phase.jsonl.gz)
```

不同数值库和平台下的浮点末位可能有差异。当前环境中第二次运行与存档解压后的逐行记录完全一致。
