# 强激光近场图像中的相邻缺陷检测

单帧近场图像中，相邻弱缺陷有时只改变原有条纹的明暗。单缺陷中心略有偏移也会留下类似的弧纹。为判断第二处缺陷是否存在，先分别拟合一处和两处缺陷，再从观测残差与预测光强增量中扣除单缺陷参数变化的一阶分量，比较剩余条纹的相关性。各判据共用候选坐标。

## 当前结果

在数值仿真中固定一处强缺陷，在距其 6 像素处加入弱缺陷。分别检测两张图，只有两图缺陷数均正确且每个中心一一匹配后误差不超过 1 像素才算成功。72 组几何共 576 对，拟合增益法通过 275 对（47.74%），残差投影通过 435 对（75.52%）。按几何组配对重采样 10,000 次，差值为 27.78 个百分点，95% 置信区间为 24.13～31.42 个百分点。恢复图上做相同投影通过 434 对，与原图投影仅相差 1 对，差值区间跨零。

另用空场、单缺陷和间距 6、8、10、12 像素的双缺陷图逐点统计。每组 2,016 个视窗、2,880 个标注点次。

| 调制类型 | 拟合增益 → 残差投影 | 误报数变化 | 漏检数变化 |
|---|---|---:|---:|
| 混合调制 | 召回率 79.72% → 86.74% | 110 → 141 | 584 → 382 |
| 纯相位 | 精确率 79.40% → 87.95% | 581 → 307 | 640 → 640 |

仿真假定缺陷位于同一平面，每个局部视窗内有 0～2 处。尚无装置实测验证。纯相位组的改善主要来自减少误拆。投影无法纠正候选位置，6 像素是测试下限，不能用作仪器分辨极限。

## 复核入口

- [单帧配对设计](YOLO26_nearfield_dataset/training/dense_v12/defects/protocol.md) · [逐点结果](YOLO26_nearfield_dataset/training/dense_v12/defects/points.csv) · [配对结果](YOLO26_nearfield_dataset/training/dense_v12/defects/success.csv) · [置信区间](YOLO26_nearfield_dataset/training/dense_v12/defects/intervals.csv)
- [按间距分析定位误差](YOLO26_nearfield_dataset/training/dense_v12/defects/figure_data/separation.csv) · [纯相位阈值与误拆](YOLO26_nearfield_dataset/training/dense_v12/hog/results/phase_summary.csv)
- [图件数据说明](YOLO26_nearfield_dataset/training/dense_v12/defects/figure_data/README.md) · [四图重绘](YOLO26_nearfield_dataset/training/dense_v12/defects/replot.py) · [相关文献](YOLO26_nearfield_dataset/training/dense_v12/hog/reading.md)

[复算步骤](YOLO26_nearfield_dataset/training/dense_v12/defects/README.md) · [实验版本 60d914f](https://github.com/zhangliyuan369/YOLO26s/commit/60d914f590649531821c09fe0305bb20f27ced69)。从存档预测运行 `evaluate.py` 和 `verify.py` 即可复核两张主表和置信区间。四幅图使用 `replot.py` 重绘。
