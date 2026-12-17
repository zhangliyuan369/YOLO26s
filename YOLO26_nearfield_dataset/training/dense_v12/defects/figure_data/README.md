# 相邻缺陷检测的图与数据

复用已有仿真和阈值。两组示例为测试结束后选取，不能代替总体结果。未使用强激光装置实测图像。

1. 图 1 展示同一局部区域加入弱缺陷前后的近场灰度。第 1 行为混合调制 C（946009，条纹背景），第 2 行为纯相位调制 P（946036，平滑背景）。白圈为设定位置，白线长 10 像素。横坐标从原中心指向新增中心，间距 6 像素。profiles.csv 记录双线性插值得到的剖面。examples.csv 记录图像摘要、检测数和判据值。未获得双缺陷解时不计算分数。
2. 图 2 取图 1(b)、(d)，每行从左至右为残差 r、预测增量 d、投影 Pr 与 Pd。r 与 Pr 共用 max|r|，d 与 Pd 共用 max|d|。fields.csv 保存插值和显示归一化之前的取样值，坐标相对于所选单缺陷解的中心。norm_ratio_d 是投影前后预测增量的范数之比 ‖Pd‖/‖d‖。
3. 图 3 由原有双缺陷图按间距分层得到。separation.csv 每行 288 幅，灰柱为两点均距真值不超过 1 像素的候选对占比。两条线为两种方法最终准确定位两点的图像比例。每组包含同一场景的不同视窗，分母并非独立物理样本数。
4. 图 4 比较改变阈值时的误拆率和完整定位率。thresholds.csv 为完整扫描值，operating_points.csv 为标定点。横轴分母 576，纵轴分母 1152。为看清误拆较少的区域，混合和纯相位分别显示 0～3% 和 0～30%。B 为原标定，Pcal 为纯相位重标定。

在 YOLO26_nearfield_dataset/training 目录沿用 dense_v12/defects 的实验环境，将 replot.py 放在 evaluate.py 同目录运行。额外依赖 Matplotlib。图中的字形受本地字体影响，统计口径与字体无关。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
python dense_v12/defects/replot.py "$out"
```

原始记录所在仓库为 https://github.com/zhangliyuan369/YOLO26s ，分支为 codex/nearfield-baseline-validation，所用数据版本为 c83cbb75f71440a8bcb7d5a157ea5df387583136。
