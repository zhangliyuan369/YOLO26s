# YOLO26s 近场衍射环检测与定位

当前研究分支使用仿真数据，通过 YOLO26s 找出近场衍射环候选区，在局部光学响应图上区分相邻光源并修正中心坐标。所有结果均为开发实验，尚未完成真实设备验证。

| 研究阶段 | 结果与复现 |
|---|---|
| Dense-v2 弱源和亚像素定位 | [最新实验](YOLO26_nearfield_dataset/training/dense_v2/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v2/results/summary.csv) |
| Dense-v1 光学先验与多峰对照 | [第一轮密集场景实验](YOLO26_nearfield_dataset/training/dense_v1/README.md) |
| YOLO26s 50 轮检测基线 | [训练与重启](YOLO26_nearfield_dataset/training/README.md) · [数据划分](YOLO26_nearfield_dataset/DATASET_READY_FOR_TRAINING.md) |
| 仿真和标注 | [工程文档](YOLO26_nearfield_dataset/README.md) · [v4 标注规则](YOLO26_nearfield_dataset/RING_INSTANCE_ANNOTATION_POLICY_V4.md) |

2026-12-13 的 Dense-v2 多源评估中，1,296 张图有 1,223 张达成所有中心误差均 ≤ 1 px 且没有多报。当前剩余问题主要集中在三源场景。v1 已用作训练资料，不能充当新定位头的测试集。

从仓库根目录复核已归档结果，仅需 Python、NumPy 和 SciPy。

```bash
cd YOLO26_nearfield_dataset/training
python dense_audit.py
python weak_audit.py
```

历史数据批次用于追溯不同版本的仿真和标注。已过期的单轮试跑、生成缓存和重复权重从当前分支移除，旧记录可通过 Git 提交 be1d787 查阅。新训练的输出保存在本地 runs、plans 和 logs 目录中。
