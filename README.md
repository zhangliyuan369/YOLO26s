# YOLO26s 近场衍射环检测与定位

当前研究分支使用仿真数据，比较 YOLO26s 候选框和全图光学搜索，再通过局部相干拟合分离相邻光源并修正环心坐标。所有结果均为开发实验，尚未完成真实设备验证。

| 研究阶段 | 结果与复现 |
|---|---|
| Dense-v5 大视场多簇与椭圆拟合 | [最新实验](YOLO26_nearfield_dataset/training/dense_v5/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v5/results/eval_summary.csv) |
| Dense-v4 混合透射与无框召回 | [第四轮实验](YOLO26_nearfield_dataset/training/dense_v4/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v4/results/eval_summary.csv) |
| Dense-v3 多源联合拟合与残差补峰 | [第三轮实验](YOLO26_nearfield_dataset/training/dense_v3/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v3/results/eval_summary.csv) |
| Dense-v2 弱源和亚像素定位 | [第二轮实验](YOLO26_nearfield_dataset/training/dense_v2/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v2/results/summary.csv) |
| Dense-v1 光学先验与多峰对照 | [第一轮密集场景实验](YOLO26_nearfield_dataset/training/dense_v1/README.md) |
| YOLO26s 50 轮检测基线 | [训练与重启](YOLO26_nearfield_dataset/training/README.md) · [数据划分](YOLO26_nearfield_dataset/DATASET_READY_FOR_TRAINING.md) |
| 仿真和标注 | [工程文档](YOLO26_nearfield_dataset/README.md) · [v4 标注规则](YOLO26_nearfield_dataset/RING_INSTANCE_ANNOTATION_POLICY_V4.md) |

2026-12-14 的 Dense-v5 在 96 张多簇仿真图上比较两种候选区搜索。加入椭圆包络后，两者均通过 85 张。当前单线程 CPU 上，光学搜索路线每图中位耗时 377 ms，YOLO26s 路线为 1,034 ms。

2026-12-13 的 Dense-v4 在 1,920 张多源仿真图上比较冻结的 v3 与新的条纹筛选流程。源数正确且全部中心误差 ≤ 1 px 的图像由 984 张增至 1,858 张。纯光学对照通过 1,863 张，当前 256 px 裁片实验未显示检测框有明确优势。含吸收椭圆组仍有误报。v1 已用作训练资料，不能充当新定位头的测试集。

从仓库根目录复核已归档结果，仅需 Python、NumPy 和 SciPy。

```bash
cd YOLO26_nearfield_dataset/training
python dense_audit.py
python weak_audit.py
python joint_audit.py
python mixed_audit.py
python wide_audit.py
```

历史数据批次用于追溯不同版本的仿真和标注。已过期的单轮试跑、生成缓存和重复权重从当前分支移除，旧记录可通过 Git 提交 be1d787 查阅。新训练的输出保存在本地 runs、plans 和 logs 目录中。
