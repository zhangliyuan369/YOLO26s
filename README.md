# 大型高功率激光装置近场图像的缺陷线索检测与定位

以中国神光Ⅲ和美国国家点火装置（NIF）的公开研究为背景，研究近场图像中哪些环纹值得复核、相邻环系能否分开，以及环心能定位到什么精度。详见[课题背景、论文引言与实测验证方案](RESEARCH_SCOPE.md)。

当前结果来自自建仿真，尚无两套装置的实测验证。YOLO26s 与光学搜索分别提出候选，相干多源拟合估计图像坐标。物理缺陷确认还需要独立检查证据。

| 研究阶段 | 结果与复现 |
|---|---|
| Dense-v6 背景配准与历史帧偏差 | [最新实验](YOLO26_nearfield_dataset/training/dense_v6/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v6/results/eval_summary.csv) |
| Dense-v5 大视场多簇与椭圆拟合 | [第五轮实验](YOLO26_nearfield_dataset/training/dense_v5/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v5/results/eval_summary.csv) |
| Dense-v4 混合透射与无框召回 | [第四轮实验](YOLO26_nearfield_dataset/training/dense_v4/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v4/results/eval_summary.csv) |
| Dense-v3 多源联合拟合与残差补峰 | [第三轮实验](YOLO26_nearfield_dataset/training/dense_v3/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v3/results/eval_summary.csv) |
| Dense-v2 弱源和亚像素定位 | [第二轮实验](YOLO26_nearfield_dataset/training/dense_v2/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v2/results/summary.csv) |
| Dense-v1 光学先验与多峰对照 | [第一轮密集场景实验](YOLO26_nearfield_dataset/training/dense_v1/README.md) |
| YOLO26s 50 轮检测基线 | [训练与重启](YOLO26_nearfield_dataset/training/README.md) · [数据划分](YOLO26_nearfield_dataset/DATASET_READY_FOR_TRAINING.md) |
| 仿真和标注 | [工程文档](YOLO26_nearfield_dataset/README.md) · [v4 标注规则](YOLO26_nearfield_dataset/RING_INSTANCE_ANNOTATION_POLICY_V4.md) |

2026-12-14 的 Dense-v6 在同一批 256 张固定纹理双环裁片上，使用错位的无环参考图时通过 178 张，估计平移后通过 249 张。另取 24 组仿真发现，历史参考帧中的旧环可能抵消当前帧的持续环纹。当前异常检测与跨帧变化检测应分别评价。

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
python nearfield_audit.py
```

历史数据批次用于追溯不同版本的仿真和标注。已过期的单轮试跑、生成缓存和重复权重从当前分支移除，旧记录可通过 Git 提交 be1d787 查阅。新训练的输出保存在本地 runs、plans 和 logs 目录中。
