# 单帧相干衍射图像中的重叠环系辨识与亚像素定位

当前以光学期刊论文为目标，研究无背景参考图时，怎样从同一曝光中的复合条纹判断可辨环心数量并估计坐标。当前方法从原始图像中去掉单个环系的位置、形状和相位曲率等参数的局部变化，再核查剩余信号能否支持第二个环心。

[英文论文工作稿](YOLO26_nearfield_dataset/training/dense_v12/manuscript.md) · [Dense-v12 跨成像模型实验](YOLO26_nearfield_dataset/training/dense_v12/README.md) · [论文问题与既有工作](PAPER.md)

换用硬边圆盘菲涅耳积分与新的相机噪声模型后，沿用既有阈值。增益与投影联合补查在 1,152 张双环图中完整定位 888 张，仅用增益为 873 张。两者均误拆 1/576 张单环图。改进集中在条纹背景，6 px 组的差异仍不确定。

当前没有可用的真实近场图像，结果限于数值模拟。大型装置的应用背景与实测标注方案保留在[学位论文资料](RESEARCH_SCOPE.md)，不作为当前期刊实验的前提。

| 研究阶段 | 结果与复现 |
|---|---|
| Dense-v12 硬边圆盘、相机噪声与固定判据迁移 | [结果与复现](YOLO26_nearfield_dataset/training/dense_v12/README.md) · [主检验](YOLO26_nearfield_dataset/training/dense_v12/results/paired.csv) · [推理计时](YOLO26_nearfield_dataset/training/dense_v12/results/cpu.json) |
| Dense-v11 精修顺序、标定敏感性与候选补查 | [失败与追加检验](YOLO26_nearfield_dataset/training/dense_v11/README.md) · [配对比较](YOLO26_nearfield_dataset/training/dense_v11/results/comparisons.csv) |
| Dense-v10 条纹背景与边缘截断下的双环精修 | [三套网络与复现](YOLO26_nearfield_dataset/training/dense_v10/README.md) · [配对统计](YOLO26_nearfield_dataset/training/dense_v10/results/paired.csv) |
| Dense-v9 单环切空间投影与弱环辨识 | [方法与实验](YOLO26_nearfield_dataset/training/dense_v9/README.md) · [预设方案](YOLO26_nearfield_dataset/training/dense_v9/protocol.md) |
| Dense-v8 弱环数量判别与成像尺度 | [间距对照](YOLO26_nearfield_dataset/training/dense_v8/README.md) · [预设方案](YOLO26_nearfield_dataset/training/dense_v8/protocol.md) |
| Dense-v7 无参考单帧环系数量与位置估计 | [第七轮实验](YOLO26_nearfield_dataset/training/dense_v7/README.md) · [配对差值](YOLO26_nearfield_dataset/training/dense_v7/results/paired.csv) |
| Dense-v6 背景配准与历史帧偏差 | [第六轮实验](YOLO26_nearfield_dataset/training/dense_v6/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v6/results/eval_summary.csv) |
| Dense-v5 大视场多簇与椭圆拟合 | [第五轮实验](YOLO26_nearfield_dataset/training/dense_v5/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v5/results/eval_summary.csv) |
| Dense-v4 混合透射与无框召回 | [第四轮实验](YOLO26_nearfield_dataset/training/dense_v4/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v4/results/eval_summary.csv) |
| Dense-v3 多源联合拟合与残差补峰 | [第三轮实验](YOLO26_nearfield_dataset/training/dense_v3/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v3/results/eval_summary.csv) |
| Dense-v2 弱源和亚像素定位 | [第二轮实验](YOLO26_nearfield_dataset/training/dense_v2/README.md) · [分组结果](YOLO26_nearfield_dataset/training/dense_v2/results/summary.csv) |
| Dense-v1 光学先验与多峰对照 | [第一轮密集场景实验](YOLO26_nearfield_dataset/training/dense_v1/README.md) |
| YOLO26s 50 轮检测基线 | [训练与重启](YOLO26_nearfield_dataset/training/README.md) · [数据划分](YOLO26_nearfield_dataset/DATASET_READY_FOR_TRAINING.md) |
| 仿真和标注 | [工程文档](YOLO26_nearfield_dataset/README.md) · [v4 标注规则](YOLO26_nearfield_dataset/RING_INSTANCE_ANNOTATION_POLICY_V4.md) |

Dense-v11 发现精修后重新判数对少数单环标定样本敏感。独立追加实验保留已有双环，补查原先被拒的第二中心。主网络由 1,031/1,280 提高到 1,075/1,280，单环误拆仍为 2/640。相对仅用拟合增益补查，增加 19 张完整定位。

Dense-v10 固定每张图的数量判断，在 2,080 张新仿真图上测试融合精修。主网络完整定位 992/1,280 张双环图，相同拟合预算的网络对照为 916/1,280。三次训练平均提高 4.74 个百分点。改善集中在条纹背景，6 px 组未见确定收益。

Dense-v9 用 1,792 张新仿真图检验单环误拆与弱环漏判。常规组相对仅重调增益阈值，双环完整定位从 412/512 提高到 427/512，单环误拆从 7/256 降至 0/256。组合扰动下双环改善尚不确定。

Dense-v8 在 24 组新几何上复核了 Dense-v7 的间距效应。学习型恢复与傅里叶限幅均接相干拟合，在 6–8 px 时分别通过 85/96 和 37/96 张双环图，在 10–12 px 时均通过 79/96。另 16 组尺度、振幅比和相位对照提示，弱环数量判别值得单独建模。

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
python fringe_audit.py
python similarity_audit.py
python similarity_swap.py
python tangent_audit.py
python paired_audit.py
python refine_audit.py
python rescue_audit.py
```

历史数据批次用于追溯不同版本的仿真和标注。已过期的单轮试跑、生成缓存和重复权重从当前分支移除，旧记录可通过 Git 提交 be1d787 查阅。新训练的输出保存在本地 runs、plans 和 logs 目录中。
