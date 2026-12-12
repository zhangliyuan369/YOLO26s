# 近邻环可分辨性约束：小批验证

本轮已改进 MATLAB 生成器并实际生成 **8 张 2048×2048 母图，162 个环、67 个暗斑，共 229 个独立目标**。全部目标的原像素局部与带框图均已复核。旧 100 张母图、标签及隔离清单保留；没有启动 YOLO 训练。

## 新版生成规则

新增统一入口参数 Profile="small_defect_separable"，配置 small_defect_separable_v3，质量规则 observed-annular-pair-v2。物理参数仍是半径 40/60/80 μm、传播距离 100 mm、波长 351 nm、物方采样 16 μm/px、4×4 像素面积积分。没有放大损伤，也没有锐化或局部对比度增强。

1. **中心间距约束**：d ≥ max[24 px, 0.65(Ri+Rj)]。Ri、Rj 为孤立参考图的主环纹支撑半径，不是物理损伤半径。原有源支撑分离条件继续满足，外侧条纹和标注框仍可重叠。
2. **最终图像检查**：在最终输出的 8 位含噪图像上，以已知仿真背景归一化，在参考明暗条纹附近分 8 个角区检查。至少 5 个角区的明暗差达到 max[1%背景, 3σ]，且对应局部极值的半径偏差 ≤2px。噪声项含相机及量化方差；中位数抑制稀疏脉冲影响。
3. **场景完整性**：所有仿真源均须保留可见标签、通过原形态检查。失败时拒绝整候选并重新布置环的位置，最多 6 次；源尺寸、强弱参数、暗斑和相机参数保持不变。失败图像、标签、配置和失败原因放入 rejected_candidates，不进入 images/。

这些是利用已知仿真中心、背景和参考条纹的候选质量规则，不能当作独立检测器或真实仪器分辨率的证明。

## 旧样本回归与保守程度

对旧 1,609 个环重新筛查：549 个不满足间距门槛，1 个不满足观测门槛，联合通过 1,059 个。之前标记的 6 张图、12 个融合疑难环全部由间距门槛拦住；这 12 个仍会通过观测条纹检查。因此不能宣称观测指标单独解决了融合识别。

原先目审“未见明显问题”的 140 个环中，67 个也会被间距规则排除。该门槛偏保守，适合先构建清晰基线；被排除不代表必定不可辨。S001(7/8)、S004(1/2、7/8)、S007(7/8) 四对已选重叠对照仍保留，中心距约 40–43px。旧数据没有据此删除标签或调整隔离清单。

- [原像素融合案例](separability_experiments/observed_pair_v2_20261208/previous_ambiguous_pairs.png)
- [保留的部分重叠案例](separability_experiments/observed_pair_v2_20261208/preserved_partial_overlap_pairs.png)
- [回归统计](separability_experiments/observed_pair_v2_20261208/regression_summary.json)

## 实际生成结果

| 项目 | 本批结果 |
|---|---|
| 母图与划分 | 8 张，train/val/test=4/2/2 |
| 独立目标 | 环 162、暗斑 67，共 229 |
| 环框长边 | 47.20–79.73 px，占整图宽约 2.3%–3.9% |
| 最小环中心距 | 38.59 px |
| 环框有交集的对数 | 39 对，最大 IoU=0.1747 |
| 候选拒绝与重试 | 2 张候选被保存；第 7 场景第 3 次布置通过，其余首次通过 |
| 768×768 切块 | 72 张，train/val/test=36/18/18 |
| 切块标签 | 421 个实例；同一母图目标可出现多次 |
| 空块 | 14 张 |
| 截断交集标签 | 49 个，均在 val/test；其中 12 个小残片，最短边约 1.20px |

本批种子 20263001–20263008；本批内及相对旧100均无重复种子或重复母图。所有生成源都有标签，无不可见源遗漏。训练切块采用 4px 框余量，截断目标为零；val/test 采用固定 3×3 网格并保留所有正面积交集，不能把其小残片当作完整目标。全部 229 个母图目标至少有一个完整切块视图。

第一张被拒绝的密集候选中，环16附近有深暗斑遮挡，原源移除形态规则仍通过，最终图像检查拒绝。第二次布置的环37仅4/8角区通过，未达到5/8门槛。第三次布置通过。这些失败候选连同标签保留供追溯。[首个遮挡案例的原像素局部](generated_datasets/run_20261208_193244_seed_20263000/development_qa/rejected_01_ring_16_raw.png)。

本轮代理目审查看了7页原图、7页带框图及8张总览，229个目标未发现明显中心归属或框错位。弱环、部分环间重叠及局部暗斑遮挡仍有保留。这不是独立专家人工终审，也不是模型检测性能。

- [分页图像与全部目标](generated_datasets/run_20261208_193244_seed_20263000/development_qa/index.html)
- [逐目标目审记录](generated_datasets/run_20261208_193244_seed_20263000/development_qa/VISUAL_REVIEW.md)
- [母图 data.yaml](generated_datasets/run_20261208_193244_seed_20263000/data.yaml) / [切块 data.yaml](tile_experiments/tiles_768_tp1600800b_7787_455e_9ba3_51b5a6bfe7b2/data.yaml)
- [失败候选与参数](generated_datasets/run_20261208_193244_seed_20263000/rejected_candidates/)

## 验证证据

单环、可辨部分重叠双环、80μm/透过振幅0.88弱环三个正对照通过；空白、单调暗斑、严重模糊环及10px融合双环四个负对照被拒绝。第一版会误拒绝双峰弱环，已修正为匹配最近局部极值，并增加相应弱环回归对照。未完成的首轮保留在 run_20261208_192637_seed_20263000，标为调试记录，不纳入本批。

独立 JS 核验了 PNG 位深与尺寸、标签/元数据一致性、物理源支撑分离、中心间距、种子与图像哈希。切块坐标误差上限3.84×10⁻⁸px，全部父目标覆盖及训练框余量核验通过。全部8张保存PNG重新计算的逐环角区结果与生成时一致；首张完整重渲染像素完全一致。229个精确真值框经裁剪回映射后全部恢复、边缘误差为0。这是坐标管线验证，不是模型精度。MATLAB静态检查48个文件、0项诊断；43个MATLAB生成源文件快照及哈希核对通过。

- [正负对照](separability_experiments/observed_pair_v2_20261208/screen_controls.png) / [数值记录](separability_experiments/observed_pair_v2_20261208/screen_controls.json)
- [导出PNG重算与像素复现](generated_datasets/run_20261208_193244_seed_20263000/development_qa/serialized_observation_check.json)
- [独立切块几何](tile_experiments/tiles_768_tp1600800b_7787_455e_9ba3_51b5a6bfe7b2/independent_geometry_check.json) / [框余量及划分](tile_experiments/tiles_768_tp1600800b_7787_455e_9ba3_51b5a6bfe7b2/independent_guard_split_check.json)
- [真值坐标回映射](generated_datasets/run_20261208_193244_seed_20263000/development_qa/oracle_mapping_check.json)
- [静态检查](generated_datasets/run_20261208_193244_seed_20263000/development_qa/matlab_static_check.json)
- [MATLAB来源快照](generated_datasets/run_20261208_193244_seed_20263000/provenance/) / [核验代码及哈希](generated_datasets/run_20261208_193244_seed_20263000/development_qa/verification_provenance.json)

## 运行入口与下一步

在工程根目录使用 MATLAB：

    addpath("matlab");
    runFolder = generate_separability_validation;

此命令会重新生成独立目录。读取本轮已有结果可用 [separability_run_paths.json](separability_run_paths.json)。关键实现为 [布局配置](matlab/nearfield_model/separable_small_defect_config.m)、[观测检查](matlab/nearfield_model/observed_ring_quality.m)、[小批入口](matlab/generate_separability_validation.m)。

建议下一轮按“尺寸×强弱×中心距×暗斑遮挡”建立小型参数矩阵，确定清晰基线与疑难集的边界，再扩大数量。间距和观测门槛应保持为可调、可追溯配置，不能当作真实物理分界。
