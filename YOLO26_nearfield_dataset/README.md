# YOLO26 近场图像缺陷数据集工程

本工程目前按两类目标构建纯仿真数据：`diffraction_ring`（一个衍射中心的一组环纹标一个目标）和 `dark_spot`。划痕不在当前类别范围内。

## 当前标注规则：重叠环按独立实例保留（v4，2026-12-09）

依据研究者确认，每个可辨认的衍射源单独标框；环纹重叠、框相交或大小环套叠都不合并，也不因中心距阈值排除。54 张边界对照图已登记为双实例。新数据请使用 `Profile="small_defect_overlap"`，具体规则见 [RING_INSTANCE_ANNOTATION_POLICY_V4.md](RING_INSTANCE_ANNOTATION_POLICY_V4.md)。历史批次仍保留原有配置和报告，不能把历史统计改写成 v4 结果。

## 可以开始首轮训练（2026-12-09）

首轮数据已准备好，并已分别实际完成 YOLO26n 和 YOLO26s 的 1 轮训练与 2048×2048 完整母图验证。603 张训练切块、9 张验证母图均可用，权重和日志已保存。详见 [可训练状态](DATASET_READY_FOR_TRAINING.md) 和 [训练入口说明](training/README.md)。下一步用 `training/train_yolo26s.py --epochs 50 --batch 4` 开展最多 50 轮探索性基线，数据完善随后按错误分析推进。

## 当前数据准备状态（2026-12-09）

已准备 94 张母图的探索性试训候选集（75 train、9 val、10 development-test），包含 1,435 个环和 562 个暗斑；导出 774 张 768×768 切块，其中 603 张用于训练。候选集尚未全量人工签核；已分别完成 YOLO26n 和 YOLO26s 的 1 轮完整训练流程检查，50 轮基线尚未运行。状态、配置及下一步见 [v4 数据状态](annotation_experiments/ring_instance_v4_tpa2d7288a_7b99_480e_93bb_5f8ba02ab87e/DATASET_STATUS_AND_NEXT_STEPS.md)。验证需明确采用原分辨率整图或固定滑窗回映射；现有 YAML 只指定图像清单。

另完成 [3 张强弱近邻环校准及辅助复核](separability_experiments/nested_ring_calibration_v1_20261209_163100/VISUAL_REVIEW.md)：矩形框包含 2/3、径向支撑圆包含 0/3，最终图像双源归属仍有歧义，均不纳入训练候选。入口为 [generate_nested_ring_calibration.m](matlab/generate_nested_ring_calibration.m)。

## 历史：近邻环约束与8场景验证（2026-12-08）

新增独立配置 `small_defect_separable`：以主环纹支撑约束中心间距，并在最终8位图像上检查参考明暗条纹。已实际生成 **8 张母图、162 个环、67 个暗斑、72 张768切块**；全部229个目标的原像素局部已做代理目审。训练切块无截断；PNG质量重算、像素复现、坐标回映射及48文件静态检查均通过。没有训练模型。

这是一套偏保守的候选筛选：旧12个疑难实例由间距约束拦住，观测条纹指标单独仍不能排除它们。部分原先可辨的近邻环也被间距约束拒绝，须通过参数矩阵确定后续基线与疑难集边界。

- [改动、实际结果与限制](SEPARABILITY_VALIDATION.md)
- [8场景与全部目标图库](generated_datasets/run_20261208_193244_seed_20263000/development_qa/index.html)
- [新代码入口](matlab/generate_separability_validation.m)
- [已有结果路径](separability_run_paths.json)

运行 `addpath("matlab"); runFolder = generate_separability_validation;` 可另建新批次。

## 历史：100 场景开发候选批次（2026-12-08）

已实际生成 **100 张 2048×2048 母图，1,609 个环、630 个暗斑**，原始划分为 train/val/test=80/10/10；导出 **828 张 768×768 切块**。标签格式、种子、配额、目标完整覆盖、训练框 4px 余量及固定评估网格检查均通过。全部目标的真值裁剪回映射核验通过。**本轮未开始 YOLO 训练。**

抽样复核了全部 100 张总览和 251 个唯一目标的原像素局部。发现 **6 张图中的 12 个近邻环存在视觉归属歧义**，原始批次完整保留，另建整场景隔离清单。临时开发集合为 **94 张母图、774 张切块**（75/9/10 母图，603/81/90 切块），其余标签仍未全部逐一目审。

- [完整生成与审核报告](DEVELOPMENT_100_REPORT.md)
- [原始100张母图](generated_datasets/run_20261208_180135_seed_20262000/)
- [分页图像审核](generated_datasets/run_20261208_180135_seed_20262000/development_qa/index.html)
- [疑难实例与隔离说明](generated_datasets/run_20261208_180135_seed_20262000/development_qa/VISUAL_REVIEW.md)
- [临时整图配置](generated_datasets/run_20261208_180135_seed_20262000/development_qa/provisional_baseline_lists/parents_data.yaml) / [临时切块配置](generated_datasets/run_20261208_180135_seed_20262000/development_qa/provisional_baseline_lists/tiles_data.yaml)

再次生成新批次可运行 `generate_nearfield_development`；该入口会创建新目录，不是读取本批数据。最新路径保存在 `development_run_paths.json`。默认不传 Profile 的统一入口仍是 literature 分支。前期 20 张标签修订与 6 场景验证见 [历史验证报告](REVISION_VALIDATION.md)。

## 旧版小损伤完整场景试制

单损伤扫描后，先生成 20 张带背景和自动标签的小损伤预览：

```matlab
runFolder = generate_small_defect_pilot;
```

该入口采用半径 40/60/80 μm、距离 100 mm、相对软边 0.1，在单平面上相干叠加各损伤的传播扰动。包括环、暗斑、混合、弱目标、密集和无缺陷六种场景。所有图保存带框预览，并自动生成 qa/ 中的标签审计、原像素目标裁剪及 640/1024 缩放检查图。

统一入口也支持 `generate_yolo_dataset(Profile="small_defect_pilot",SceneCount=20,PreviewCount=20)`；不传 Profile 时仍运行下述文献范围分支。

详细模型、标注规则和从试制到正式数据集的里程碑见 [数据集构造说明](DATASET_CONSTRUCTION.md)。
## 最新审核和切块诊断

已复核 20 张试制图的全部 426 个原像素目标局部，整理低可见性和重叠目标。新增 [试制审核报告](PILOT_REVIEW.md) 与 [下一批开发集规格](NEXT_DEVSET_SPEC.md)。当前发现环框范围需统一、暗斑形状较集中，先修订再扩充。

可对已有母图运行（不重新仿真）：

```matlab
reviewFolder = review_small_defect_pilot("已有运行目录");
tileFolder = export_nearfield_tiles("已有运行目录",TileSize=768,Overlap=128);
```

切块诊断保留全部框交集，包括很小的截断残片；其 data.yaml 仅供管线检查，正式训练前须完成报告中的标注和边界处理。母图划分由所有切块继承，评估应回到母图坐标。

## 先扫描单损伤参数

在 `matlab` 文件夹运行：

```matlab
scan_ring_parameters
```

默认比较半径 `[20 40 60 80 120 200] μm` 与距离 `[20 50 100 200 500 1000] mm` 的 36 个组合。输出到独立的 `parameter_scans/scan_.../`，包含固定显示亮度的对比总图、16 位无噪/带噪局部图、8 位带噪预览、尺寸与对比度统计以及中文报告。局部图保持 16 μm/像素，每格覆盖 4.096 mm，并非缩小整幅图。扫描不改变当前数据集生成器的默认分布。

```matlab
% 只扫描较小损伤和较短距离
scan_ring_parameters(Radii_um=[20 40 60],Distances_mm=[50 100 200])

% 运行三个代表组合的径向积分/二维 FFT 方法交叉检查
% 把路径替换为本次 scan_ring_parameters 返回的目录
verify_ring_parameter_scan(OutputDirectory="本次扫描目录")
```

每个组合自动加密积分与像元采样，记录收敛差异。扫描固定相对软边宽度为半径的 0.1，属于候选形状假设，和原生成器固定 16 μm 软边不同。筛选结果先用于后续二维复杂场景复核，不能直接当作真实损伤分布。详见 [数值方法](NUMERICAL_METHOD.md)。
## 生成仿真数据和 YOLO 标签

在 MATLAB 中切换到本目录下的 `matlab` 文件夹，运行：

```matlab
generate_yolo_dataset(SceneCount=20)
```

程序按 `ring_only`、`dark_only`、`mixed`、`weak`、`crowded` 和 `background_only` 场景循环生成样本，输出到新建的 `generated_datasets/run_seed_...` 文件夹。默认按 80/10/10 划分 train、val、test；每个运行目录都包含 YOLO 标准目录和自己的 `data.yaml`（新生成的配置记录该运行目录的绝对路径）。小批检查时可以用：

```matlab
generate_yolo_dataset(SceneCount=6, PreviewCount=6)
```

参数说明：

- `SceneCount`：生成的完整图像场景数。
- `Seed`：控制场景和划分随机性，同样的种子与代码版本可复现参数和划分。
- `SplitRatios`：train、val、test 比例，默认 `[0.8 0.1 0.1]`。
- `PreviewCount`：额外保存带框预览的场景数，默认 12。
- `OutputRoot`：运行目录的父目录，默认是 `generated_datasets`。

标签是 YOLO 的 `class cx cy width height` 归一化格式，类别 ID 为 0=`diffraction_ring`、1=`dark_spot`。无目标场景也会写空标签文件。预览图中红框表示衍射环，绿框表示暗斑。

## 文献范围分支的自动标注规则

- 衍射环：对每个仿真衍射中心单独做菲涅耳传播；取平均绝对强度扰动达到 0.03 的最外径作为可见范围，并生成一个方框。这个规则是可复现的仿真标注约定，重叠环和背景可能使实际图像可见范围与单目标范围不同，需检查 `previews/`。
- 暗斑：按仿真生成的非规则暗斑轮廓、边缘过渡宽度生成框。
- 目标超出图像边缘时，框裁剪到图像范围。

## 输出目录结构

每次运行创建独立目录，避免覆盖先前数据：

- `images/{train,val,test}/`：2048×2048 灰度 PNG。
- `labels/{train,val,test}/`：YOLO 文本标签。
- `metadata/{train,val,test}/`：图像对应的种子、仿真参数、传播检查和标注框记录。
- `previews/{train,val,test}/`：前 `PreviewCount` 张带框预览。
- `data.yaml`、`manifest.json`：训练配置和本次生成摘要。

训练时把 Ultralytics 的数据配置指向该次运行目录中的 `data.yaml`。

## 仿真边界

当前成像参数仍未经实际设备标定，图像背景和相机噪声也是合成的。该数据可以用于开发仿真数据生成、YOLO 标签管线和仿真域基线；它衡量的是模型对当前仿真分布的表现，不能单独证明对真实设备图像的检测效果。后续应根据实验设备参数和实测图像逐步校准模型，再把真实图像作为独立验证数据。

