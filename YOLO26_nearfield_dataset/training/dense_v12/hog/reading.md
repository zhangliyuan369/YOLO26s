# 近场衍射环文献取舍

2026-12-17。按上传批次 57a97a6 的 34 个 PDF 逐项登记，共 33 个不同的 Git 文件对象。核心文献定位到方法或结果，其他文献按摘要、题名或首页分流。下表用于决定引用范围，不表示已逐篇复现。

## 与环数判别直接相关

| 文献或主题 | 仓库内的文件名 | 用法 |
|---|---|---|
| [Chen 等，2006](https://doi.org/10.1117/12.659867) | L5xxoP_Detection of laser optic defects using gradient direction matching (10.1117_12.659867).pdf | 第 4 节末讨论重叠造成的伪亮斑、单环曲线拟合失效和边缘偏移。交代误判来源。 |
| [Yang 等，2018](https://doi.org/10.1017/hpl.2018.47) | O5jjze_Direct prejudgement of hot images with detected diffraction rings in high power laser system (10.1017_hpl.2018.47).pdf | 第 3.1 节及图 6。重叠率不足以预测识别成败，需考察干涉后中心结构。 |
| [Li 等，2020](https://doi.org/10.1364/OE.387987) | oe-28-7-10165.pdf | 式 (6)、式 (8)、图 6 和图 8。区分边界框重叠、计数及位置误差，与像素间距分开。 |
| 朱宏博，2023 | 大口径光学近场中复杂衍射环图样检测方法研究_朱宏博.pdf | 第 4 章图 4-6 与第 5 章表 5-5。HOG 与 SVM 判别重叠局部，提供本轮对照动机。 |

## 实验规范与应用背景

| 文献或主题 | 仓库内的文件名 | 用法 |
|---|---|---|
| [Kapoor 与 Narayanan，2023](https://doi.org/10.1016/j.patter.2023.100804) | Leakage and the reproducibility crisis in machine-learning-based science.pdf | 训练、标定和测试按几何分开，同一曝光的裁剪共同重采样。 |
| [Lin 等，2023](https://doi.org/10.1017/hpl.2023.1) | Applications of object detection networks in high-power laser systems and experiments.pdf | 高功率激光系统中的检测任务，适合研究背景。 |
| [Ben Soltane 等，2022](https://doi.org/10.1364/JOSAA.462367) | Estimating and monitoring laser-induced damage size on glass windows with a deep-learning-based pipeline.pdf | 损伤尺寸估计与在机监测，任务不同，留给学位论文。 |
| 冯博等，2013 | ICF终端光学元件损伤在线检测装置的研究_冯博.pdf | 终端光学元件在线检测装置和成像质量，作为仪器背景。 |
| [Hu 等，2024](https://doi.org/10.3390/app14125226) | y055XQ_The Prediction of Incremental Damage on Optics from the Final Optic Assembly in an ICF High-Power Laser Facili (10.3390_app14125226).pdf | 文件内为预印本 10.21203/rs.3.rs-3385331/v1。若引用增量损伤预测，查正式版。 |

## 相邻问题与写法参考

| 文献或主题 | 仓库内的文件名 | 用法 |
|---|---|---|
| [Kabuli 等，2026](https://doi.org/10.1364/OPTICA.570334) | optica-13-2-227.pdf | 无透镜测量中的信息量分析，不能用其结果证明本方法的分辨极限。 |
| [何文轩等，2024](https://doi.org/10.3788/gzxb20245302.0210001) | 基于BLOB区域和边缘特征分析的准直图像双光学目标识别方法_何文轩.pdf | 同刊写法可参考。准直双光学目标与相干环系的形成机制不同。 |
| [Shi 与 Zhu，2026](https://doi.org/10.1016/j.measurement.2025.118786) | Region-adaptive method for precise optical system alignment based on deep learning(科研通-ablesci.com).pdf | 光学系统装调。仅作相邻方向参考。 |
| [Qin 等，2025](https://doi.org/10.1088/1361-6382/ada864) | Qin_2025_Class._Quantum_Grav._42_045003_dual.pdf | 光学腔自动对准。与第二环心判别无直接对照。 |

## 学位论文的背景材料

| 文献或主题 | 仓库内的文件名 | 用法 |
|---|---|---|
| 靶增益背景 | Achievement of Target Gain Larger than Unity in an Inertial Fusion Experiment.pdf | 不纳入当前环数判据的性能比较。 |
| 惯性聚变背景 | Laser Compression of Matter to Super-High Densities_ Thermonuclear (CTR) Applications.pdf | 不纳入当前环数判据的性能比较。 |
| 光学元件回收与维护 | Optics Recycle Loop Strategy for NIF Operations above UV Laser-Induced Damage Threshold.pdf | 不纳入当前环数判据的性能比较。 |
| NIF 装置背景 | y05544_The National Ignition Facility and the National Ignition Campaign (10.1109_tps.2010.2042466).pdf | 不纳入当前环数判据的性能比较。 |

## 分类与检测基础，仅在使用相应方法时引用

| 文献或主题 | 仓库内的文件名 | 用法 |
|---|---|---|
| ConvNeXt 分类基线 | A ConvNet for the 2020s.pdf | 不纳入当前环数判据的性能比较。 |
| ViT 分类架构 | An Image is Worth 16x16 Words_ Transformers for Image Recognition at Scale.pdf | 不纳入当前环数判据的性能比较。 |
| ResNet 主干 | Deep Residual Learning for Image Recognition.pdf | 不纳入当前环数判据的性能比较。 |
| EfficientNet 缩放 | EfficientNet_ Rethinking Model Scaling for Convolutional Neural Networks.pdf | 不纳入当前环数判据的性能比较。 |
| Swin Transformer 主干 | Swin Transformer_ Hierarchical Vision Transformer using Shifted Windows.pdf | 不纳入当前环数判据的性能比较。 |
| EfficientDet 检测架构 | EfficientDet_ Scalable and Efficient Object Detection.pdf | 不纳入当前环数判据的性能比较。 |
| DETR 目标检测 | End-to-End Object Detection with Transformers.pdf | 不纳入当前环数判据的性能比较。 |
| FCOS 单阶段检测 | FCOS_ Fully Convolutional One-Stage Object Detection.pdf | 不纳入当前环数判据的性能比较。 |
| Faster R-CNN 两阶段检测 | Faster R-CNN_ Towards Real-Time Object Detection with Region Proposal Networks.pdf | 不纳入当前环数判据的性能比较。 |
| 特征金字塔网络 | Feature Pyramid Networks for Object Detection.pdf | 不纳入当前环数判据的性能比较。 |
| Focal Loss 类别不均衡 | Focal Loss for Dense Object Detection.pdf | 不纳入当前环数判据的性能比较。 |
| YOLO26 基线 | P5eey5_Ultralytics YOLO26 Unified Real-Time End-to-End Vision Models (10.48550_arxiv.2606.03748).pdf | 不纳入当前环数判据的性能比较。 |
| 特征路径聚合 | Path Aggregation Network for Instance Segmentation.pdf | 不纳入当前环数判据的性能比较。 |
| SSD 目标检测 | SSD_ Single Shot MultiBox Detector.pdf | 不纳入当前环数判据的性能比较。 |
| 大图切片推理 | Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection.pdf | 不纳入当前环数判据的性能比较。 |
| YOLO 目标检测 | You Only Look Once_ Unified, Real-Time Object Detection.pdf | 不纳入当前环数判据的性能比较。 |

## 重复文件

| 文献或主题 | 仓库内的文件名 | 用法 |
|---|---|---|
| [Li 等，2020 的相同文件](https://doi.org/10.1364/OE.387987) | Three-dimensional_laser_damage_positioning_by_a_de.pdf | 与 oe-28-7-10165.pdf 的 Git 对象完全一致，引用一次即可。 |
