# YOLO26s 首轮训练入口（同时保留 YOLO26n）

## 2026-12-16 实验进度

[Dense-v12 跨成像模型检验](dense_v12/README.md) 与[英文论文工作稿](dense_v12/manuscript.md)已归档。运行 `python disk_audit.py` 和 `python disk_checks.py` 复算逐图结果与积分对照。单裁片推理用 `disk_predict.py`，全量计时用 `autodl_disk.sh`。

[Dense-v11 弱环补查与标定敏感性](dense_v11/README.md) 分开记录原顺序检验和新场景追加检验。运行 `python refine_audit.py` 和 `python rescue_audit.py` 核查逐图结果，运行 `python -m unittest test_refine` 检查回放与决策边界。

## 2026-12-15 实验进度

[Dense-v10 双环坐标精修](dense_v10/README.md) 交叉测试背景、形状、截断和间距，归档 3 个训练种子在同一批 2,080 张仿真图上的结果。运行 `python paired_audit.py` 复算定位与数量误差，运行 `python -m unittest test_paired` 检查视窗对齐及 v9 回放。

## 2026-12-14 实验进度

[Dense-v9 第二环心的光学证据](dense_v9/README.md) 在相同候选上比较原图投影和重校准增益。运行 `python tangent_audit.py` 核查 1,792 张新仿真图的记录与预设统计，运行 `python tangent_control.py` 和 `python tangent_stability.py` 复核机制与标定敏感性。

[Dense-v8 数量判别与尺度对照](dense_v8/README.md) 在 696 张新仿真图上复核间距效应，并分别控制振幅比和相位。运行 `python similarity_audit.py` 与 `python similarity_swap.py` 核对归档。复用 v7 权重，无须重新训练。

[Dense-v7 单帧环系数量与位置估计](dense_v7/README.md) 使用合成图像训练条纹恢复与热图网络，并在无参考条件下比较圆形、椭圆形与联合模型。运行 `python fringe_audit.py` 复核逐图记录，GPU 计时入口为 `fringe_bench.py`。本轮[光学期刊研究问题](../../PAPER.md)与学位论文的应用背景分开。

[Dense-v6 近场背景配准与历史帧偏差](dense_v6/README.md) 评估固定纹理、边缘截断、错位参考和参考帧旧环对近邻环心的影响。运行 `python nearfield_audit.py` 核对归档。运行 `python nearfield_predict.py --help` 查看 256 px 单图入口。[课题背景与实测方案](../../RESEARCH_SCOPE.md) 说明近场环系候选与元件缺陷证据的关系。

[Dense-v5 大视场多簇与椭圆拟合](dense_v5/README.md) 提供原生 768 × 768 单图推理、四条流程的定位精度和 CPU 时延对照。运行 `python wide_audit.py` 核对逐图结果，运行 `python wide_view.py runs/wide/data runs/wide/review.html` 可用配套图像生成离线复核页面。

## 2026-12-13 实验进度

第四轮见 [Dense-v4 混合透射、亚像素定位与无框召回](dense_v4/README.md)。执行 `python mixed_audit.py` 复核逐图记录。单图入口 `mixed_predict.py` 支持检测框、原始 best.pt 或独立光学搜索。

第三轮见 [Dense-v3 多源联合拟合与残差补峰](dense_v3/README.md)。运行 `python joint_audit.py` 复核 10,080 条逐图记录及两组 FFT 对照。`joint_predict.py` 支持读取已归档的检测框或原始训练所得的 best.pt。

第二轮见 [Dense-v2 弱源筛选和坐标修正](dense_v2/README.md)。运行 `python weak_audit.py` 可直接复核 14,640 条逐图记录。第一轮密集场景数据已用于训练定位头，第二轮独立使用新种子和非等边三源布局。

已完成 50 轮 YOLO26s 基线与第一轮 [密集重叠环定位实验](dense_v1/README.md)。2,196 张仿真图按种子分组，冻结检测器。独立评估的 1,296 张多源图上，原始框中心严格 1 px 成功率为 21.37%，多模板融合为 54.63%。20 px 间距下弱源筛选仍有明显不足。

直接查看 [分组结果](dense_v1/results/summary.csv) 或运行 `python dense_audit.py` 复核。12 月 9 日的 smoke 检查只用于验证流程，旧输出可以从提交 be1d787 恢复。

## Linux 运行命令

在本目录中运行，使用已安装 CUDA 版 PyTorch 和配套 torchvision 的环境。

```bash
python -m pip install 'ultralytics==8.4.12' scipy polars
bash autodl.sh check
bash autodl.sh train
```

仅在需要恢复时使用 `bash autodl.sh resume "$RUN"`。仅重新评估和导出时使用 `bash autodl.sh collect "$RUN"`。RUN 为已有运行目录的绝对路径。结果包保存在本机。

## 轻量定位模块的独立运行命令

在本目录执行。将 WEIGHTS 指向本次训练生成的 best.pt，RUN 为同一次训练的绝对路径。以下脚本单独运行，使用同一批候选框。默认使用 CPU，可为 source_families.py 指定 --device 0。

```bash
read -r -p '请输入本次训练运行目录的绝对路径 ' RUN
(
set -e
WEIGHTS="${RUN:?缺少运行目录}/weights/best.pt"
test -f "$WEIGHTS"
STUDY="$(mktemp -d "$RUN/peak_XXXXXX")"
CACHE="$STUDY/cache"
OUT="$STUDY/models"
python source_families.py --weights "$WEIGHTS" --cache "$CACHE"
python peak_features.py --cache "$CACHE"
python peak_head.py --cache "$CACHE" --out "$OUT"
python peak_evaluation.py calibrate --cache "$CACHE" --out "$OUT"
python peak_evaluation.py evaluate --cache "$CACHE" --out "$OUT"
python peak_audit.py --cache "$CACHE" --out "$OUT"
)
```

若还需要验证母图复核，可在最后一条命令后加上 `--evaluation "$RUN/diagnostics"`，使用与 WEIGHTS 相同的诊断结果目录。换权重时使用新的 STUDY 目录。

数据版本：现有 v4 的 94 张母图候选集。首轮训练所需的图像、YOLO 标签、母图划分和清单已准备完成。

- 类别：0 = diffraction_ring；1 = dark_spot。划痕不纳入。
- 训练：75 张独立母图导出的 603 张 768×768 切块，其中 80 张无目标切块。
- 验证：9 张完整的 2048×2048 母图，130 个环、55 个暗斑。
- 训练和验证母图无交叉。10 张开发测试母图不参与本入口训练或验证。
- 训练切块重复包含的目标不算新的独立缺陷或母图。

## 运行

在工程工作目录运行：

```powershell
python .\YOLO26_nearfield_dataset\training\train_yolo26s.py --epochs 50 --batch 4
```

一轮完整训练与验证检查（使用全部 603 张训练切块，而非几个样本）：

```powershell
python .\YOLO26_nearfield_dataset\training\train_yolo26s.py --smoke --batch 4
```

只检查数据与环境：

```powershell
python .\YOLO26_nearfield_dataset\training\train_yolo26s.py --check-only
```

## 已落实的尺度处理

`NativeParentTrainer` 使用 768×768 训练输入，单独构造 2048×2048、batch=1 的验证加载器。训练开始时实际读取一个验证批次，检查输入张量必须为 `[1,3,2048,2048]`，结果写入 `native_validation_check.json`。不把完整验证母图缩到 768，也不以真值框选择验证窗口。

`train_yolo26s.py` 默认使用 YOLO26s；共享实现位于 `train_yolo26_baseline.py`，可通过 `--model yolo26s` 或 `--model yolo26n` 显式选择。旧的通用入口默认仍为 YOLO26n，避免已有命令静默改变模型。运行目录和记录会按 n/s 分别命名，加载时还会核对实际模型的 scale。

本地已缓存 `weights/yolo26s.pt`（20,422,725 字节）。SHA-256 为：

```text
646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b
```

下载文件与 Ultralytics/YOLO26 仓库经 hf-mirror 返回的 Git LFS SHA-256 一致，ZIP CRC 校验通过。来源和校验记录为 `weights/WEIGHTS_SOURCE_yolo26s.json`。已有 n 权重及其来源记录继续保留。

默认随机种子 20261209，batch=4，AdamW，初始学习率 0.001；关闭 Mosaic、缩放、平移与 HSV 颜色增强，保留水平和垂直翻转。本机库另有默认低概率 Albumentations 模糊和 CLAHE 训练增强，实际启用项目保留在训练日志；导出的源图不变。每次创建独立运行目录，记录软件版本、数据清单哈希、预训练文件哈希与脚本副本。

50 轮基线使用 Ultralytics 8.4.12、PyTorch 2.8.0+cu128 和 RTX 4090 D。升级依赖后需复查验证图尺寸。

## 输出

- `plans/`：数据完整性检查、参数与环境记录。
- `runs/<运行名称>/weights/best.pt` 和 `last.pt`：训练权重。
- `runs/<运行名称>/results.csv`：训练与验证记录。
- `runs/<运行名称>/native_validation_check.json`：实际验证输入尺度检查。
- `runs/<运行名称>/run_summary.json`：完整运行成功后生成的记录；仅有运行目录不代表训练成功。

首轮使用的是探索性仿真候选数据。尚未完成全量人工签核和新的最终封存测试集；这些工作后续继续，不再作为首轮试训的阻碍。3 张新近邻校准图和 6 张已知疑难母图仍留在该训练入口之外。
