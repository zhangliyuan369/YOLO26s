# YOLO26s 首轮训练入口（同时保留 YOLO26n）

## 2026-12-13 实验进度

已完成 50 轮 YOLO26s 基线与第一轮 [密集重叠环定位实验](dense_v1/README.md)。2,196 张仿真图按种子分组，冻结检测器。独立评估的 1,296 张多源图上，原始框中心严格 1 px 成功率为 21.37%，多模板融合为 54.63%。20 px 间距下弱源筛选仍有明显不足。

直接查看 [分组结果](dense_v1/results/summary.csv) 或运行 `python dense_audit.py` 复核。下文 12 月 9 日的 smoke 记录仅为历史进度。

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

本入口已按本机 Ultralytics 8.4.12、PyTorch 2.11.0+cu126 和 RTX 4060 Laptop 8 GB 环境准备；升级库后需要重新验证自定义验证加载器。

## 输出

- `plans/`：数据完整性检查、参数与环境记录。
- `runs/<运行名称>/weights/best.pt` 和 `last.pt`：训练权重。
- `runs/<运行名称>/results.csv`：训练与验证记录。
- `runs/<运行名称>/native_validation_check.json`：实际验证输入尺度检查。
- `runs/<运行名称>/run_summary.json`：完整运行成功后生成的记录；仅有运行目录不代表训练成功。

首轮使用的是探索性仿真候选数据。尚未完成全量人工签核和新的最终封存测试集；这些工作后续继续，不再作为首轮试训的阻碍。3 张新近邻校准图和 6 张已知疑难母图仍留在该训练入口之外。


## 本机实际执行结果（2026-12-09）

已完成 `--smoke` 的 1 个完整 epoch，使用全部 603 张训练切块，并完成 9 张原分辨率母图验证与最终权重验证。输出为 `runs/smoke_yolo26n_20261209_164441/`；`run_summary.json` 状态为 completed。

本轮用于验证训练流程；不是最终性能结果。50 轮完整基线尚未开始。

## 下一步的基线实验

先用 YOLO26s 完成一轮流程检查，再用上述命令运行最多 50 epoch 的基线，batch=4；连续 15 epoch 验证指标无改善时提前停止。训练和验证配置延续已跑通的入口：768 训练、2048 完整母图验证、验证 batch=1。本轮只使用现有两类标签，不扩充类别。

完整基线结束后，读取 `results.csv` 和 `weights/best.pt`，在这 9 张开发验证母图上分析两类各自的 precision、recall、AP，以及小环、弱环、重叠环、暗斑和无目标图的错误。先记录当前基线，再依据漏检与误检补充仿真数据。1 epoch 仅用于流程检查，不能作为最终精度或模型优劣结论。

## YOLO26s 实际执行结果（2026-12-09）

已完成 `train_yolo26s.py --smoke --batch 4` 的 1 个完整 epoch：全部 603 张训练切块、9 张 2048×2048 完整母图验证，以及保存后 best.pt 的再次验证。实际模型 scale 已核对为 `s`；验证张量实测为 `[1,3,2048,2048]`。本机 batch=4 运行成功。

输出目录：`training/runs/smoke_yolo26s_20261209_170954/`（相对数据集根目录）。已保存 `weights/best.pt`、`weights/last.pt`、`results.csv`、`native_validation_check.json`、两份训练脚本快照和状态为 `completed` 的 `run_summary.json`。控制台日志为 `training/logs/smoke_yolo26s_20261209_console.log`。

1 epoch 仅用于确认训练流程，不作为最终性能结论。50 epoch 基线尚未运行；下一步直接运行 `python .\YOLO26_nearfield_dataset\training\train_yolo26s.py --epochs 50 --batch 4`，最多训练 50 epoch，早停 patience=15。
