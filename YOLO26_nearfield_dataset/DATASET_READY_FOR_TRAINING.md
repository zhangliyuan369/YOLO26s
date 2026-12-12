# 首轮可训练数据状态

更新日期：2026-12-09

首轮训练版本已准备完成，可以开始 YOLO26 试训。当前阶段转入训练流程验证和基线实验。

| 项目 | 当前状态 |
|---|---|
| 检测类别 | 衍射环、暗斑 |
| 训练图像与标签 | 603 张 768×768 切块，源自 75 张母图；完整性检查通过 |
| 验证图像与标签 | 9 张 2048×2048 完整母图；完整性检查通过 |
| 训练与验证隔离 | 按母图隔离，无交叉 |
| 已知疑难母图 | 6 张单独保留，未进入首轮训练入口 |
| 新的强弱近邻校准图 | 3 张单独保留，未进入首轮训练入口 |
| 本机训练环境 | RTX 4060 Laptop 8 GB；CUDA 可用；已安装 YOLO26 实现 |
| 训练入口 | training/train_yolo26s.py（YOLO26s）；training/train_yolo26_baseline.py（默认 YOLO26n） |
| 最终论文数据集 | 全量人工签核与新的封存测试集仍待后续完成 |

训练入口将 768 的训练加载器与 2048 的完整母图验证加载器分开，避免验证目标被缩小。具体运行命令和输出见 `training/README.md`。

现有 94 张母图候选集共 1,435 个环和 562 个暗斑，包括 75 train、9 val、10 development-test。开发测试的 10 张母图不纳入本入口，也不作为最终独立测试集。现有切块总数 774 包含开发验证/测试切块；真正用于此轮训练的是其中的 603 张。

## 已完成的实际训练检查

2026-12-09 已完成 YOLO26n 的 1 个完整 epoch：全部 603 张训练切块训练，9 张完整母图以 2048×2048、batch=1 验证，成功保存 `best.pt`、`last.pt`、`results.csv` 和 `run_summary.json`。

输出目录：`training/runs/smoke_yolo26n_20261209_164441/`。`run_summary.json` 状态为 completed。此结果确认数据加载、GPU 训练、原生像素验证和权重保存均跑通；不作为最终性能结论。

下一步：使用 `training/train_yolo26s.py --epochs 50 --batch 4` 开展完整的探索性基线训练。50 轮基线尚未运行。

## YOLO26s 实际执行结果（2026-12-09）

已完成 `train_yolo26s.py --smoke --batch 4` 的 1 个完整 epoch：全部 603 张训练切块、9 张 2048×2048 完整母图验证，以及保存后 best.pt 的再次验证。实际模型 scale 已核对为 `s`；验证张量实测为 `[1,3,2048,2048]`。本机 batch=4 运行成功。

输出目录：`training/runs/smoke_yolo26s_20261209_170954/`（相对数据集根目录）。已保存 `weights/best.pt`、`weights/last.pt`、`results.csv`、`native_validation_check.json`、两份训练脚本快照和状态为 `completed` 的 `run_summary.json`。控制台日志为 `training/logs/smoke_yolo26s_20261209_console.log`。

1 epoch 仅用于确认训练流程，不作为最终性能结论。50 epoch 基线尚未运行；下一步直接运行 `python .\YOLO26_nearfield_dataset\training\train_yolo26s.py --epochs 50 --batch 4`，最多训练 50 epoch，早停 patience=15。
