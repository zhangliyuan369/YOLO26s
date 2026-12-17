# Dense-v12 · 换一种衍射积分和相机模型后，能否找回弱环心？

2026-12-17 · [相邻缺陷的单帧配对实验与逐点统计](defects/README.md)

2026-12-17 · [局部分类对照与纯相位测试](hog/README.md) · [文献取舍](hog/reading.md)

2026-12-16 · [等半径圆盘相位对照](aps/README.md) · [中文修订稿](manuscript_zh.md) · [补充验证 C](confirmation.md) · [新几何结果](results/confirmation.csv) · [英文论文工作稿](manuscript.md) · [内部实验方案](protocol.md) · [固定时点](https://github.com/zhangliyuan369/YOLO26s/commit/80d8cccdde8d2579279e385c4dd7259900ea40cb) · [代码指纹与阈值](results/lock.json)

## 中文稿表 1、表 2 的补充分析

[计算脚本](decision_controls.py) · [原标定集的单环分数](results/controls.jsonl.gz) · [对照结果](results/decision_controls.csv)

第 5 节按实验 C 的原定阈值报告主要比较。补充对照在看到 C 的结果后设计，未增补测试图，不能当作独立验证。以实验 B 的 576 张单环图重新计算存档未包含的分数，逐张核对像素摘要、单环与双环坐标、原始拟合增益及投影得分。所有方法均在这批单环图上标定至 6 次误拆。固定原图和差分处理，投影前后分别完整定位 711 和 924 张双环图，误拆 7 和 2 张单环图。该对照估计分别标定后增加投影步骤的效果。

表 2 先检查双环坐标，再检查判别结果。1,152 张双环图中有 31 张未得到双环候选、185 张坐标超差、936 张具有合格坐标。后者中增益与投影分别舍弃 214 和 12 张。表 2 的 185 张包含被拒绝的超差候选，图 3 仅将通过判别的 115 张算为投影法的坐标超差。6 px 组的 288 张中，226 张有合格候选，投影保留 224 张。

在 training 目录复算。最后两行可选，重新生成模拟图并复核原标定集记录，请使用新目录。

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python dense_v12/decision_controls.py > controls_check.csv
diff -u dense_v12/results/decision_controls.csv controls_check.csv
python dense_v12/decision_controls.py --recover runs/b_singles_check > recovered.csv
diff -u dense_v12/results/decision_controls.csv recovered.csv
~~~

## 补充验证 C · 单环误拆上限相同，首次投影判断是否仍有帮助

[内部方案与固定时点](https://github.com/zhangliyuan369/YOLO26s/commit/0ac4e565c38bfe04d78f9b02b114baaa51f59928) · [逐图结果](results/confirm.jsonl.gz) · [完整配对统计](results/confirmation.csv) · [开发批敏感性分析](results/split_sensitivity.csv)

本次只评估首次判别。将实验 B 的旧测试批转作实验 C 的开发数据。两种方法在开发批 576 张单环图中均误拆 6 张。固定主网络和阈值后，实验 C 使用同一硬边圆盘模拟器的新几何 931072–931143，独立于此前标定图、测试图。实验 C 没有重训、补查或坐标精修，不能把其差值和实验 B 的差值合计。

![新场景中的错误分解与配对差值](zh/confirmation.png)

双环完整定位从 722/1,152 提高至 924/1,152，配对差值为 +17.53 个百分点，95% 区间 [12.76, 22.40]。单环实际误拆从 3/576 到 2/576，差值区间含零。两种方法均漏掉 130 个孤立弱环。收益源于少报减少 234 张，同时数量正确但坐标超差增加 32 张。实验覆盖新仿真几何，尚无实物验证。

在 training 目录核查已有记录。第一项读取实验 B 和早期常规组，复核冻结阈值、独立标定与描述性曲线。第二项读取 C 的记录与 B 的单环图，核查分组、图像摘要、阈值和配对区间。绘图时用两种排列下的最小最大距离再独立核对完整双环数。

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python dense_v12/split_sensitivity.py > sensitivity_check.csv
diff -u dense_v12/results/split_sensitivity.csv sensitivity_check.csv
python dense_v12/confirmation_audit.py
python dense_v12/confirmation_plot.py
python dense_v12/build_zh.py runs/cn_review_r2
~~~

完整再生成可另执行以下命令，输出目录须为空且尚未创建。脚本逐组生成图像并推理。比较解压后的 JSON 行可排除 gzip 文件头时间差。浮点运算版本若有差异，请核对逐项误差。

~~~bash
python dense_v12/confirmation_run.py runs/c_check --workers 4
cmp <(gzip -dc runs/c_check/confirm.jsonl.gz) <(gzip -dc dense_v12/results/confirm.jsonl.gz)
python dense_v12/confirmation_audit.py --images runs/c_check
~~~

开发批表中 calibration 只在 144 张原标定单环图上选择阈值，leave_one_out 每次剔除一个标定几何，test_diagnostic 直接用 B 旧测试单环标签描绘误拆上限为 0–12 张时的排序曲线，未对该曲线计算推断区间。C 表的 cap6 为主比较，cap0、cap1、cap12 和 original_A 为敏感性分析。split、single_miss、empty_fp 行表示误拆、漏检和空场误报，数值越小越好。smooth_minus_texture 以组内增幅之差为统计量。所有区间均为给定阈值下的几何组重采样区间。

## 论文主线与证据边界

[英文稿](manuscript.md)围绕一个问题展开。第二个环心能否解释单环的位置、振幅、宽度、形状和相位曲率发生小幅变化后仍解释不了的条纹？英文稿保留原有的两项内部预设检验，分别回答首次判别和补查问题。中文稿以实验 C 为正文，附录保留实验 A、B。实验 A 与 B 的历史阈值和原始比较保持不变。

| 判断环节 | 固定的比较 | 结果与限制 |
|---|---|---|
| [A　首次判断是否保留双环](../dense_v9/README.md) | 固定候选与坐标，原图投影对比重新标定的增益 | 常规组 427 对 412 张，分母 512。单环误拆 0 对 7 张，分母 256。组合扰动下的差值区间含零 |
| [A　形状消融](../dense_v9/results/paired.csv) | 仅移除两个形状导数，分别按同一开发规则标定 | 常规组从 427 降至 410。属于次要分析 |
| B　更换成像模型后补查 | 两组首次判断都使用投影。只改变拒绝后的补查规则 | 888 对 873 张，分母 1,152。相差 1.30 个百分点，衡量补查的附加收益 |

两项实验的分母和比对方法不同，不能合并计算提升。精修前三因子仍是强对照。v11 原检验失败后用于开发，单列其独立追加验证。论文不主张首创投影理论、突破分辨极限或完成实物验证。

![投影保留的局部信号和固定候选下的消融结果](results/projection.png)

左上和右上为一个无噪模型的事后干预。纵轴是投影保留的残差范数比例，与检出率含义不同。下图为 A 组实验的配对差值。从 training 目录运行 `python tangent_control.py` 与 `python tangent_audit.py` 核查来源，再运行 `python dense_v12/plot_projection.py projection.pdf` 生成矢量图。

**本轮主要发现**　当双环拟合比单环拟合好、但原图证据不足时，去除单环模型的局部变化，再看剩余条纹是否支持第二个中心，有助于找回弱环。主网络相对仅用增益多通过 15 张双环图，全部来自带弯曲条纹的背景。测试只含局部合成图，每张含 0–2 个环心。输入没有参考帧、传播距离、目标数或裁片位置标签。

## 1　怎样判定成功

主方法与主对照共用候选、精修坐标与已接受结果。沿用 [v11 的补查阈值](../dense_v11/results/followup.json)，没有在新域调整。双环图输出恰好两个环心，且与真值一一匹配的两个欧氏距离均不超过 1 px 才算完整定位。主网络 871001 的配对差值 95% 区间下界须高于零，且相对不补查，单环误拆率的观察增幅不得超过 1 个百分点。后者是观察约束，不能解释成总体误拆的置信上界。

| 固定规则 | 双环完整定位 /1,152 | 单环完整定位 /576 | 单环误拆 /576 | 空场误报 /288 |
|---|---:|---:|---:|---:|
| 不补查 v10 | 856 | 440 | 1 | 0 |
| 只看增益 gain | 873 | 440 | 1 | 0 |
| 只看精修后投影 after | 872 | 440 | 1 | 0 |
| **增益 × 精修后投影 after_gain** | **888** | **440** | **1** | **0** |
| 精修后三因子 joint | 889 | 440 | 1 | 0 |
| 增益 × 精修前投影 before_gain | 892 | 440 | 1 | 0 |
| 精修前三因子 early_joint | 899 | 439 | 2 | 0 |

**主检验通过。** 75.78% → 77.08%，增加 1.30 个百分点，95% 区间 [0.69, 2.00]，逐图 15 胜 0 负。相对不补查，新增的 37 张双环判定中有 32 张完整达标，另 5 张仍有中心偏差超过 1 px。主方法在全部双环图中少报 160 张，数量正确但坐标超差 104 张。2,304 个真值中心中有 2,038 个在 1 px 内匹配，2,142 个在 3 px 内匹配，另有 2 个预测在 3 px 内未配对。后一个匹配集上的误差中位数为 0.237 px，P95 为 0.988 px。仅用增益时为 0.237 和 0.983 px。主要改善来自找回目标，匹配后的定位精度相近。

![单环与双环、条纹背景、相对扰动和三套网络的配对结果](results/outcomes.png)

| 训练种子 | 不补查 | 仅增益 | 主方法 | 精修前三因子 | 误拆数，不补查 → 主方法 |
|---|---:|---:|---:|---:|---:|
| 871001 | 856 | 873 | 888 | 899 | 1 → 1 |
| 871002 | 869 | 886 | 911 | 917 | 0 → 2 |
| 871003 | 861 | 879 | 903 | 908 | 0 → 0 |

三套网络在同一几何组内先取平均。相对仅增益提高 1.85 个百分点 [1.01, 2.89]，相对精修前三因子低 0.64 个百分点 [−1.16, −0.14]。三因子使用拟合增益、频域处理图投影和原图投影。其精修前版本在打分后仍输出精修坐标。后者是次要比较，未作多重校正。现有结果支持投影信息有用，无法证明精修后打分最优。

## 2　改进集中在哪些图像

| 主网络的双环图 | 主方法完整定位 | 读数 |
|---|---:|---|
| 平滑 / 弯曲条纹 | 512 / 376，各 576 张 | 不补查为 512 / 344，仅增益为 512 / 361 |
| 内部 / 边缘 | 494 / 394，各 576 张 | 条纹叠加边缘时仅 160/288 |
| 6 / 8 / 10 / 12 px | 194 / 225 / 242 / 227，各 288 张 | 6 px 相对仅增益多 2 张，差值区间 [0, 1.74] 个百分点 |
| 弱强扰动振幅比 0.30 / 0.45 / 0.60 | 224 / 307 / 357，各 384 张 | 每档 24 个几何，跨档的几何不同 |
| 相对相位 −45° / 0° / +45° | 324 / 289 / 275，各 384 张 | 只作分层描述 |

![相同局部曝光在两个视窗中的 6 px 环心估计](results/example.png)

图中为事后选取的 931030 号几何。每格展示相同的 28 × 28 px 局部区域。两次推理的完整 256 × 256 视窗相差 128 px，重叠像素完全相同。黄色加号表示真值，青色圈表示预测。两次均找回两个中心，最大误差却分别为 2.67 与 0.47 px。该例展示视窗上下文敏感性。总体上边缘表现更差。不能用这一例推断截断有利。

## 3　网络带来了什么

| 对照 | 单环完整定位 /576 | 误拆 /576 | 双环完整定位 /1,152 |
|---|---:|---:|---:|
| 辅助热图取峰 | 374 | 5 | 263 |
| 傅里叶分带限幅后拟合 | 311 | 6 | 193 |
| 网络恢复后拟合 | 416 | 3 | 658 |
| 去掉网络，保留投影和补查（事后） | 523 | 0 | 640 |
| 网络恢复、投影和补查 | 440 | 1 | 888 |

前三项在新域 504 张标定图上分别选择阈值，要求单环至多误拆 1/144、空场至多误报 1/72，最大化空、单、双三类完整达标率的等权平均。热图来自同一恢复网络的辅助头。第四项把恢复图换成频域限幅图，保持流程和阈值，未为它单独寻优。主方法相对第四项双环提高 21.53 个百分点 [17.19, 26.04]，单环降低 14.41 个百分点 [−17.71, −11.28]。单独的弱环仅 154/288 达标，去掉网络为 236/288。强单环为 286/288 和 287/288。网络的优势主要见于成对目标，单环低误拆与较多漏检可以同时出现。

## 4　数据与计算

[新生成器](../disk_camera.py)用硬边圆盘的弦积分生成复场，两个物面圆盘互不相交，探测面的衍射条纹重叠。以 80 节点积分和每像素 2 × 2 采样生成图像，再加入模糊、乘性背景、泊松和读出噪声。18 组 6 px 标定场景的 80 与 140 节点强度最大绝对差低于 1.7 × 10⁻¹⁴。每像素 2 × 2 改为 4 × 4 时最大组内 RMS 差为 3.88 × 10⁻⁴。这些检查针对数值积分，无法验证实物成像模型。

18 组标定和 72 组测试几何分开。每组两种背景、同次曝光的两个视窗，每种组合各有空场 1 张、强弱单环各 1 张、双环 4 张。合计 504 + 2,016 张。每个几何组的全部视窗、间距和网络预测一起重采样，10,000 次，随机种子 931。测试集的独立单位是 72 个几何。

[CPU 记录](results/cpu.json)采用单线程 AMD EPYC 9V74、FP32、batch 1，预热 24 次后随机顺序测量全部测试图。网络前向 P50/P95 为 17.21/20.25 ms，从内存灰度图到坐标为 54.92/65.28 ms，均不含加载和文件 I/O。2,016 张精简推理与存档在绝对容差 0.00001 px 下全部一致。GPU 尚未实测。CUDA 模式只把网络放到显卡，拟合仍在 CPU。

## 5　复现

在 Linux 的 YOLO26_nearfield_dataset/training 目录运行，使用完整分支（特别是 dense_v7、dense_v9、dense_v10、dense_v11 和 dense_v12）。PyTorch 需匹配本地设备。CPU 参考环境见上方记录。先核对归档，无需生成 PNG。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install numpy scipy opencv-python pillow threadpoolctl matplotlib
python -m unittest test_disk
python disk_audit.py
python disk_checks.py
```

已取得 DenseRings_v12_2520.zip 时，下面的脚本先验证代码与压缩包 SHA-256，再解压到全新目录并计时。无 CUDA 时明确报错。把 cuda:0 改为 cpu 可在 CPU 核查。目录内的 cuda.json 记录首轮逐图回放一致数、三类完整达标数、硬件版本和同步时延。若更换设备或库版本，需报告数值差异。

```bash
bash autodl_disk.sh /root/autodl-tmp/DenseRings_v12_2520.zip runs/disk_gpu cuda:0
```

从零重算可省去下载数据包。以下命令使用空目录。若已解压，可直接让 data 指向包含 cal 和 test 的目录并跳过生成。

```bash
data=runs/v12/data
out=runs/v12/results
python disk_camera.py "$data" --workers 5
python disk_run.py cal "$data" "$out"
python disk_rule.py "$out"
python disk_run.py test "$data" "$out"
python disk_audit.py --images "$data" --results "$out" --write
python disk_optical.py "$data" "$out/optical.jsonl.gz"
python disk_checks.py --results "$out" --write
diff -u dense_v12/results/summary.csv "$out/summary.csv"
python disk_predict.py "$data/test/931030_CW_6_texture_edge.png"
python disk_bench.py "$data" "$out/cpu.json" --device cpu --groups 72 --reps 1
python disk_plot.py "$data" runs/v12/figures --format pdf
```

绘图与计时读取固定归档，去网络推理按归档核对文件名与像素摘要。坐标以左上角为原点，像素中心从 (0.5, 0.5) 起。数值库版本变化可能影响逐像素哈希与临界样本。

[全量计数](results/summary.csv) · [逐几何配对差值](results/paired.csv) · [相位与振幅分层](results/strata.csv) · [去网络对照](results/optical.csv) · [积分收敛](results/convergence.csv) · [上轮失败及追加实验](../dense_v11/README.md)

## 英文审阅稿排版

[排版脚本](build_paper.py)直接读取本目录的 manuscript.md 和三张已归档图片。运行环境需要 Python 3.10 及以上、XeLaTeX、Liberation Serif 和 Noto Sans 字体。TeX Live 需提供 fontspec、amsmath、amssymb、graphicx、booktabs、xcolor、geometry 和 hyperref。进入本目录后执行以下命令，选择尚未存在的输出路径。

```bash
python -m pip install reportlab pymupdf
python build_paper.py Fresnel_Ring_Localization.pdf
```

当前脚本对应这版八页英文稿，页码、书签和表头按现有结构设置。脚本检查页数、缺字与排版溢出。修改稿件后应重新核对分页和表头。文内项目链接指向实验归档与稿件对应的固定版本。本稿供审阅，尚未套用投稿模板或填写作者信息。

## 中文稿与首次判别回放

[中文稿](manuscript_zh.md)的图 B1 区分两个问题。实验 B 的**预设补查对照**中，两组都已做初次投影核查，仅补查规则不同。新增的[首次判别回放](results/first_decision.csv)是看到实验 B 结果后的诊断。沿用实验 A 的增益阈值和投影阈值，使用归档中的原始候选坐标，关闭后续精修和补查。没有新增图像、调参或独立重复，不能作为另一项事前检验。三套网络共享同一批测试图。

首次投影判别相对增益在主网络上增加 149 张完整双环，144 张净增来自平滑组，条纹组差值区间跨零。该回放只支持比较冻结工作点的迁移，独立重标定验证见上方实验 C。初判中 855 张完整定位用的是原始坐标，经固定坐标精修后为 856 张。补查增益相对仅增益补查为 15 张，两项差值不能相加。表中 split 行统计单环误拆，其余行统计完整达标。plus 和 minus 是逐图指示量从 0 到 1 及从 1 到 0 的变化。groups_up 和 groups_down 统计组内净差为正、负的几何组数。区间为 72 组配对重采样 10,000 次，种子 931，未校正多重比较。

在完整分支的 training 目录复算并排版。脚本依赖原实验环境及 Matplotlib、Noto CJK 字体、python-docx、Pandoc 和 LibreOffice。图 1 与图 B2 重新生成 931030 号几何并校验像素摘要。图 2 对模型在棋盘格上的有符号残差做线性插值以便显示，数值取自插值前数据。

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python dense_v12/first_decision.py > first_check.csv
diff -u dense_v12/results/first_decision.csv first_check.csv
python dense_v12/figures_zh.py
python dense_v12/build_zh.py runs/chinese_review
~~~

排版程序生成可编辑的中文 Word 稿和同版 PDF，输出目录需使用新路径。英文稿与既有实验方案未修改。
