# 训练与复现步骤（从零建环境）

> **只是接手待办训练？不用看本文档，直接看 [训练交接任务单.md](训练交接任务单.md)**——那里只有 5 个 run 和一条条能复制的命令。
> 本文档是"从空机器到能跑"的完整路径（装环境、取数据、生成划分、全矩阵训练）。

本文档只覆盖**开放集检测实验**（论文主结果），与 `risk_system/` 的预警演示互不影响。
照着从上到下执行即可复现主表；每步都给了验收标准，跑完对不上就是环境/数据问题，不要继续往下走。

---

## 0. 产物是什么

| 产物 | 路径 | 说明 |
|---|---|---|
| 训练权重 | `research_out/runs_figshare/<划分>_s<seed>/weights/best.pt` | 6 组 LOCO × 5 seed |
| 开放集评估 | `research_out/eval_figshare/<run>/metrics.json` | AUROC / AUPR / FPR@95TPR / 选择性预测 |
| 逐框打分 | 同上 `scores.csv` | 8 个打分器的逐框分数，下游分析都吃它 |
| 汇总表 | `research_out/summary_open_set_figshare.md` | 论文表 2/3/4 的机读来源 |

**不要提交**：权重（每个 22 MB）、`research_out/runs_figshare/`、`research_out/open_set_figshare/`（hardlink 图片，1.9 GB）、`logs/`。`.gitignore` 已挡住，别手动 `git add -f`。

---

## 1. 硬件与环境

- GPU：≥8 GB 显存（本项目实测 RTX 4060 Laptop 8 GB，batch 8 / imgsz 640 可跑 `yolov8s`；`yolov8m` 需 `--batch 4`）
- 磁盘：数据集约 800 MB，硬链接划分约 2 GB，6×5 权重约 700 MB，总预留 **5 GB**
- 系统：Windows 10/11 或 Linux 均可；PowerShell 5.1 对 UTF-8 脚本敏感，建议用 PowerShell 7 或直接跑 Python

```bash
# Python 3.10 或 3.11
pip install -r requirements.txt
pip install -r requirements-vision.txt      # torch / ultralytics / opencv
pip install statsforecast>=1.7.0            # 可选：只跑 risk_system 时序才需要
```

验证：

```bash
python -c "import torch, ultralytics, scipy; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__, scipy.__version__)"
# 期望：2.x.x True 8.x.x 1.x.x
```

---

## 2. 数据准备

论文实验用的是 **figshare Tea-Leaf Disease and Pest Detection Dataset v1.0**（8 类，其中 `disease` 为泛化类，实验中整体排除）。

```bash
# 方式 A：脚本下载（脚本内已写明数据源）
python training/download_data.py

# 方式 B：已有 parquet 原始包时，用转换脚本还原成 YOLO 目录结构
python training/research/convert_figshare_parquet.py --help
```

期望目录：

```
training/datasets/figshare/
  data.yaml
  train/images  train/labels
  val/images    val/labels
  test/images   test/labels
```

验收（类别名与数量级要对得上）：

```bash
python training/research/audit_dataset.py --data-root training/datasets/figshare
```

---

## 3. 步骤 1：生成开放集划分（S1–S6）

每个 `S<i>` = 留出 1 类作为 unknown，其余类训练。**上报集用 test**（audit 显示 valid 与 train 近重复率 73.6%，val 指标系统性虚高）。

```bash
python training/research/make_open_set_split.py \
  --data-root training/datasets/figshare \
  --out research_out/open_set_figshare \
  --splits S1,S3,S4,S5,S6 \
  --mode hardlink \
  --unknown-scope all \
  --eval-split test
```

- Windows PowerShell 把续行符 `\` 换成 `` ` ``，或整行写完。
- `--mode hardlink` 省空间；跨盘/无权限会自动回退 copy。
- **不要生成 S2**：留出 `Brown blight`，全数据集该类只有 4 图 4 框，unknown 池仅 4 个框，AUROC 无统计意义（见 `docs/补实验_基线对比.md` 第 4 节）。

验收：每个 `research_out/open_set_figshare/S*/split_report.md` 里 `unknown/val` 图像数应在 **数百张量级**；若只有个位数，说明该类样本不足，该划分不可用。

---

## 4. 步骤 2：单 run 冒烟（30–70 分钟）

先只跑 1 个 run，确认数据、显存、路径都对，再上全矩阵。

```bash
python training/research/run_queue.py \
  --runs S1:42 \
  --epochs 50 --imgsz 640 --batch 8 --workers 2 --patience 12 \
  --eval
```

看日志：`research_out/logs/S1_s42.log`（训练）、`research_out/logs/eval_S1_s42.log`（评估）。

验收：闭集 `mAP@0.5` 应落在 **0.98–0.99**；`metrics.json` 里 `rq2.fusion.auroc` 应 **> 0.95**（S1 留出 Leaf rust，可分性最好）。明显偏低就检查 `data_known.yaml` 的类别映射。

---

## 5. 步骤 3：全矩阵训练（约 30 小时 / 单卡）

5 个可用划分 × 5 个种子（42–46）= **25 个 run**，单 run 约 65 分钟（yolov8s / 640 / 50 epoch）。

```bash
# 建议按划分分批，每批 5 个种子，断了可续训（脚本自动从 last.pt 恢复）
python training/research/run_queue.py --runs S1:42,S1:43,S1:44,S1:45,S1:46 --epochs 50 --eval
python training/research/run_queue.py --runs S3:42,S3:43,S3:44,S3:45,S3:46 --epochs 50 --eval
python training/research/run_queue.py --runs S4:42,S4:43,S4:44,S4:45,S4:46 --epochs 50 --eval
python training/research/run_queue.py --runs S5:42,S5:43,S5:44,S5:45,S5:46 --epochs 50 --eval
python training/research/run_queue.py --runs S6:42,S6:43,S6:44,S6:45,S6:46 --epochs 50 --eval
```

要点：

- `run_queue.py` 会**跳过已完成的 run**（按 `results.csv` 的 epoch 判断），中断后重跑同一命令即可续；
- `--wait-pid <PID>` 可以等另一个队列跑完再开始，避免同卡争抢；
- `--tag n` / `--tag m` 给 run 名加后缀，用于模型家族对比且不覆盖基线目录；
- 训练完自动评估（`--eval`），评估产物写 `research_out/eval_figshare/<run>/`。

模型家族对比（可选，论文"骨干无关性"一节）：

```bash
python training/research/run_queue.py --runs S1:42,S5:42 --model yolov8n.pt --tag n --epochs 50 --batch 8 --eval
python training/research/run_queue.py --runs S1:42,S5:42 --model yolov8m.pt --tag m --epochs 50 --batch 4 --eval
```

---

## 6. 步骤 4：开放集评估（可单独重跑）

`--eval` 已在训练后自动执行；如需补跑或改口径：

```bash
python training/research/open_set_eval.py \
  --model research_out/runs_figshare/S1_s42/weights/best.pt \
  --split-dir research_out/open_set_figshare/S1 \
  --out research_out/eval_figshare/S1_s42
```

默认输出 8 个打分器：

| 打分器 | 类型 | 需要什么 |
|---|---|---|
| `msp` / `entropy` / `energy` | 置信度类 | Detect hook 捕获的分类概率与 logits |
| `mahalanobis` / `proto` | 特征距离类 | 最后一层 Detect 输入特征 |
| `fusion` | 本项目主结果 | energy + mahalanobis 的标准化逻辑回归 |
| `openmax` | 文献基线（EVT） | logits + calib 已知框，scipy 拟合 Weibull |
| `knn` | 文献基线 | 特征余弦近邻 k=5，calib 自身打分排除自身 |

关键默认值（论文必须写明）：`--calib-ratio 0.05`、`--cost-mis 10 --cost-ref 1`、`--conf 0.25`、`--imgsz 640`。
**阈值只在 calib 已知类上标定，指标只在 eval/unknown 上上报**，不要用 `tau_cost` 当主结果（那是测试集上调阈值）。

若 Ultralytics 版本变化导致 hook 失败，日志会打印 `capture.status` 与降级原因，此时只有 `msp` 可用——**必须换回已验证版本**，不要用降级结果发论文。

---

## 7. 步骤 5：汇总出表

```bash
python training/research/summarize_open_set_runs.py
# 输出 research_out/summary_open_set_figshare.md，并打印到控制台
```

脚本会自动：跳过训练中的 run（`results.csv` 近 10 分钟有更新）、跳过残缺 run（<5 epoch）、合并 `eval_ext/` 与 `eval_figshare/`、按 (划分, 模型) 聚合 mean±std。

验收（当前实测，yolov8s，n=5）：

| 划分 | fusion AUROC | 说明 |
|---|---|---|
| S1（留 Leaf rust） | 0.9806 ± 0.0053 | 可分性最好 |
| S3（留 White spot） | 0.8898 ± 0.0244 | |
| S4（留 Black rot） | 0.8738 ± 0.0183 | 该组 entropy 略高，属正常 |
| S5（留 Red Spider） | 0.9196 ± 0.0163 | 虫害与病害特征差异大 |
| S6（留 Tea Mosquito bug） | 0.9773 ± 0.0058 | |

闭集应稳定在 `mAP@0.5 = 0.984–0.992`。对不上先查数据划分，再查 `--eval-split test` 有没有生效。

---

## 8. 步骤 6：下游分析（可选）

| 目的 | 命令 |
|---|---|
| 多 run 聚合（论文主表） | `python training/research/aggregate_open_set.py` |
| OSCR 曲线 | `python training/research/oscr.py --scores research_out/eval_figshare/S1_s42/scores.csv --metrics research_out/eval_figshare/S1_s42/metrics.json --scorer fusion --level both --out research_out/oscr/S1_s42` |
| 代价敏感 + conformal | `python training/research/risk_model.py --scores ... --metrics ... --scorer fusion --alpha 0.05 --delta 0.05 --cost-matrix training/research/cost_matrix.example.json --out research_out/risk/S1_s42 --bootstrap 1000` |
| 闭环施药仿真 | `python training/research/open_set_closed_loop.py --scores ... --scorer fusion --tau 0.741169 --policies closed_set,reject_hold,reject_review,oracle --out research_out/closed_loop/S1_s42` |
| 统计检验（McNemar + Holm） | `python training/research/stats_eval.py`（多 run 目录就绪后） |
| 分数分布图（论文图 2） | `python training/research/plot_score_distribution.py --split-dir research_out/open_set_figshare/S1 --scores research_out/eval_figshare/S1_s42/scores.csv` |

---

## 9. 常见坑

1. **S2 不可用**：`Brown blight` 全数据集仅 4 图 4 框，unknown 池 4 个框。不要补种子，不要进主表。
2. **val 指标虚高**：`valid` 与 `train` 近重复率 73.6%。论文口径必须 `--eval-split test`。
3. **显存**：`yolov8m` + batch 8 在 8 GB 上会 OOM，用 `--batch 4`；同时跑两个训练队列会让单 run 时间翻倍。
4. **OpenMax 需要 scipy**：缺 scipy 时该打分器自动标记 unavailable，不会中断评估。
5. **PowerShell 编码**：含中文的 `.ps1` 若无 BOM 会被按 GBK 解析而报"缺少右括号"。本项目的队列脚本注释用英文就是为了这个。
6. **别提交大文件**：`research_out/runs_figshare/`、`open_set_figshare/`、`data/models/*.pt`（除 `tea_yolo.pt`）已在 `.gitignore`，不要 `git add -f`。
7. **hook 降级**：评估日志出现 `Detect hook 不可用` 时结果只有 msp，属无效实验，需回退 ultralytics 版本。

---

## 10. 时间预算（单卡 RTX 4060 Laptop 8 GB）

| 阶段 | 量 | 单次 | 合计 |
|---|---|---|---|
| 生成划分 | 5 个 | <1 min | 5 min |
| 单 run 训练 | 1 | ~65 min | 1.1 h |
| 全矩阵 | 25 run | ~65 min | ~27 h |
| 单 run 评估 | 1 | ~1.5 min | — |
| 全矩阵评估 | 25 run | ~1.5 min | ~40 min |
| 模型家族（n+m，各 2 run） | 4 run | 35–110 min | ~5 h |

断点续训：任何阶段中断，重跑同一命令即可，脚本按 `last.pt` + `results.csv` 判断续训或跳过。
