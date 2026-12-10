# 开放集拒识的风险控制层

本文档对应论文《开放世界茶园病害检测：未知病害拒识与误用农药风险控制》中
**RQ2 / RQ3 / RQ5 / RQ6** 缺失的实现。它不重跑推理，只消费 `open_set_eval.py`
已经产出的 `scores.csv` 与 `metrics.json`，保证与主结果同一批框、同一套口径。

## 1. 补了什么

| 缺口 | 模块 | 产出 |
|---|---|---|
| 代价只有两个标量 `C_mis/C_ref` | `risk_model.py` | 类别相关代价矩阵 + 期望代价 |
| `tau_cost` 在 eval 上调，等于测试集调参 | `risk_model.py` | calib-only 选阈值 + 交叉拟合覆盖率 |
| 没有风险保证 | `risk_model.py` | Hoeffding / Bernstein / Wilson 上界，保证 `risk <= alpha` |
| 没有检测级 OSCR | `oscr.py` | 框级/图级 OSCR、pAUC、CCR@FPR |
| “少喷错药”只有动机没有证据 | `open_set_closed_loop.py` | 闭集/拒识/复核/完美拒识四策略回放 |
| 转人工成本是拍脑袋 | `expert_review.py` | 盲标抽样、拒识精确率、Cohen/Fleiss kappa、工时 |

## 2. 文件清单

```text
training/research/
├── risk_model.py                 # 代价矩阵、风险上界、CRC 阈值、bootstrap、代价比扫描
├── oscr.py                       # 检测级 / 图级 OSCR
├── open_set_closed_loop.py       # 拒识闭环施药仿真
├── expert_review.py              # 专家复核抽样 / 模拟 / 分析
├── make_unknown_calib_split.py   # unknown 池 -> 风险校准 / 评估清单
├── import_external_yolo.py       # 外部 YOLO zip -> known/unknown 类别切分
├── train_external.py             # 通用 YOLO 训练入口（吃 data_known.yaml）
├── cost_matrix.example.json      # 代价矩阵模板（必须换专家打分）
└── RISK_CONTROL.md               # 本文件
tests/
├── test_risk_model.py
├── test_oscr.py
├── test_closed_loop.py
└── test_expert_review.py
```

## 3. 数据契约

`open_set_eval.py` 的 `scores.csv` 每行是一个**已检出的框**：

| 列 | 含义 |
|---|---|
| `source` | `known` 或 `unknown` |
| `image` | 图片文件名 |
| `class` | 模型预测的已知类 |
| `gt_class` | known 行是数字类别 id；unknown 行为 `-1` |
| `conf` | 检测置信度 |
| `msp/entropy/energy/mahalanobis/proto/fusion` | 各打分器的未知度，越大越未知 |

`metrics.json` 的 `data` 字段提供分母：
`known_boxes`、`unknown_gt_boxes`、`unknown_detected_boxes`。
**检测器完全没框出的未知 GT 不计入误施药**（没有预测就没有施药动作），
但会在报告里单列为“静默漏检”，论文必须单独讨论。

## 4. 快速开始

在仓库根目录执行（PowerShell / bash 均可）：

```bash
# 1) 代价敏感风险 + conformal 阈值 + 交叉拟合 + bootstrap
python training/research/risk_model.py \
    --scores research_out/eval/S1_s42/scores.csv \
    --metrics research_out/eval/S1_s42/metrics.json \
    --scorer fusion --alpha 0.05 --delta 0.05 \
    --cost-matrix training/research/cost_matrix.example.json \
    --out research_out/risk/S1_s42 --bootstrap 1000

# 2) OSCR（框级 + 图级）
python training/research/oscr.py \
    --scores research_out/eval/S1_s42/scores.csv \
    --metrics research_out/eval/S1_s42/metrics.json \
    --scorer fusion --level both \
    --out research_out/oscr/S1_s42

# 3) 闭环施药仿真（tau 用上一步输出）
python training/research/open_set_closed_loop.py \
    --scores research_out/eval/S1_s42/scores.csv \
    --scorer fusion --tau 0.741169 \
    --cost-matrix training/research/cost_matrix.example.json \
    --policies closed_set,reject_hold,reject_review,oracle \
    --out research_out/closed_loop/S1_s42

# 4) 专家复核：先抽样，人工填 label/reviewer/seconds，再分析
python training/research/expert_review.py sample \
    --scores research_out/eval/S1_s42/scores.csv \
    --scorer fusion --tau 0.741169 --n 300 \
    --out research_out/expert/review_sheet.csv

python training/research/expert_review.py analyze \
    --sheet research_out/expert/review_sheet.csv \
    --out research_out/expert/analysis
```

`expert_review.py simulate` 可以用 GT 自动生成模拟标注，只用于跑通分析与单元测试，
**不能当论文里的专家结论**。

## 5. 风险受控阈值：两种正确姿势

### 5.1 有独立未知校准集（首选）

先用 `make_unknown_calib_split.py` 把 unknown 池按组拆成 calib / eval，再跑两次
`open_set_eval.py`。两次只差 `--unknown-list`，其余参数必须完全一致：

```bash
# 1) 拆 unknown 池（默认按单图；同园/同批连拍请用 --group-regex 绑定整组）
python training/research/make_unknown_calib_split.py \
    --split-dir research_out/open_set/S1 --calib-ratio 0.5 --seed 42

# 2) 校准集评估（只用来选 tau）
python training/research/open_set_eval.py --model <权重> \
    --split-dir research_out/open_set/S1 \
    --unknown-list research_out/open_set/S1/unknown/eval_split/calib.txt \
    --out research_out/eval_calib/S1

# 3) 评估集评估（只用来报数）
python training/research/open_set_eval.py --model <权重> \
    --split-dir research_out/open_set/S1 \
    --unknown-list research_out/open_set/S1/unknown/eval_split/eval.txt \
    --out research_out/eval/S1

# 4) 在 calib 上选阈值，在 eval 上报风险
python training/research/risk_model.py \
    --scores research_out/eval/S1/scores.csv \
    --calib-scores research_out/eval_calib/S1/scores.csv \
    --metrics research_out/eval/S1/metrics.json \
    --scorer fusion --alpha 0.05 --loss severity
```

这是论文主结果最干净的做法。注意 `--group-regex` 必须覆盖“同一茶园、同一
批次、同一次连拍”，否则 calib 与 eval 之间会近重复泄漏，风险保证失效。

### 5.2 没有独立校准集（当前可直接用）

用 `crossfit_crc` 做 5 折交叉拟合：每折用其余折选 tau、在本折评估，
报告 `fold_coverage` 与 `pooled_risk`。这比“在 eval 上选 tau 再报同一批数据”
可信得多，但仍属于事后估计，正文必须写明。

此时 `risk_metrics.md` 的 `calibration` 会标为 `in-sample`，只能当调试结果。

### 5.3 损失口径

- `--loss severity`：按类别代价加权（默认），适合“高风险类别不能放过”的叙事；
- `--loss binary`：只看未知是否被接受，alpha 直接解释为“未知接受率上限”，
  更适合和现有 `misapplication_rate` 对齐。

两种口径都应在论文里报，且要说明 `alpha` 的含义不同。

## 6. 论文里怎么用这些输出

| 论文位置 | 数据来源 | 建议表格/图 |
|---|---|---|
| RQ2 风险-覆盖 | `risk_coverage.csv/png` | 转人工率 vs 误施药率，标 calib/cost 两个工作点 |
| RQ3 风险保证 | `risk_metrics.json` 的 `selection`/`crossfit` | 经验风险、置信上界、折覆盖率 |
| RQ5 代价敏感性 | `cost_ratio.csv/png` | 代价比 1–1000 的期望代价与转人工率 |
| RQ6 闭环 | `closed_loop.csv/md` | 四策略的错喷/千帧、正确施药、复核工作量 |
| 专家复核 | `expert_review.md` | 拒识精确率 + Wilson CI、kappa、分钟/千次 |

主表建议至少包含：
AUROC、AUPR、FPR@95TPR、OSCR、AURC/E-AURC、risk@alpha、referral rate、expected cost。
其中 OSCR 用 `oscr.py`，其余用 `open_set_eval.py` + `risk_model.py`。

## 7. 仍然缺的实验（代码已就位，数据要补）

1. **真正的未知类**：现在 8 类留一仍是同源 near-OOD。需要自采 ≥3 类数据集外
   病害（茶网饼病、茶赤叶斑、螨害、药害/肥害/日灼），每类 ≥100 张。
2. **第三方打分器基线**：`open_set_eval.py` 只有 6 个自实现打分器，
   需要补 ODIN / OpenMax / KNN / 温度缩放 / detector-native 方法（VOS/OpenDet）。
3. **专家代价矩阵**：`cost_matrix.example.json` 是模板，必须 2–3 位植保专家
   独立打分，报 kappa，再做标量矩阵 vs 类别矩阵的对照。
4. **嵌套校准**：`fusion` 的拟合与 `tau` 共用同一批 calib 框存在乐观偏差，
   需要把 calib 再劈成 fit/threshold 两半，或做 5 折 cross-fitting。
5. **跨域风险**：`domain_eval.py` 已经有外部域，但还没接 OSCR/CRC；
   外部域只测不训，阈值也不许在外部域上调。

## 8. 已知限制（写进 Limitations）

- `scores.csv` 只有已检出框，漏检的未知 GT 不进入误施药统计；
- 闭环仿真是“图片重复 k 轮”的近似，不是真实视频流，帧间相关性与运动模糊未建模；
- 代价矩阵是相对值，不是人民币/农残超标概率；
- 专家复核目前是工具链，尚未有真实专家标注；
- CRC 的有限样本保证依赖可交换性，跨域时不成立，只能报经验覆盖率。

## 9. 测试

```bash
python -m pytest tests/test_risk_model.py tests/test_oscr.py \
                 tests/test_closed_loop.py tests/test_expert_review.py -q
```

28 个用例覆盖：代价矩阵归一化、CRC 阈值单调性、阈值退化为全拒识、
binary/severity 两种损失、bootstrap、OSCR 完美分离与随机基线、闭环四策略、
Wilson 区间、Cohen/Fleiss kappa，以及 unknown 池拆分与清单过滤。

## 10. 外部数据集接入实例（2026-12-08）

figshare 原始数据在本机被反爬拦截（HTTP 202/403），因此先用微信收到的
`Tea Leaf Diseases.v1i.yolov8.zip`（Roboflow，6 类，5180 张）跑通全链路。

类别映射：

| 外部类别 | 角色 |
|---|---|
| Brown Blight | known（跨域） |
| Healthy | known |
| Helopeltis | known（= Tea Mosquito bug） |
| Algal Leaf Spot | known（与 Black rot 是否同一病害待专家确认） |
| Gray Blight | unknown（真新类） |
| Red Leaf Spot | unknown（真新类） |

切分（`import_external_yolo.py`，按源图去增强、重新切分、丢弃混合图）：

- eval 模式：known 1854 张（calib 928 / eval 926），unknown 988 张；
- train 模式：known train 3050 / val 453，unknown 988 张。

训练（`train_external.py`）：yolov8s，640，batch 8，33 epoch 后停止
（验证 mAP50=0.994，mAP50-95=0.874，已收敛），权重 `data/models/ext_4cls.pt`。

开放集结果（entropy，未知 calib/eval 各 494 张）：

| 指标 | 值 |
|---|---:|
| AUROC | 0.8206 |
| OSCR | 0.8216 |
| pAUC@FPR10 | 0.2507 |
| CCR@FPR5 | 0.2533 |
| 风险约束 alpha（binary） | 0.10 |
| 测试集未知误施药率 | 4.66% |
| 交叉拟合折覆盖率 | 5/5 |
| 已知误拒率 | 75.1% |
| 转人工率（全部框） | 89.0% |

结论：风险上界守住了（0.0996 ≤ 0.10，测试 4.66%，CI [2.2%, 5.4%]），
但代价是 **75% 的已知病例也被转人工**，实际不可用。这说明当前 entropy
分数在 near-OOD（同数据集留出类）上的分离度不够，论文必须报告这条
risk-referral 权衡，而不是只报 AUROC。

闭环仿真（tau=0.108）：闭集 6 次施药/4 次错喷；拒识止损 5 次/3 次错喷；
转人工复核 1797 次（未知占比过高导致，仅作链路验证，不作为论文数字）。

**注意**：这是“同数据集留出类”的 near-OOD 试点，不是 figshare→外部的
跨域实验。论文主结果仍需 figshare 的 8 类 LOCO 权重；拿到数据后把
`--split-dir` 换成 S1/S5 即可复用同一套命令。

### 10.1 跨数据集真未知（`lichanglong77/tea-action` 的 8 类权重）

从该仓库取得 21.5MB 的完整 8 类权重（`data/models/tea_yolo_ll.pt`），
在外部数据集上做“3 类已知 + 2 类真未知”：

| 指标 | 值 |
|---|---:|
| 已知 TP（1854 张已知图） | 40 calib + 60 eval（域偏移极强） |
| 未知检出 | 222 / 494（**272 张未框出**） |
| 最佳打分器 | fusion（AUROC 0.7825 / mahalanobis 0.7789） |
| entropy | AUROC **0.3295**（方向反转，跨域不可用） |
| OSCR | 0.7842 |
| pAUC@FPR10 | 0.4733 |
| 风险 alpha（binary） | 0.10 |
| 测试集未知误施药率 | 0.81% |
| 已知误拒率 | 61.7% |
| 转人工率 | 90.4% |

这组结果暴露了两个必须写进论文的问题：

1. **风险不是被“拒识”守住的，而是被“漏检”守住的**：272/494 未知 GT
   根本没被框出，静默漏检不计入误施药，却同样危险。
2. **entropy 在跨域上方向反转**（AUROC 0.33）；不能把同域结论直接搬到外部域，
   融合/马氏距离更稳。

因此主表必须同时报 `unknown GT 检出率`、`误施药率`、`已知误拒率` 三个数，
否则“风险受控”会被审稿人认为是指标口径造成的假象。
