"""开放集拒识评估：未知打分（MSP / Entropy / Energy / Mahalanobis / Prototype）+ 阈值与代价。

为什么需要：
  论文要回答三个问题（RQ1~RQ3、RQ5）：
  1. 闭集模型遇到没见过的病会怎样（误诊率、置信度）；
  2. 哪个未知打分器最能分开已知/未知（AUROC / AUPR / FPR@95TPR）；
  3. 按"固定误拒率"或"代价最优"拒识后，误诊率、转人工率、期望代价如何变化。

实现要点（与设计文档 3.1~3.3 对齐）：
  - 检测级匹配复用 common.py：已知类要求同类且 IoU ≥ 0.5；未知类只要求 IoU ≥ 0.5；
  - 给 Detect 层注册 forward hook，捕获推理输出 y（[B, 4+nc, H*W]，类别通道已过 sigmoid）
    与 Detect 输入特征；对每个检测框，在 y 的 anchor 里找解码后 IoU 最大的位置，
    取该 anchor 的概率向量算 MSP / Entropy / Energy；
  - Mahalanobis / Prototype 用最后一层 Detect 输入特征在该 anchor 位置的通道向量，
    均值/协方差**只在 known/val 上拟合**，未知类不参与；
  - 阈值：τ_calib 在已知类检测框上按 --calib-ratio 取分位数（主结果）；
    τ_cost 在已知+未知数据上扫 100 个阈值使 C_mis·误诊数 + C_ref·复核数 最小。
    **测试集调阈值只用于分析，论文主结果必须用 τ_calib**；
  - calib / eval 协议：--calib-list / --eval-list 显式指定，或自动探测
    <split-dir>/known/eval_split/{calib,eval}.txt；阈值校准、Mahalanobis 均值/协方差、
    原型统计只在 calib 上拟合，AUROC/AUPR/FPR@95TPR/AURC/E-AURC/coverage@risk/
    代价曲线/已知类 mAP 只在 eval 上计算；两者都给不出时回退为 known/val 全量（旧行为）；
  - hook 因 Ultralytics 版本差异失败时优雅降级：只保留 MSP（取检测框 conf），
    并在 metrics.json / metrics.md 里写明 scorer_unavailable 原因，不崩溃；
  - 指标全部自行实现（AUROC 用秩和、AP 用 all-point 插值、FPR@TPR 用分位数），
    不新增 sklearn 依赖；
  - 选择性预测：框级标准 AURC 与 E-AURC（相对完美排序基线的超出量，完美分离=0）、
    coverage@5% / coverage@10%，以及按图像聚合的两套 AURC（图内任一未知框未被拒识即算该图错误）；
  - 代价比扫描：--cost-ratios 对每个 C_mis:C_ref 复用代价最优阈值扫描，
    输出 cost_ratio.csv 与 decision_curve.png（对数横轴 + 推荐工作点竖线）。

用法：
  python training\\research\\open_set_eval.py --model data\\models\\tea_yolo.pt ^
      --split-dir research_out\\open_set\\S1
  python training\\research\\open_set_eval.py --model ... --split-dir ... ^
      --scorer msp,energy,proto --calib-ratio 0.05 --cost-mis 10 --cost-ref 1
  python training\\research\\open_set_eval.py --model ... --split-dir ... --conf 0.1 --device cpu
  python training\\research\\open_set_eval.py --model ... --split-dir ... ^
      --cost-ratios 1,5,10,50,100 --recommend-ratio 10
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# Windows 下 numpy/torch/opencv 的 OpenMP 运行时冲突防护（OMP: Error #15）
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from common import (get_preds, iou_xyxy, load_data_yaml, match_image,  # noqa: E402
                    read_gt, require_weights, resolve_split)
# McNemar 的 Holm-Bonferroni 多重比较校正直接复用 stats_eval，避免两份实现漂移
from stats_eval import holm_bonferroni  # noqa: E402

# matplotlib 无显示环境：只保存图片不弹窗（与 training/train_yolo.py 一致）
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

SCORERS = ("msp", "entropy", "energy", "mahalanobis", "proto", "fusion",
           "openmax", "knn")
FEATURE_SCORERS = ("mahalanobis", "proto", "knn")
# OpenMax / kNN-OOD：开放集文献中最常用的两个"后处理 SOTA"基线。
# 二者都只在 calib 已知类上拟合，不参与训练，因此可与本项目的打分器公平对比。
OPENMAX_TAIL = 3      # 每个样本修正 top-k 个类（论文默认 1，检测任务中 3 更稳）
KNN_K = 5             # kNN 近邻数
# fusion 只用方向正确、判别力已验证的打分器。
# proto（Detect 输入特征的原型余弦距离）在实测中 AUROC≈0.50（等同随机），
# 若混入融合会引入噪声并让权重拟合不稳定，故默认剔除，仅作为单独指标输出。
FUSION_INPUTS = ("energy", "mahalanobis")
IOU_MATCH = 0.5
EPS = 1e-12


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="开放集拒识评估：未知打分 + 阈值校准 + 代价分析")
    parser.add_argument("--model", required=True, help="模型权重路径（.pt）")
    parser.add_argument("--split-dir", required=True,
                        help="开放集划分目录，如 research_out/open_set/S1")
    parser.add_argument("--scorer", default=",".join(SCORERS),
                        help="逗号列表：msp,entropy,energy,mahalanobis,proto,fusion（默认全部）")
    parser.add_argument("--calib-ratio", type=float, default=0.05,
                        help="已知类允许的误拒率，默认 0.05")
    parser.add_argument("--cost-mis", type=float, default=10.0, help="误诊代价 C_mis，默认 10")
    parser.add_argument("--cost-ref", type=float, default=1.0, help="转人工代价 C_ref，默认 1")
    parser.add_argument("--cost-ratios", default="1,2,5,10,20,50,100",
                        help="代价比扫描列表 C_mis:C_ref（C_ref 固定为 1），默认 1,2,5,10,20,50,100")
    parser.add_argument("--recommend-ratio", type=float, default=10.0,
                        help="决策曲线推荐工作点的代价比，默认 10；若不在列表中会自动追加")
    parser.add_argument("--conf", type=float, default=0.25, help="检测置信度阈值，默认 0.25")
    parser.add_argument("--imgsz", type=int, default=640, help="推理分辨率，默认 640")
    parser.add_argument("--device", default="auto", help="auto / cpu / 0，默认 auto")
    parser.add_argument("--calib-list", default=None,
                        help="阈值校准与特征拟合图像清单（每行一个相对 --split-dir 的路径）；"
                             "需同时给 --eval-list")
    parser.add_argument("--eval-list", default=None,
                        help="指标上报图像清单（每行一个相对 --split-dir 的路径）；"
                             "未给且存在 <split-dir>/known/eval_split/ 时自动启用")
    parser.add_argument("--unknown-list", default=None,
                        help="未知类图像清单（每行一个路径，绝对或相对 --split-dir）；"
                             "用于把 unknown 池拆成风险校准集 / 评估集，"
                             "配合 make_unknown_calib_split.py 使用")
    parser.add_argument("--out", default=None, help="输出目录，默认 <split-dir>/eval")
    return parser.parse_args(argv)


def canon(name: str) -> str:
    """类别短名归一化：复用划分脚本的 canonical_class（内部已做 try/except 兜底）。"""
    from make_open_set_split import canon as _canon

    return _canon(name)


# ============================================================
# 指标（纯 numpy 实现，便于单测）
# ============================================================
def _arr(values) -> np.ndarray:
    return np.asarray(list(values), dtype=np.float64).reshape(-1)


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """平均秩（处理并列），用于 Mann-Whitney 形式的 AUROC。"""
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def auroc(known_scores, unknown_scores) -> float:
    """已知 vs 未知的 AUROC，**分数越大越像已知类**（内部用未知度取反后传入）。

    等价于 P(s_known > s_unknown) + 0.5·P(相等)，用秩和公式实现，复杂度 O(n log n)。
    """
    known = _arr(known_scores)
    unknown = _arr(unknown_scores)
    if known.size == 0 or unknown.size == 0:
        return float("nan")
    ranks = _average_ranks(np.concatenate([known, unknown]))
    n_pos = unknown.size
    rank_sum = ranks[:known.size].sum()
    auc = (rank_sum - known.size * (known.size + 1) / 2.0) / (n_pos * known.size)
    return float(auc)


def auprc(known_scores, unknown_scores) -> float:
    """以未知为正类的平均精度 AP（all-point 插值），分数越大越像已知。

    即按分数升序（越靠前越像未知）累积 TP/FP；完美可分时 AP=1。
    未知占比很低时比 AUROC 更敏感，论文要求必须报告。
    """
    known = _arr(known_scores)
    unknown = _arr(unknown_scores)
    if known.size == 0 or unknown.size == 0:
        return float("nan")
    scores = np.concatenate([known, unknown])
    labels = np.concatenate([np.zeros(known.size), np.ones(unknown.size)])
    order = np.argsort(scores, kind="mergesort")   # 低分 = 更像未知，排前面
    labels = labels[order]
    tp = np.cumsum(labels)
    fp = np.cumsum(1.0 - labels)
    recall = tp / unknown.size
    precision = tp / np.maximum(tp + fp, EPS)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def fpr_at_tpr(known_scores, unknown_scores, tpr: float = 0.95) -> float:
    """把未知检出率（TPR）固定为 tpr，返回此时已知类被判为未知的比例（FPR）。

    分数越大越像已知：未知被判为未知 = 分数低于 τ，因此 τ 取未知分数的 tpr 分位，
    FPR = 已知分数 < τ 的比例。
    """
    known = _arr(known_scores)
    unknown = _arr(unknown_scores)
    if known.size == 0 or unknown.size == 0:
        return float("nan")
    tau = float(np.quantile(unknown, tpr))
    return float(np.mean(known < tau))


def threshold_at_fpr(known_scores, ratio: float) -> float:
    """按已知类允许误拒率 ratio 取分位数阈值（分数越大越未知，τ 以上判为拒识）。"""
    known = _arr(known_scores)
    if known.size == 0:
        return float("nan")
    ratio = min(max(float(ratio), 0.0), 1.0)
    return float(np.quantile(known, 1.0 - ratio))


def expected_cost(n_misdiagnosed: int, n_referred: int,
                  cost_mis: float, cost_ref: float) -> float:
    """期望代价 C_mis·误诊数 + C_ref·复核数（论文部署视角的唯一定义）。"""
    return float(cost_mis) * float(n_misdiagnosed) + float(cost_ref) * float(n_referred)


# ============================================================
# 选择性预测（AURC / coverage@risk，纯函数）
# ============================================================
def _selective_curve(scores, errors, tie_aware: bool = True
                     ) -> tuple[np.ndarray, np.ndarray]:
    """风险-覆盖率折线点（含起点 (0, 0)）。

    方向约定：scores **越大越像已知**（越应先被覆盖）；调用方若手里是未知度，先取负。
      - tie_aware=True：同分样本视为一个并列组，组内按随机顺序取期望——
        组内第 j 位的累计错误数 = 组前累计 + 组内错误数·j/组大小。
        这样结果不依赖输入先后顺序，且完全不可分时风险恒为未知占比。
      - tie_aware=False：同分时把错误（未知框）排在后面，得到"完美排序"基线。
    """
    s = _arr(scores)
    e = _arr(errors)
    n = s.size
    if n == 0 or e.size != n:
        return np.zeros(1), np.zeros(1)
    order = (np.argsort(-s, kind="mergesort") if tie_aware
             else np.lexsort((e, -s)))          # 主键 -s 升序 = s 降序；次键错误升序
    s_sorted, e_sorted = s[order], e[order]

    coverage = [0.0]
    risk = [0.0]
    cum_err = 0.0
    k = 0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        group_size = j - i + 1
        group_err = float(e_sorted[i:j + 1].sum())
        for step in range(1, group_size + 1):
            k += 1
            if tie_aware:
                # 并列组内取期望：累计错误按组内均匀分布折算
                errors_so_far = cum_err + group_err * step / group_size
            else:
                errors_so_far = cum_err + float(e_sorted[i + step - 1])
            coverage.append(k / n)
            risk.append(errors_so_far / k)
        cum_err += group_err
        i = j + 1
    return np.asarray(coverage), np.asarray(risk)


def _curve_area(coverage: np.ndarray, risk: np.ndarray) -> float:
    """梯形法求覆盖率 0→1 的曲线下面积（区间长度已归一化为 1）。"""
    if coverage.size < 2:
        return 0.0
    dx = coverage[1:] - coverage[:-1]
    return float(np.sum(dx * (risk[1:] + risk[:-1]) / 2.0))


def aurc(scores, errors) -> float:
    """标准 AURC：风险-覆盖率曲线下面积（**分数越大越像已知**，未知度需先取负）。

    曲线：按分数降序逐个覆盖，覆盖率 c=k/N，风险 = 前 k 个累计错误数 / k；
    并列分数按组内期望处理，避免顺序任意性。

    注意：标准定义下覆盖率必然到 1，因此 AURC 不会为 0——完美分离时其值
    约等于未知样本占比（错误全被排在最后）。若需要"相对最优排序"的改进量，
    用 excess_aurc()。
    """
    s = _arr(scores)
    e = _arr(errors)
    if s.size == 0 or e.size != s.size:
        return float("nan")
    return float(_curve_area(*_selective_curve(s, e, tie_aware=True)))


def excess_aurc(scores, errors) -> float:
    """E-AURC：相对"完美排序"（错误全部排在最后）的 AURC 超出量。

    完美分离时为 0；排序越差越大，完全不可分时约为 q(1-q)（q 为未知占比）。
    该指标与标准 AURC 必须同时报告，不能只用其中一个。
    """
    s = _arr(scores)
    e = _arr(errors)
    if s.size == 0 or e.size != s.size:
        return float("nan")
    raw = _curve_area(*_selective_curve(s, e, tie_aware=True))
    oracle = _curve_area(*_selective_curve(s, e, tie_aware=False))
    return float(max(0.0, raw - oracle))


def coverage_at_risk(scores, errors, risk: float) -> float:
    """错误率不超过 risk 时的最大覆盖率；**分数越大越像已知**（未知度需先取负）。

    逐个前缀检查累计错误率，返回满足条件的最长前缀长度 / 样本数。
    """
    s = _arr(scores)
    e = _arr(errors)
    if s.size == 0 or e.size != s.size:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    e = e[order]
    k = np.arange(1, s.size + 1, dtype=np.float64)
    ok = np.cumsum(e) / k <= float(risk) + 1e-12
    if not ok.any():
        return 0.0
    return float(k[np.where(ok)[0].max()] / s.size)


def image_level_scores(items: list[dict], scorer: str
                       ) -> tuple[list[float], list[float]]:
    """把检测框聚合到图像级：(整图分数, 整图错误)，供图级 AURC 使用。

    同一张图多个框时，取**最可疑框**（未知度最大）代表整图：只有该框未被拒识，
    图内其余框才可能全部保留；一旦它被拒识，整图即转人工。因此
    图分数 = -max(未知度)（取负后越大越"整图安全"、越应先覆盖），
    图错误 = 该图至少含一个未知框（未拒识即为误诊）。
    """
    by_image: dict[str, list[dict]] = {}
    for item in items:
        if scorer not in item["scores"]:
            continue
        by_image.setdefault(item["image"], []).append(item)
    scores: list[float] = []
    errors: list[float] = []
    for boxes in by_image.values():
        worst = max(item["scores"][scorer] for item in boxes)
        scores.append(-float(worst))
        errors.append(1.0 if any(item["source"] == "unknown" for item in boxes) else 0.0)
    return scores, errors


def selective_metrics(known_items: list[dict], unknown_items: list[dict],
                      scorer: str) -> dict:
    """单个打分器的选择性预测指标：框级 AURC / coverage@5% / coverage@10% + 图级 AURC。"""
    known_scores = [it["scores"][scorer] for it in known_items if scorer in it["scores"]]
    unknown_scores = [it["scores"][scorer] for it in unknown_items if scorer in it["scores"]]
    # 现有打分器输出的是未知度（越大越未知），AURC 约定越大越像已知，故统一取负
    scores = [-v for v in known_scores] + [-v for v in unknown_scores]
    errors = [0.0] * len(known_scores) + [1.0] * len(unknown_scores)
    row = {
        "n_known": len(known_scores),
        "n_unknown": len(unknown_scores),
        "aurc": _round_or_none(aurc(scores, errors)),
        "e_aurc": _round_or_none(excess_aurc(scores, errors)),
        "coverage_at_5pct": _round_or_none(coverage_at_risk(scores, errors, 0.05)),
        "coverage_at_10pct": _round_or_none(coverage_at_risk(scores, errors, 0.10)),
        "n_images": 0,
        "aurc_image": None,
        "e_aurc_image": None,
    }
    image_scores, image_errors = image_level_scores(known_items + unknown_items, scorer)
    if image_scores:
        row["n_images"] = len(image_scores)
        row["aurc_image"] = _round_or_none(aurc(image_scores, image_errors))
        row["e_aurc_image"] = _round_or_none(excess_aurc(image_scores, image_errors))
    return row


def ap_from_tp(conf: np.ndarray, tp: np.ndarray, n_gt: int) -> float:
    """由"按置信度排序后的 TP 标记"计算单类 AP（VOC 2010 all-point 插值）。"""
    if n_gt <= 0 or len(tp) == 0:
        return 0.0
    order = np.argsort(-conf, kind="mergesort")
    tp = tp[order].astype(np.float64)
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1.0 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, EPS)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_map50_95(image_records: list[dict], class_names: list[str]) -> dict:
    """用已有预测重算已知类 mAP50 / mAP50-95（不调用 model.val，避免类别索引错配）。"""
    ious = np.arange(0.5, 1.0, 0.05)
    nc = len(class_names)
    aps = np.full((nc, len(ious)), np.nan)
    counts = np.zeros(nc, dtype=int)
    for c in range(nc):
        n_gt = sum(1 for rec in image_records for g in rec["gts"] if g["cls"] == c)
        counts[c] = n_gt
        if n_gt == 0:
            continue
        flat = [(ii, p) for ii, rec in enumerate(image_records)
                for p in rec["preds"] if p["cls"] == c]
        if not flat:
            aps[c] = 0.0
            continue
        flat.sort(key=lambda item: -item[1]["conf"])
        confs = np.asarray([p["conf"] for _, p in flat], dtype=np.float64)
        for ti, thr in enumerate(ious):
            used: dict[int, set[int]] = {}
            tp = np.zeros(len(flat), dtype=bool)
            for rank, (ii, p) in enumerate(flat):
                best, best_j = 0.0, -1
                for j, g in enumerate(image_records[ii]["gts"]):
                    if g["cls"] != c or j in used.get(ii, set()):
                        continue
                    value = iou_xyxy(p["box"], g["box"])
                    if value > best:
                        best, best_j = value, j
                if best_j >= 0 and best >= thr:
                    used.setdefault(ii, set()).add(best_j)
                    tp[rank] = True
            aps[c, ti] = ap_from_tp(confs, tp, n_gt)

    valid = counts > 0
    if not valid.any():
        return {"map50": float("nan"), "map50_95": float("nan"), "per_class": {}, "n_gt": {}}
    return {
        "map50": float(np.mean(aps[valid, 0])),
        "map50_95": float(np.mean(aps[valid])),
        "per_class": {class_names[c]: round(float(np.mean(aps[c])), 4)
                      for c in range(nc) if valid[c]},
        "n_gt": {class_names[c]: int(counts[c]) for c in range(nc) if valid[c]},
    }


# ============================================================
# 类别映射
# ============================================================
def build_model_to_known(model_names: dict, known_names: list[str]) -> dict[int, int]:
    """模型类别 id -> known/data_known.yaml 的类别 id；不属于已知类的记 -1。

    模型（尤其现成 8 类权重）的类别顺序与某组 known 的重映射顺序不一定一致，
    因此必须按**短名**对齐，不能假设 id 相同。
    """
    mapping: dict[int, int] = {}
    for mid, name in sorted(model_names.items()):
        short = canon(name)
        mapping[int(mid)] = known_names.index(short) if short in known_names else -1
    return mapping


# ============================================================
# Detect 层 hook
# ============================================================
class DetectCapture:
    """捕获 Detect 的输入特征与推理输出，供未知打分使用。

    Ultralytics 不同版本的 Detect.forward 返回结构不同：
      - 8.x 推理：return (y, x)，y 为 [B, 4+nc, N]（类别通道已 sigmoid），
        x 在新版是 dict（含 one2many.scores 原始 logits），旧版是输入特征列表；
      - 训练/导出：返回 dict 或单张量。
    这里用 forward_pre_hook 拿输入特征、forward_hook 拿输出，并对结构做宽松解析；
    解析失败即把 status 置为 unavailable 并停用（后续自动降级到 MSP）。
    """

    def __init__(self) -> None:
        self.armed = False
        self.status = "ok"
        self.reason = ""
        self.queue: list[dict] = []
        self._feats = None
        self._handles: list = []
        self.head = None
        self.n_batches = 0

    def attach(self, module) -> None:
        """在**实际参与推理**的 nn.Module 上挂 hook。

        注意：Ultralytics 8.4 的 predictor.setup_model 会 deepcopy 模型，
        因此必须对 yolo.predictor.model 内的模块挂 hook，而不是对 yolo.model。
        """
        try:
            from ultralytics.nn.modules.head import Detect

            head = None
            for sub in module.modules():
                if isinstance(sub, Detect):
                    head = sub
                    break
            if head is None:
                raise RuntimeError("模型里没有 Detect 层")
            self.head = head
            self._handles.append(head.register_forward_pre_hook(self._pre))
            self._handles.append(head.register_forward_hook(self._post))
        except Exception as e:  # noqa: BLE001 - 版本差异时优雅降级
            self.status = "unavailable"
            self.reason = f"挂载 Detect hook 失败：{e}"

    def detach(self) -> None:
        for handle in self._handles:
            try:
                handle.remove()
            except Exception:  # noqa: BLE001
                pass
        self._handles = []

    def reset(self) -> None:
        self.queue = []
        self._feats = None

    def _pre(self, module, inputs) -> None:
        if not self.armed:
            return
        try:
            feats = inputs[0] if inputs else None
            self._feats = feats if isinstance(feats, (list, tuple)) else None
        except Exception:  # noqa: BLE001
            self._feats = None

    def _fail(self, reason: str) -> None:
        self.status = "unavailable"
        self.reason = reason
        self.armed = False
        self.queue = []

    def _post(self, module, inputs, output) -> None:
        if not self.armed:
            return
        try:
            if isinstance(output, tuple) and len(output) >= 2:
                y, aux = output[0], output[1]
            else:
                y, aux = output, None
            if not hasattr(y, "detach"):
                raise TypeError(f"输出类型 {type(y).__name__} 不是张量")
            if y.ndim != 3:
                raise ValueError(f"输出维度为 {y.ndim}（期望 3：B, 4+nc, N）")
            nc = int(getattr(module, "nc", 0))
            if nc and y.shape[1] != 4 + nc:
                raise ValueError(f"输出通道 {y.shape[1]} ≠ 4+nc={4 + nc}")

            feats = self._feats
            logits = None
            if isinstance(aux, dict):
                node = aux.get("one2many", aux)
                if isinstance(node, dict):
                    if feats is None and isinstance(node.get("feats"), (list, tuple)):
                        feats = node["feats"]
                    if isinstance(node.get("scores"), torch_tensor_type()):
                        logits = node["scores"]
            if feats is None or len(feats) == 0:
                raise ValueError("未捕获到 Detect 输入特征")

            last = feats[-1]
            stride = module.stride
            # 用最后一层的 stride 反推网络输入尺寸（rect 推理时输入可能不是正方形）
            stride_last = float(stride[-1].detach().cpu().item()) if len(stride) else 32.0
            net_h = int(last.shape[2] * stride_last)
            net_w = int(last.shape[3] * stride_last)
            # Ultralytics v8/v9 默认 decode 成 xywh；xyxy=True 的头才是 xyxy
            xywh = not bool(getattr(module, "xyxy", False))
            self.queue.append({
                "y": y.detach().to("cpu", torch_float_type()).numpy(),
                "logits": (logits.detach().to("cpu", torch_float_type()).numpy()
                           if logits is not None else None),
                "feat": last.detach().to("cpu", torch_float_type()).numpy(),
                "bs": int(y.shape[0]),
                "left": int(y.shape[0]),
                "net": (net_w, net_h),
                "xywh": xywh,
            })
            self.n_batches += 1
        except Exception as e:  # noqa: BLE001 - 一次解析失败即全局降级
            self._fail(f"解析 Detect 输出失败：{e}")

    def consume(self):
        """按结果顺序取 (bundle, 批内下标)；没有捕获或已降级时返回 (None, -1)。"""
        if self.status != "ok":
            return None, -1
        while self.queue:
            bundle = self.queue[0]
            if bundle["left"] <= 0:
                self.queue.pop(0)
                continue
            index = bundle["bs"] - bundle["left"]
            bundle["left"] -= 1
            return bundle, index
        return None, -1


def torch_tensor_type():
    """延迟导入 torch.Tensor，避免脚本导入阶段强依赖 torch。"""
    import torch

    return torch.Tensor


def torch_float_type():
    import torch

    return torch.float32


def _net_transform(orig_shape: tuple[int, int], net_h: int, net_w: int):
    """原图坐标 -> letterbox 后网络输入坐标的 gain / padding（与 Ultralytics 一致）。"""
    h0, w0 = float(orig_shape[0]), float(orig_shape[1])
    gain = min(net_w / max(w0, 1.0), net_h / max(h0, 1.0))
    pad_x = (net_w - w0 * gain) / 2.0
    pad_y = (net_h - h0 * gain) / 2.0
    return gain, pad_x, pad_y


def _iou_vector(anchors: np.ndarray, box: np.ndarray) -> np.ndarray:
    """anchors [N,4] 与单个 box [4] 的 IoU，向量化实现。"""
    ix1 = np.maximum(anchors[:, 0], box[0])
    iy1 = np.maximum(anchors[:, 1], box[1])
    ix2 = np.minimum(anchors[:, 2], box[2])
    iy2 = np.minimum(anchors[:, 3], box[3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = np.clip(anchors[:, 2] - anchors[:, 0], 0, None) * np.clip(
        anchors[:, 3] - anchors[:, 1], 0, None)
    area_b = (box[2] - box[0]) * (box[3] - box[1])
    union = area_a + area_b - inter
    return inter / np.maximum(union, EPS)


def free_energy_unknown(logits: np.ndarray) -> float:
    """Free energy 未知度分数：E = -logsumexp(logits)，越大越未知。

    注意方向：logsumexp 越大表示模型越自信（越像已知），因此未知度必须取负号。
    早期版本在这里多取了一次负号，导致 energy 的 AUROC 掉到 0.1~0.2
    （等价于方向取反），此处固定为唯一实现，并由单测守护。
    """
    vector = np.asarray(logits, dtype=np.float64).ravel()
    if vector.size == 0:
        return 0.0
    peak = float(np.max(vector))
    logsumexp = peak + math.log(float(np.sum(np.exp(vector - peak))) + EPS)
    return -logsumexp


def box_unknown_scores(bundle: dict, batch_idx: int, box, orig_shape
                       ) -> dict | None:
    """为单个检测框计算 MSP / Entropy / Energy，并取出用于 Mahan./Proto 的特征向量。

    返回 {"msp","entropy","energy","feature","anchor_iou"}；任何异常返回 None。
    """
    try:
        y = bundle["y"][batch_idx]              # [4+nc, N]
        raw = y[:4].T                            # [N, 4]（网络输入像素坐标）
        if bundle.get("xywh", False):
            # 解码结果是 (cx, cy, w, h)，先转 xyxy 再算 IoU
            anchors = np.stack([
                raw[:, 0] - raw[:, 2] / 2.0, raw[:, 1] - raw[:, 3] / 2.0,
                raw[:, 0] + raw[:, 2] / 2.0, raw[:, 1] + raw[:, 3] / 2.0,
            ], axis=1)
        else:
            anchors = raw
        net_w, net_h = bundle["net"]
        gain, pad_x, pad_y = _net_transform(orig_shape, net_h, net_w)
        box_net = np.asarray([
            box[0] * gain + pad_x, box[1] * gain + pad_y,
            box[2] * gain + pad_x, box[3] * gain + pad_y,
        ], dtype=np.float64)
        ious = _iou_vector(anchors, box_net)
        k = int(np.argmax(ious))

        probs = np.clip(y[4:, k].astype(np.float64), 0.0, 1.0)
        msp = float(probs.max()) if probs.size else 0.0
        entropy = float(-np.sum(probs * np.log(probs + EPS)))

        logits = bundle.get("logits")
        if logits is not None and logits.shape[-1] == y.shape[-1]:
            vector = logits[batch_idx][:, k].astype(np.float64)
        else:  # 没有原始 logits 时用逆 sigmoid 还原，数值上有轻微偏差
            p = np.clip(probs, 1e-4, 1.0 - 1e-4)
            vector = np.log(p / (1.0 - p))
        energy = free_energy_unknown(vector)

        feat = bundle["feat"][batch_idx]         # [C, H, W]
        _, fh, fw = feat.shape
        if bundle.get("xywh", False):
            cx, cy = float(y[0, k]), float(y[1, k])
        else:
            cx = (y[0, k] + y[2, k]) / 2.0
            cy = (y[1, k] + y[3, k]) / 2.0
        gx = min(fw - 1, max(0, int(round(cx / max(net_w, 1) * fw))))
        gy = min(fh - 1, max(0, int(round(cy / max(net_h, 1) * fh))))
        return {
            "msp": msp,
            "entropy": entropy,
            "energy": energy,                    # free energy：越大越未知（勿再取负）
            "energy_raw": energy,
            "feature": feat[:, gy, gx].astype(np.float64),
            # 原始分类概率与 logits：供 OpenMax（EVT 校准）与 kNN-OOD 使用
            "probs": probs.astype(np.float64),
            "logits": np.asarray(vector, dtype=np.float64),
            "anchor_iou": float(ious[k]),
        }
    except Exception:  # noqa: BLE001 - 单框失败不应中断整轮评估
        return None


# ============================================================
# 推理：已知 / 未知验证集
# ============================================================
def _make_item(image: Path, source: str, pred: dict, gt_cls: int,
               scored: dict | None) -> dict:
    item = {
        "image": str(image),
        "source": source,
        "cls": pred.get("name", str(pred["cls"])),
        "gt_cls": int(gt_cls),
        "conf": float(pred["conf"]),
        "box": tuple(float(v) for v in pred["box"]),
        "anchor_iou": float("nan"),
        "feature": None,
        "probs": None,
        "logits": None,
        "scores": {},
    }
    if scored:
        item["anchor_iou"] = scored["anchor_iou"]
        item["feature"] = scored["feature"]
        item["probs"] = scored.get("probs")
        item["logits"] = scored.get("logits")
        item["scores"] = {
            "msp": 1.0 - scored["msp"],          # MSP 取反：越大越未知
            "entropy": scored["entropy"],
            "energy": scored["energy"],
        }
    else:
        # hook 不可用时的降级口径：检测框 conf 本身就是 MSP
        item["scores"] = {"msp": 1.0 - float(pred["conf"])}
    return item


def _predict_stream(model, images: list[Path], args: argparse.Namespace,
                    capture: DetectCapture):
    """逐张产出 (下标, Results, 捕获 bundle, 批内下标)；capture 关闭时后两项为 None/-1。

    这里刻意**一张一张**调用 ``predict``，而不是传 list 给 Ultralytics：
    在部分版本/驱动组合下，长 list 会一次性申请与图片数成正比的显存
    （1800+ 张约 8.5GB），8GB 显卡直接 OOM。单图调用的额外开销很小，
    但显存稳定在 batch=1 的水平。
    """
    for i, path in enumerate(images):
        results = model.predict(
            source=str(path),
            conf=args.conf,
            imgsz=args.imgsz,
            device=_device(args.device),
            verbose=False,
            stream=False,
        )
        result = results[0]
        bundle, index = capture.consume()
        yield i, result, bundle, index
        if (i + 1) % 200 == 0:
            print(f"  已推理 {i + 1}/{len(images)} 张……")


def _device(value: str):
    value = (value or "").strip()
    return None if value in ("", "auto") else value


def infer_known(model, images: list[Path], labels: list[Path],
                known_names: list[str], model_to_known: dict[int, int],
                model_names: dict[int, str], capture: DetectCapture,
                args: argparse.Namespace) -> dict:
    """已知类验证集：只保留同类且 IoU ≥ 0.5 的 TP 框参与未知打分校准。"""
    items: list[dict] = []
    image_records: list[dict] = []
    failed_boxes = 0
    for i, result, bundle, b in _predict_stream(model, images, args, capture):
        h, w = result.orig_shape[:2]
        gts = read_gt(labels[i], w, h, len(known_names))
        preds = []
        for p in get_preds(result):
            preds.append({
                "cls": model_to_known.get(int(p["cls"]), -1),
                "conf": p["conf"],
                "box": p["box"],
                "name": model_names.get(int(p["cls"]), str(p["cls"])),
            })
        image_records.append({"image": str(images[i]), "preds": preds, "gts": gts})
        matched = match_image(preds, gts, IOU_MATCH)
        for pred, gt_index, _ in matched["tp"]:
            scored = box_unknown_scores(bundle, b, pred["box"], (h, w)) if bundle else None
            if bundle is not None and scored is None:
                failed_boxes += 1
            items.append(_make_item(images[i], "known", pred, gts[gt_index]["cls"], scored))
    return {"items": items, "images": image_records, "failed_boxes": failed_boxes}


def match_unknown(preds: list[dict], gts: list[dict], iou_thr: float = IOU_MATCH):
    """未知匹配：只要求 IoU ≥ iou_thr，不看类别；每个 GT / 预测一对一。"""
    used: set[int] = set()
    pairs: list[tuple[dict, int, float]] = []
    for gi, gt in enumerate(gts):
        best, best_pi = 0.0, -1
        for pi, pred in enumerate(preds):
            if pi in used:
                continue
            value = iou_xyxy(pred["box"], gt["box"])
            if value > best:
                best, best_pi = value, pi
        if best_pi >= 0 and best >= iou_thr:
            used.add(best_pi)
            pairs.append((preds[best_pi], gi, best))
    return pairs


def infer_unknown(model, images: list[Path], labels: list[Path],
                  model_names: dict[int, str], capture: DetectCapture,
                  args: argparse.Namespace, n_unknown_classes: int = 1) -> dict:
    """未知验证集：统计 GT 总数、被检测出的未知框（任意类别）及其分数。

    ``n_unknown_classes`` 必须等于 data_unknown.yaml 的类别数；若写死 1，
    第二个未知类的 GT 会因 class id 越界被 read_gt 丢掉，unknown GT 数偏低。
    """
    items: list[dict] = []
    n_gt = 0
    failed_boxes = 0
    for i, result, bundle, b in _predict_stream(model, images, args, capture):
        h, w = result.orig_shape[:2]
        gts = read_gt(labels[i], w, h, max(1, int(n_unknown_classes)))
        n_gt += len(gts)
        preds = get_preds(result)
        for pred in preds:
            pred["name"] = model_names.get(int(pred["cls"]), str(pred["cls"]))
        for pred, gt_index, _ in match_unknown(preds, gts):
            scored = box_unknown_scores(bundle, b, pred["box"], (h, w)) if bundle else None
            if bundle is not None and scored is None:
                failed_boxes += 1
            items.append(_make_item(images[i], "unknown", pred, -1, scored))
    return {"items": items, "n_gt": n_gt, "failed_boxes": failed_boxes}


# ============================================================
# 特征分布：Mahalanobis / Prototype
# ============================================================
def fit_feature_stats(items: list[dict], n_classes: int, shrinkage: float = 1e-2
                      ) -> tuple[dict | None, str]:
    """在 known/val 的 TP 特征上拟合每类均值与共享协方差（未知类不参与）。"""
    rows = [(it["feature"], it["gt_cls"]) for it in items
            if it["feature"] is not None and it["gt_cls"] >= 0]
    if len(rows) < 2:
        return None, "known/val 可用特征不足 2 个，无法拟合特征分布"
    dim = int(rows[0][0].size)
    if dim > 1024:
        return None, f"特征维度 {dim} 过大，已跳过 Mahalanobis/Prototype"
    features = np.stack([r[0] for r in rows])
    labels = np.asarray([r[1] for r in rows], dtype=int)

    means = np.zeros((n_classes, dim), dtype=np.float64)
    valid = np.zeros(n_classes, dtype=bool)
    for c in range(n_classes):
        subset = features[labels == c]
        if subset.size == 0:
            continue
        means[c] = subset.mean(axis=0)
        valid[c] = True
    if not valid.any():
        return None, "known/val 没有任何类别的特征样本"

    cov = np.zeros((dim, dim), dtype=np.float64)
    for c in np.where(valid)[0]:
        centered = features[labels == c] - means[c]
        cov += centered.T @ centered
    cov /= max(len(features) - 1, 1)
    trace = float(np.trace(cov)) / dim
    cov += np.eye(dim) * (shrinkage * trace if trace > 0 else 1e-3)
    precision = np.linalg.pinv(cov)

    prototypes = means[valid].copy()
    norms = np.linalg.norm(prototypes, axis=1, keepdims=True)
    prototypes /= np.maximum(norms, EPS)

    return {
        "means": means[valid],
        "classes": np.where(valid)[0],
        "precision": precision,
        "prototypes": prototypes,
        "n_per_class": {int(c): int(np.sum(labels == c)) for c in np.where(valid)[0]},
    }, ""


def add_feature_scores(items: list[dict], stats: dict) -> None:
    """给每个 item 填 mahalanobis（最近类距离）与 proto（1 - 最大余弦相似度）。"""
    means = stats["means"]
    precision = stats["precision"]
    prototypes = stats["prototypes"]
    for item in items:
        vector = item["feature"]
        if vector is None:
            continue
        diffs = means - vector
        mahal = np.einsum("kc,cd,kd->k", diffs, precision, diffs)
        item["scores"]["mahalanobis"] = float(np.min(mahal))
        unit = vector / max(float(np.linalg.norm(vector)), EPS)
        item["scores"]["proto"] = float(1.0 - np.max(prototypes @ unit))


# ============================================================
# 融合分数（逻辑回归，numpy 实现）
# ============================================================
def fit_fusion(items: list[dict], inputs=FUSION_INPUTS, iters: int = 400,
               lr: float = 0.5, l2: float = 1e-3) -> tuple[dict | None, str]:
    """在已知+未知检测框上拟合 σ(w·z+b)，z 为各分数标准化后的向量。

    注意：融合权重与阈值共用同一批验证框，存在轻度乐观偏差；论文中应写明
    "融合权重在验证集上拟合"，并优先用 τ_calib 报告主结果。
    """
    usable = [it for it in items
              if all(k in it["scores"] for k in inputs) and it["feature"] is not None]
    if len(usable) < 10:
        return None, "可用检测框不足 10 个，无法拟合融合权重"
    raw = np.asarray([[it["scores"][k] for k in inputs] for it in usable], dtype=np.float64)
    target = np.asarray([1.0 if it["source"] == "unknown" else 0.0 for it in usable])
    if target.min() == target.max():
        return None, "融合拟合需要同时包含已知与未知检测框"
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std < EPS] = 1.0
    x = (raw - mean) / std
    w = np.zeros(x.shape[1], dtype=np.float64)
    b = 0.0
    n = len(x)
    for _ in range(max(1, iters)):
        z = np.clip(x @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad_w = x.T @ (p - target) / n + l2 * w
        grad_b = float(np.mean(p - target))
        w -= lr * grad_w
        b -= lr * grad_b
    return {"inputs": list(inputs), "w": w, "b": b, "mean": mean, "std": std,
            "n": int(n)}, ""


def apply_fusion(items: list[dict], fusion: dict) -> None:
    inputs = fusion["inputs"]
    for item in items:
        if not all(k in item["scores"] for k in inputs):
            continue
        vector = np.asarray([item["scores"][k] for k in inputs], dtype=np.float64)
        z = float(((vector - fusion["mean"]) / fusion["std"]) @ fusion["w"] + fusion["b"])
        item["scores"]["fusion"] = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


# ============================================================
# SOTA 后处理基线：OpenMax（EVT）与 kNN-OOD（特征近邻）
# ============================================================
def fit_openmax(items: list[dict], min_samples: int = 8) -> tuple[dict | None, str]:
    """按预测类拟合 MAV 与 Weibull 尾分布（Bendale & Boult, 2016）。

    YOLO 检测头是多标签 sigmoid，而 OpenMax 原假设 softmax；这里对 logits 直接做
    softmax 归一化后使用，属于任务适配，论文方法节必须写明这一点。
    只在 calib 已知类上拟合，不参与训练，因此与本书其余打分器口径一致。
    """
    try:
        from scipy.stats import weibull_min
    except Exception:  # noqa: BLE001
        return None, "scipy 不可用，无法拟合 Weibull 尾分布"

    groups: dict[int, list[np.ndarray]] = {}
    for it in items:
        logits = it.get("logits")
        if logits is None:
            continue
        groups.setdefault(int(np.argmax(logits)), []).append(logits)
    if len(groups) < 2:
        return None, "可用预测类别不足 2 个，无法拟合 OpenMax"

    mav: dict[int, np.ndarray] = {}
    tail: dict[int, tuple] = {}
    for cls, rows in groups.items():
        if len(rows) < min_samples:
            continue
        matrix = np.asarray(rows, dtype=np.float64)
        mav[cls] = matrix.mean(axis=0)
        excess = matrix[:, cls] - mav[cls][cls]
        excess = excess[excess > 0]
        if excess.size < 10:
            continue
        try:
            shape, loc, scale = weibull_min.fit(excess, floc=0)
            tail[cls] = (float(shape), float(loc), float(scale))
        except Exception:  # noqa: BLE001 - 单类拟合失败只影响该类修正
            continue
    if not mav:
        return None, "OpenMax 拟合失败（各类样本不足）"
    return {"mav": mav, "tail": tail, "n_classes": len(mav)}, ""


def add_openmax_scores(items: list[dict], model: dict) -> None:
    """写入 openmax 未知度（1 - 修正后最大概率，越大越未知）。"""
    from scipy.stats import weibull_min

    mav, tail = model["mav"], model["tail"]
    for it in items:
        logits = it.get("logits")
        if logits is None:
            continue
        cls = int(np.argmax(logits))
        if cls not in mav:
            continue
        delta = logits - mav[cls]
        adjusted = logits.astype(np.float64).copy()
        unknown_mass = 0.0
        for j in np.argsort(delta)[-OPENMAX_TAIL:]:
            j = int(j)
            if delta[j] <= 0 or j not in tail:
                continue
            shape, loc, scale = tail[j]
            alpha = 1.0 - float(weibull_min.cdf(delta[j], shape, loc, scale))
            alpha = min(max(alpha, 0.0), 1.0)
            unknown_mass += (1.0 - alpha) * max(float(logits[j]), 0.0)
            adjusted[j] = alpha * float(logits[j])
        z = np.append(adjusted, unknown_mass)
        z -= z.max()
        p = np.exp(z)
        total = float(p.sum())
        it["scores"]["openmax"] = float(1.0 - (p.max() / total if total > 0 else 1.0))


def fit_knn(items: list[dict], k: int = KNN_K) -> tuple[dict | None, str]:
    """用 calib 已知类特征建库（L2 归一化后的余弦近邻）。"""
    feats = [it["feature"] for it in items if it["feature"] is not None]
    if len(feats) < k + 1:
        return None, "calib 特征不足，无法建立 kNN 库"
    matrix = np.asarray(feats, dtype=np.float64)
    matrix /= (np.linalg.norm(matrix, axis=1, keepdims=True) + EPS)
    return {"matrix": matrix, "k": int(k)}, ""


def add_knn_scores(items: list[dict], model: dict,
                   leave_self_out: bool = False, chunk: int = 512) -> None:
    """写入 knn 未知度（1 - 前 k 个近邻平均余弦相似度，越大越未知）。

    leave_self_out=True 用于给 calib 自身打分：库与查询是同一批特征，
    不排除自身会得到相似度 1、把 calib 分数整体压低，导致 τ 偏小、误拒率虚高。
    """
    rows, positions = [], []
    for i, it in enumerate(items):
        if it["feature"] is not None:
            rows.append(it["feature"])
            positions.append(i)
    if not rows:
        return
    matrix = np.asarray(rows, dtype=np.float64)
    matrix /= (np.linalg.norm(matrix, axis=1, keepdims=True) + EPS)
    bank = model["matrix"]
    k = model["k"]
    for start in range(0, matrix.shape[0], chunk):
        block = matrix[start:start + chunk]
        sim = block @ bank.T
        if leave_self_out:
            for r in range(block.shape[0]):
                idx = start + r
                if idx < sim.shape[1]:
                    sim[r, idx] = -np.inf
        kth = min(k, sim.shape[1])
        part = np.partition(sim, -kth, axis=1)[:, -kth:]
        scores = 1.0 - part.mean(axis=1)
        for r, value in enumerate(scores):
            items[positions[start + r]]["scores"]["knn"] = float(value)


# ============================================================
# 阈值与拒识指标
# ============================================================
def evaluate_at_threshold(known_items: list[dict], unknown_items: list[dict],
                          n_unknown_gt: int, scorer: str, tau: float,
                          cost_mis: float, cost_ref: float) -> dict:
    """在给定 τ 下统计拒识指标；分数 > τ 判为"拒识/转人工"。"""
    known_n = len(known_items)
    unknown_n = len(unknown_items)
    known_rejected = sum(1 for it in known_items if it["scores"].get(scorer, -1.0) > tau)
    unknown_rejected = sum(1 for it in unknown_items if it["scores"].get(scorer, -1.0) > tau)
    unknown_mis = unknown_n - unknown_rejected
    total_boxes = known_n + unknown_n
    return {
        "tau": round(float(tau), 6),
        "known_boxes": known_n,
        "known_false_rejection": known_rejected,
        "known_false_rejection_rate": round(known_rejected / known_n, 4) if known_n else None,
        "unknown_gt_boxes": int(n_unknown_gt),
        "unknown_detected_boxes": unknown_n,
        "unknown_rejected": unknown_rejected,
        "unknown_recall": round(unknown_rejected / n_unknown_gt, 4) if n_unknown_gt else None,
        "unknown_recall_detected": round(unknown_rejected / unknown_n, 4) if unknown_n else None,
        "misdiagnosed_boxes": unknown_mis,
        "misdiagnosis_rate": round(unknown_mis / n_unknown_gt, 4) if n_unknown_gt else None,
        "undetected_rate": (round((n_unknown_gt - unknown_n) / n_unknown_gt, 4)
                            if n_unknown_gt else None),
        # 未知类"静默漏检"：检测器根本没框出的未知 GT。
        # 误诊率 + 未知漏检率 + 未知召回率 = 1（分母均为未知 GT 总数）。
        "unknown_detected_rate": round(unknown_n / n_unknown_gt, 4) if n_unknown_gt else None,
        "unknown_detection_miss_rate": (round((n_unknown_gt - unknown_n) / n_unknown_gt, 4)
                                        if n_unknown_gt else None),
        "undetected_unknown_count": (int(n_unknown_gt - unknown_n)
                                     if n_unknown_gt else None),
        "referred_boxes": known_rejected + unknown_rejected,
        "referral_rate": (round((known_rejected + unknown_rejected) / total_boxes, 4)
                          if total_boxes else None),
        # 只看已知类框的转人工率：分母不含"必然被拒识"的未知类框，
        # 反映系统对正常输入的实际可用性，避免被 unknown 池规模稀释或放大。
        "referral_rate_known": (round(known_rejected / known_n, 4) if known_n else None),
        "expected_cost": round(expected_cost(unknown_mis, known_rejected + unknown_rejected,
                                             cost_mis, cost_ref), 2),
    }


def best_cost_threshold(known_items: list[dict], unknown_items: list[dict],
                        n_unknown_gt: int, scorer: str, cost_mis: float, cost_ref: float,
                        n_candidates: int = 100) -> tuple[float, float, dict]:
    """在已知+未知检测框上扫 100 个候选阈值，取期望代价最小者。

    **仅用于代价敏感分析（RQ5）**；主结果必须用 known/val 上的 τ_calib，
    否则等于在测试集上调阈值。
    """
    scores = [it["scores"].get(scorer) for it in known_items + unknown_items]
    scores = [float(s) for s in scores if s is not None and not math.isnan(float(s))]
    if not scores:
        return float("nan"), float("nan"), {}
    # 拒识条件是 score > τ，因此网格必须外扩到 [min-ε, max+ε]：
    # 否则 τ 取不到 min 以下，"分数恰好等于最小值"的未知框永远无法拒识，
    # 代价比扫描会出现各比例 τ 完全相同、转人工率不随代价变化。
    lo = float(min(scores)) - 1e-6
    hi = float(max(scores)) + 1e-6
    grid = np.linspace(lo, hi, max(2, int(n_candidates)))
    best = (float("nan"), float("inf"), {})
    for tau in grid:
        detail = evaluate_at_threshold(known_items, unknown_items, n_unknown_gt, scorer,
                                       float(tau), cost_mis, cost_ref)
        cost = detail["expected_cost"]
        if cost < best[1]:
            best = (float(tau), float(cost), detail)
    return best[0], best[1], best[2]


def scan_cost_ratios(known_items: list[dict], unknown_items: list[dict],
                     n_unknown_gt: int, scorer: str, ratios,
                     n_images: int | None = None, n_candidates: int = 100
                     ) -> list[dict]:
    """对每个 C_mis:C_ref 比例复用 best_cost_threshold，返回逐比例的最优工作点。

    C_ref 固定为 1，比例即 C_mis；预算按**图像数**归一（期望代价 / 图像总数），
    使不同规模的验证集可横向比较。比例非正数直接跳过。
    """
    rows: list[dict] = []
    for ratio in ratios:
        ratio = float(ratio)
        if not ratio > 0:
            continue
        tau, cost, detail = best_cost_threshold(
            known_items, unknown_items, n_unknown_gt, scorer, ratio, 1.0, n_candidates)
        rows.append({
            "cost_ratio": ratio,
            "tau": _round_or_none(tau),
            "unknown_recall": detail.get("unknown_recall"),
            "misdiagnosis_rate": detail.get("misdiagnosis_rate"),
            "unknown_detection_miss_rate": detail.get("unknown_detection_miss_rate"),
            "referral_rate": detail.get("referral_rate"),
            "referral_rate_known": detail.get("referral_rate_known"),
            "expected_cost": _round_or_none(cost),
            "expected_cost_per_image": (round(float(cost) / n_images, 6)
                                        if n_images and cost == cost else None),
        })
    return rows


def scorer_summary(scorer: str, calib_items: list[dict], eval_items: list[dict],
                   unknown_items: list[dict], n_unknown_gt: int,
                   args: argparse.Namespace) -> dict:
    """单个打分器的可分性 + 拒识指标。

    协议分离时：τ_calib 只用 calib 集标定，AUROC/AUPR/FPR@95TPR 与拒识后指标
    全部在 eval 集上计算；calib 与 eval 为同一批时即旧行为。
    """
    # 指标函数口径是"分数越大越像已知"，故这里取未知度的相反数；
    # 阈值（拒识）仍用原始未知度，二者不可混用。
    calib_u = [it["scores"][scorer] for it in calib_items if scorer in it["scores"]]
    eval_u = [it["scores"][scorer] for it in eval_items if scorer in it["scores"]]
    unknown_u = [it["scores"][scorer] for it in unknown_items if scorer in it["scores"]]
    known_scores = [-v for v in eval_u]
    unknown_scores = [-v for v in unknown_u]
    row = {
        "n_known": len(known_scores),
        "n_unknown": len(unknown_scores),
        "auroc": _round_or_none(auroc(known_scores, unknown_scores)),
        "auprc": _round_or_none(auprc(known_scores, unknown_scores)),
        "fpr_at_95tpr": _round_or_none(fpr_at_tpr(known_scores, unknown_scores, 0.95)),
        "n_calib": len(calib_u),
        "tau_calib": None,
        "calib": None,
        "tau_cost": None,
        "cost": None,
        "cost_optimal": None,
    }
    if calib_u:
        tau = threshold_at_fpr(calib_u, args.calib_ratio)
        row["tau_calib"] = round(float(tau), 6)
        row["calib"] = evaluate_at_threshold(eval_items, unknown_items, n_unknown_gt,
                                             scorer, tau, args.cost_mis, args.cost_ref)
    if eval_u or unknown_u:
        tau_cost, cost, detail = best_cost_threshold(
            eval_items, unknown_items, n_unknown_gt, scorer,
            args.cost_mis, args.cost_ref)
        row["tau_cost"] = _round_or_none(tau_cost)
        row["cost"] = _round_or_none(cost)
        row["cost_optimal"] = detail
    return row


def _round_or_none(value) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else round(f, 4)


# ============================================================
# 打分器两两 McNemar 检验（配对单位：检测框）
# ============================================================
def mcnemar_pair(b: int, c: int) -> dict:
    """连续性校正 McNemar：χ² = (|b−c|−1)²/(b+c)，p = erfc(sqrt(χ²/2))。

    b = α 判定正确而 β 错，c = α 错而 β 正确；两者都为 0 时 p=1。
    不引入 scipy，与 stats_eval.mcnemar_test 的口径一致。
    """
    discordant = int(b) + int(c)
    if discordant == 0:
        chi2, p = 0.0, 1.0
    else:
        chi2 = (abs(int(b) - int(c)) - 1) ** 2 / discordant
        p = math.erfc(math.sqrt(chi2 / 2.0))
    return {"chi2": round(float(chi2), 4), "p_raw": round(float(p), 6)}


def scorer_correctness(known_items: list[dict], unknown_items: list[dict],
                       scorer: str, tau: float) -> dict[tuple[str, int], bool]:
    """每个已检出框在该打分器 τ 下是否"判定正确"。

    已知框：分数 ≤ τ（未被拒识）为正确；未知框：分数 > τ（被拒识）为正确。
    缺少该打分器分数（如 fusion 未覆盖该框）的框不进入返回字典。
    """
    correct: dict[tuple[str, int], bool] = {}
    for idx, item in enumerate(known_items):
        value = item["scores"].get(scorer)
        if value is None or value != value:   # NaN 视为缺失
            continue
        correct[("known", idx)] = bool(value <= tau)
    for idx, item in enumerate(unknown_items):
        value = item["scores"].get(scorer)
        if value is None or value != value:
            continue
        correct[("unknown", idx)] = bool(value > tau)
    return correct


def scorer_mcnemar(known_items: list[dict], unknown_items: list[dict],
                   rejection: dict, scorers) -> list[dict]:
    """对任意两个打分器做配对 McNemar（各自用 τ_calib），并做 Holm 校正。

    配对单位是检测框；只保留两个打分器都有分数的框（交集），
    因此不同打分器对的样本量可能不同。返回列表写入 metrics.json 的
    scorer_mcnemar 字段。
    """
    usable = [s for s in scorers
              if (rejection.get(s) or {}).get("tau_calib") is not None]
    correctness = {
        s: scorer_correctness(known_items, unknown_items, s,
                              float(rejection[s]["tau_calib"]))
        for s in usable
    }
    pairs: list[dict] = []
    for i in range(len(usable)):
        for j in range(i + 1, len(usable)):
            a, b_scorer = usable[i], usable[j]
            shared = sorted(set(correctness[a]) & set(correctness[b_scorer]))
            n_shared = len(shared)
            n_b = sum(1 for key in shared
                      if correctness[a][key] and not correctness[b_scorer][key])
            n_c = sum(1 for key in shared
                      if not correctness[a][key] and correctness[b_scorer][key])
            stats = mcnemar_pair(n_b, n_c)
            pairs.append({
                "scorer_a": a,
                "scorer_b": b_scorer,
                "n_boxes": n_shared,
                "b": int(n_b),
                "c": int(n_c),
                "chi2": stats["chi2"],
                "p_raw": stats["p_raw"],
                "p_holm": None,
                "significant": False,
            })
    adjusted = holm_bonferroni([p["p_raw"] for p in pairs])
    for pair, p_adj in zip(pairs, adjusted):
        pair["p_holm"] = round(float(p_adj), 6)
        pair["significant"] = bool(p_adj < 0.05)
    return pairs


# ============================================================
# 输出
# ============================================================
def write_scores_csv(path: Path, items: list[dict], scorer: str,
                     tau_calib: float, tau_cost: float) -> None:
    fields = ["source", "image", "class", "gt_class", "conf", "anchor_iou",
              *SCORERS, "rejected_calib", "rejected_cost"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in items:
            row = {
                "source": item["source"],
                "image": Path(item["image"]).name,
                "class": item["cls"],
                "gt_class": item["gt_cls"],
                "conf": round(item["conf"], 6),
                "anchor_iou": (round(item["anchor_iou"], 4)
                               if not math.isnan(item["anchor_iou"]) else ""),
                "rejected_calib": int(item["scores"].get(scorer, -1.0) > tau_calib)
                if tau_calib == tau_calib else "",
                "rejected_cost": int(item["scores"].get(scorer, -1.0) > tau_cost)
                if tau_cost == tau_cost else "",
            }
            for key in SCORERS:
                value = item["scores"].get(key)
                row[key] = round(value, 6) if value is not None else ""
            writer.writerow(row)


def plot_risk_coverage(path: Path, known_items: list[dict], unknown_items: list[dict],
                       n_unknown_gt: int, scorer: str, tau_calib: float,
                       tau_cost: float, args: argparse.Namespace) -> None:
    """风险-覆盖率曲线：横轴转人工率，纵轴误诊率；右图期望代价随 τ 变化。"""
    scores = [it["scores"][scorer] for it in known_items + unknown_items
              if scorer in it["scores"]]
    if not scores:
        return
    lo, hi = min(scores), max(scores)
    span = (hi - lo) or 1.0

    def norm(value: float) -> float:
        return (value - lo) / span

    grid = np.linspace(0.0, 1.0, 101)
    referral, mis, costs = [], [], []
    for t in grid:
        tau = lo + t * span
        detail = evaluate_at_threshold(known_items, unknown_items, n_unknown_gt,
                                       scorer, tau, args.cost_mis, args.cost_ref)
        referral.append(detail["referral_rate"] or 0.0)
        mis.append(detail["misdiagnosis_rate"] or 0.0)
        costs.append(detail["expected_cost"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
    axes[0].plot(referral, mis, color="#1f77b4", lw=2)
    axes[0].set_xlabel("转人工率（Referred / 全部检测框）")
    axes[0].set_ylabel("误诊率（未知框仍判为已知病 / 未知 GT 框）")
    axes[0].set_title(f"风险-覆盖率曲线（{scorer}）")
    axes[0].grid(alpha=0.3)
    for tau, label, color in ((tau_calib, "calib τ", "#d62728"),
                              (tau_cost, "cost-opt τ", "#2ca02c")):
        if tau == tau:  # 跳过 NaN
            detail = evaluate_at_threshold(known_items, unknown_items, n_unknown_gt,
                                           scorer, tau, args.cost_mis, args.cost_ref)
            axes[0].scatter([detail["referral_rate"] or 0.0], [detail["misdiagnosis_rate"] or 0.0],
                            color=color, zorder=5,
                            label=f"{label}={norm(tau):.3f}（归一化）")
    axes[0].legend(fontsize=8)

    axes[1].plot(grid, costs, color="#ff7f0e", lw=2)
    axes[1].set_xlabel("τ（分数 min-max 归一化到 0~1）")
    axes[1].set_ylabel("期望代价 C_mis·误诊 + C_ref·复核")
    axes[1].set_title(f"期望代价随阈值变化（C_mis={args.cost_mis:g}，C_ref={args.cost_ref:g}）")
    axes[1].grid(alpha=0.3)
    for tau, label, color in ((tau_calib, "calib τ", "#d62728"),
                              (tau_cost, "cost-opt τ", "#2ca02c")):
        if tau == tau:
            detail = evaluate_at_threshold(known_items, unknown_items, n_unknown_gt,
                                           scorer, tau, args.cost_mis, args.cost_ref)
            axes[1].axvline(norm(tau), color=color, ls="--", lw=1)
            axes[1].scatter([norm(tau)], [detail["expected_cost"]], color=color, zorder=5,
                            label=f"{label}={norm(tau):.3f}")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_cost_ratio_csv(path: Path, rows: list[dict]) -> None:
    """代价比扫描结果落盘（与 metrics.json 的 cost_ratio_sweep.rows 同源）。"""
    fields = ["cost_ratio", "tau", "unknown_recall", "misdiagnosis_rate",
              "unknown_detection_miss_rate", "referral_rate", "referral_rate_known",
              "expected_cost", "expected_cost_per_image"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if row.get(key) is None else row.get(key))
                             for key in fields})


def plot_decision_curve(path: Path, rows: list[dict], recommend_ratio: float,
                        scorer: str) -> None:
    """决策曲线：上=代价比（对数横轴）vs 每图归一化期望代价，下=代价比 vs 转人工率。"""
    valid = [row for row in rows if row.get("expected_cost_per_image") is not None]
    if not valid:
        return
    ratios = [row["cost_ratio"] for row in valid]
    costs = [row["expected_cost_per_image"] for row in valid]
    referral = [row.get("referral_rate") or 0.0 for row in valid]

    fig, axes = plt.subplots(2, 1, figsize=(6.6, 6.6), dpi=150, sharex=True)
    axes[0].plot(ratios, costs, marker="o", color="#1f77b4", lw=2)
    axes[0].set_ylabel("期望代价 / 图像数")
    axes[0].set_title(f"代价比决策曲线（{scorer}，C_ref=1）")
    axes[0].grid(alpha=0.3, which="both")

    axes[1].plot(ratios, referral, marker="o", color="#ff7f0e", lw=2)
    axes[1].set_xlabel("代价比 C_mis : C_ref（对数轴）")
    axes[1].set_ylabel("转人工率（Referred / 全部检测框）")
    axes[1].set_ylim(0.0, max(0.1, max(referral) * 1.15))
    axes[1].grid(alpha=0.3, which="both")

    for ax in axes:
        ax.set_xscale("log")
        ax.axvline(float(recommend_ratio), color="#d62728", ls="--", lw=1.2,
                   label=f"推荐代价比 {recommend_ratio:g}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_markdown(path: Path, report: dict) -> None:
    r = report
    data = r["data"]
    lines = [
        "# 开放集拒识评估报告",
        "",
        f"- 模型：`{r['model']}`",
        f"- 划分目录：`{r['split_dir']}`",
        f"- 已知类别（{r['n_known_classes']}）：{'、'.join(r['known_classes'])}",
        f"- 推理设置：imgsz={r['imgsz']}，conf={r['conf']}，IoU≥{r['iou']}，"
        f"device={r['device']}",
        f"- 阈值约束：已知误拒率 {r['calib_ratio']:.1%} ｜ "
        f"代价 C_mis={r['cost_mis']:g}，C_ref={r['cost_ref']:g}",
        f"- 生成时间：{r['generated_at']}",
        "",
        "## 1. 数据",
        "",
        f"- known/val：{data['known_val_images']} 张图；阈值校准集 calib "
        f"{data.get('calib_boxes', 0)} 个已知框，指标评估集 eval {data['known_boxes']} 个已知框",
        f"- unknown/val：{data['unknown_val_images']} 张图，未知 GT 框 {data['unknown_gt_boxes']} 个，"
        f"其中被检测出 {data['unknown_detected_boxes']} 个",
        f"- 评估协议：calib {r['protocol']['calib_images']} 图 / "
        f"eval {r['protocol']['eval_images']} 图 / unknown {r['protocol']['unknown_images']} 图"
        f"（calib 来源：{r['protocol']['calib_source']}）",
        "",
    ]
    if r["scorer_unavailable"]:
        lines += ["## 2. 打分器降级说明", ""]
        for name, reason in r["scorer_unavailable"].items():
            lines.append(f"- `{name}` 不可用：{reason}")
        lines += ["", "> 其余可用打分器照常评估；上述不可用项在表格中以 — 表示。", ""]
    else:
        lines += ["## 2. 打分器可用性", "", "全部打分器均可用。", ""]

    rq1 = r["rq1"]
    lines += [
        "## 3. RQ1 闭集模型遇到未知病害的行为",
        "",
        "| 指标 | 数值 |",
        "| --- | ---: |",
        f"| 闭集误诊率（未知 GT 被任一类别检出 / 未知 GT） | "
        f"{_fmt(rq1['closed_set_misdiagnosis_rate'], pct=True)} |",
        f"| 未知框平均置信度 | {_fmt(rq1['unknown_mean_conf'])} |",
        f"| 已知框平均置信度 | {_fmt(rq1['known_mean_conf'])} |",
        "",
        "表注：误诊率按未知 GT 框计（未检出的未知框不计入误诊，"
        "未检出率 undetected_rate 见 metrics.json 的 rejection 字段）。",
        "",
        "## 4. RQ2 打分器可分性（与阈值无关）",
        "",
        "| 打分器 | N(known) | N(unknown) | AUROC | AUPR | FPR@95TPR |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in r["rq2"].items():
        lines.append(
            f"| {name} | {row['n_known']} | {row['n_unknown']} | {_fmt(row['auroc'])} | "
            f"{_fmt(row['auprc'])} | {_fmt(row['fpr_at_95tpr'])} |")
    lines += [
        "",
        "表注：三个指标均按「分数越大越像已知」计算；AUROC=P(已知分数 > 未知分数)，"
        "AUPR 以未知为正类（低分排前），FPR@95TPR 为未知检出率固定 95% 时已知类被误拒的比例。",
        "",
        "## 5. 拒识后指标（主结果用 calib τ）",
        "",
        "| 打分器 | τ_calib | 已知误拒率 | 未知召回 | 误诊率 | 未知漏检率 | 转人工率(全部框) | 转人工率(已知框) | 期望代价 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in r["rejection"].items():
        calib = row.get("calib") or {}
        lines.append(
            f"| {name} | {_fmt(row['tau_calib'])} | "
            f"{_fmt(calib.get('known_false_rejection_rate'), pct=True)} | "
            f"{_fmt(calib.get('unknown_recall'), pct=True)} | "
            f"{_fmt(calib.get('misdiagnosis_rate'), pct=True)} | "
            f"{_fmt(calib.get('unknown_detection_miss_rate'), pct=True)} | "
            f"{_fmt(calib.get('referral_rate'), pct=True)} | "
            f"{_fmt(calib.get('referral_rate_known'), pct=True)} | "
            f"{_fmt(calib.get('expected_cost'))} |")
    lines += [
        "",
        "## 6. 代价最优阈值（仅分析，不作为主结果）",
        "",
        "| 打分器 | τ_cost | 已知误拒率 | 未知召回 | 误诊率 | 未知漏检率 | 转人工率(全部框) | 转人工率(已知框) | 期望代价 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in r["rejection"].items():
        opt = row.get("cost_optimal") or {}
        lines.append(
            f"| {name} | {_fmt(row['tau_cost'])} | "
            f"{_fmt(opt.get('known_false_rejection_rate'), pct=True)} | "
            f"{_fmt(opt.get('unknown_recall'), pct=True)} | "
            f"{_fmt(opt.get('misdiagnosis_rate'), pct=True)} | "
            f"{_fmt(opt.get('unknown_detection_miss_rate'), pct=True)} | "
            f"{_fmt(opt.get('referral_rate'), pct=True)} | "
            f"{_fmt(opt.get('referral_rate_known'), pct=True)} | "
            f"{_fmt(opt.get('expected_cost'))} |")
    lines += [
        "",
        "> 转人工率(全部框) 的分母包含未知类框，未知类必然全部被拒识，因此该值随 unknown 池"
        "规模上升；转人工率(已知框) 只统计已知类框，反映系统在正常输入上的可用性，"
        "论文讨论应以它为准，两个口径都要报告。",
        "",
        "> 三值恒等式：误诊率（未知框仍判为已知）+ 未知漏检率（未知 GT 完全未被检出）+ "
        "未知召回率（未知框被拒识）= 1，三者分母都是未知 GT 总数。"
        "**误诊率 0 不等于安全**：完全未检出的未知病斑既不报警也不转人工，"
        "属于静默失败，必须与未知漏检率一起报告。",
        "",
        "> ⚠ τ_cost 在已知+未知验证数据上扫描得到，仅用于 RQ5 代价敏感性分析；"
        "论文主结果必须报告 calib τ（阈值只在已知类验证集上按固定误拒率标定）。",
        "",
    ]

    sp = r.get("selective_prediction") or {}
    sp_scorers = sp.get("scorers") or {}
    lines += [
        "## 7. 选择性预测（框级，与阈值无关）",
        "",
        "| 打分器 | N(框) | AURC | E-AURC | coverage@5% | coverage@10% | N(图) | AURC(图级) | E-AURC(图级) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in sp_scorers.items():
        lines.append(
            f"| {name} | {row['n_known'] + row['n_unknown']} | {_fmt(row.get('aurc'))} | "
            f"{_fmt(row.get('e_aurc'))} | "
            f"{_fmt(row.get('coverage_at_5pct'), pct=True)} | "
            f"{_fmt(row.get('coverage_at_10pct'), pct=True)} | "
            f"{row.get('n_images') or '—'} | {_fmt(row.get('aurc_image'))} | "
            f"{_fmt(row.get('e_aurc_image'))} |")
    lines += [
        "",
        "表注：AURC 按「分数越大越像已知」计算——未知度打分器已先取负，覆盖率 0→1 时"
        "逐个覆盖并累计错误率后做梯形积分。**标准 AURC 在覆盖率到 1 时必含错误，"
        "完美分离也不为 0（其值约等于未知占比）**；E-AURC 是相对完美排序基线（错误全排"
        "最后）的超出量，完美分离才为 0。两者必须同时报告。coverage@r 表示错误率不超过"
        " r 时的最大覆盖率。",
        "",
        "图级口径：同一张图取最可疑框（未知度最大）代表整图，图内只要有一个未知框未被"
        "拒识就记该图错误；只有最可疑框低于 τ、图内全部框都被保留时该图才算被覆盖。",
        "",
        "> 口径说明：现有匹配对已知框要求**同类且 IoU ≥ 0.5**，因此已知侧的类别错误"
        "（未匹配上的 FP）不会进入这个选择集；AURC 衡量的是「保留已知框 vs 拒识未知框」"
        "的权衡，这是已知简化，论文引用该指标时必须一并说明。",
        "",
    ]

    sweep = r.get("cost_ratio_sweep") or {}
    sweep_rows = sweep.get("rows") or []
    rec_ratio = sweep.get("recommend_ratio")
    lines += [
        f"## 8. 代价比扫描完整表（C_ref 固定为 1，打分器 {sweep.get('scorer', '—')}）",
        "",
        "| 代价比 | τ | 未知召回 | 误诊率 | 未知漏检率 | 转人工率(全部框) | 转人工率(已知框) | 期望代价 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sweep_rows:
        is_recommend = (rec_ratio is not None
                        and abs(row["cost_ratio"] - float(rec_ratio)) < 1e-9)
        cells = [
            f"{row['cost_ratio']:g} : 1" + ("（推荐工作点）" if is_recommend else ""),
            _fmt(row.get("tau")),
            _fmt(row.get("unknown_recall"), pct=True),
            _fmt(row.get("misdiagnosis_rate"), pct=True),
            _fmt(row.get("unknown_detection_miss_rate"), pct=True),
            _fmt(row.get("referral_rate"), pct=True),
            _fmt(row.get("referral_rate_known"), pct=True),
            _fmt(row.get("expected_cost")),
        ]
        if is_recommend:   # 推荐代价比整行加粗，便于排版后一眼定位
            cells = [f"**{cell}**" for cell in cells]
        lines.append("| " + " | ".join(cells) + " |")
    rec = sweep.get("recommend") or {}
    if rec:
        lines += [
            "",
            f"推荐工作点（代价比 {rec['cost_ratio']:g} : 1，τ={_fmt(rec.get('tau'))}）："
            f"未知召回 {_fmt(rec.get('unknown_recall'), pct=True)}，"
            f"误诊率 {_fmt(rec.get('misdiagnosis_rate'), pct=True)}，"
            f"未知漏检率 {_fmt(rec.get('unknown_detection_miss_rate'), pct=True)}，"
            f"转人工率 {_fmt(rec.get('referral_rate'), pct=True)}，"
            f"期望代价/图 {_fmt(rec.get('expected_cost_per_image'))}。",
        ]
    lines += [
        "",
        "表注：粗体行即 `--recommend-ratio` 对应的推荐工作点。"
        "代价比越大越保守（分数可分时 τ 下移、转人工率上升；"
        "若未知框与已知框分数不可分则可能保持不变）；"
        "τ 仍在已知+未知数据上扫描得到，仅用于代价敏感性分析。",
        "",
    ]

    km = r["known_map"]
    lines += [
        "## 9. 拒识前的已知类检测精度（由已有预测重算）",
        "",
        f"- 已知类 mAP@0.5：{_fmt(km['map50'])} ｜ mAP@0.5:0.95：{_fmt(km['map50_95'])}",
        "",
    ]
    if km.get("per_class"):
        lines += ["| 类别 | mAP@0.5:0.95 | GT 框数 |", "| --- | ---: | ---: |"]
        for name, value in km["per_class"].items():
            lines.append(f"| {name} | {_fmt(value)} | {km['n_gt'].get(name, 0)} |")
        lines.append("")
    if r.get("anchor_iou_median") == r.get("anchor_iou_median"):
        lines += [f"- 检测框与命中 anchor 的 IoU 中位数：{r['anchor_iou_median']:.3f}"
                  "（用于自检特征/概率提取位置是否可靠）", ""]

    mcnemar_pairs = r.get("scorer_mcnemar") or []
    lines += [
        "## 10. 打分器两两 McNemar 配对检验",
        "",
        "判定单位是**检测框**：已知框未被拒识、或未知框被拒识，记为该打分器判定正确；"
        "各打分器均使用自己的 τ_calib。",
        "",
        "| 打分器 A | 打分器 B | 配对框数 | b（A 对 B 错） | c（A 错 B 对） | χ² | 原始 p | Holm 校正 p | α=0.05 显著 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for pair in mcnemar_pairs:
        lines.append(
            f"| {pair['scorer_a']} | {pair['scorer_b']} | {pair.get('n_boxes', '—')} | "
            f"{pair['b']} | {pair['c']} | {_fmt(pair.get('chi2'))} | "
            f"{_fmt(pair.get('p_raw'))} | {_fmt(pair.get('p_holm'))} | "
            f"{'是' if pair.get('significant') else '否'} |")
    if mcnemar_pairs:
        lines += [
            "",
            "表注：χ² 已做连续性校正，df=1，p 由 `math.erfc` 解析计算（不依赖 scipy）；"
            "Holm-Bonferroni 控制族错误率 FWER ≤ 0.05，论文正文应报告校正后 p。",
            "",
            "> 口径限制：配对只使用**两个打分器都有分数的已检出框**（交集），"
            "缺少某个打分器分数的框（如 fusion 未覆盖的框）不参与该对检验；"
            "完全未被检出的未知 GT 不在配对单位内，其影响由未知漏检率单独报告。",
            "",
        ]

    lines += ["## 11. 结论", "", f"> {r['conclusion']}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _fmt(value, pct: bool = False) -> str:
    if value is None:
        return "—"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(f):
        return "—"
    return f"{f * 100:.2f}%" if pct else f"{f:.4f}"


def build_conclusion(report: dict) -> str:
    rq2 = report["rq2"]
    rejection = report["rejection"]
    candidates = {k: v["auroc"] for k, v in rq2.items() if v.get("auroc") is not None}
    if not candidates:
        return "没有可用的 AUROC（可能已知或未知检测框为空），请检查 --conf 与 split 目录。"
    best = max(candidates, key=candidates.get)
    calib = (rejection.get(best) or {}).get("calib") or {}
    return (f"AUROC 最高的打分器为 `{best}`（AUROC={candidates[best]:.4f}）；"
            f"在 calib τ 下未知召回 {_fmt(calib.get('unknown_recall'), pct=True)}、"
            f"误诊率 {_fmt(calib.get('misdiagnosis_rate'), pct=True)}、"
            f"转人工率 {_fmt(calib.get('referral_rate'), pct=True)}、"
            f"期望代价 {_fmt(calib.get('expected_cost'))}。"
            "结论解读需结合多组划分与多 seed，避免单组偶然性。")


# ============================================================
# 主流程
# ============================================================
def _load_pair(split_dir: Path) -> dict:
    known_yaml = split_dir / "data_known.yaml"
    unknown_yaml = split_dir / "data_unknown.yaml"
    k_cfg, k_names, k_path = load_data_yaml(known_yaml)
    u_cfg, u_names, u_path = load_data_yaml(unknown_yaml)
    k_images, k_labels, _ = resolve_split(k_cfg, k_path, "val")
    u_images, u_labels, _ = resolve_split(u_cfg, u_path, "val")
    return {
        "known_names": k_names,
        "known_images": k_images,
        "known_labels": k_labels,
        "unknown_images": u_images,
        "unknown_labels": u_labels,
        "unknown_names": u_names,
    }


def _path_key(path) -> str:
    """图像路径归一化（绝对路径 + 平台大小写规则），用于 calib / eval 集合比对。"""
    try:
        return os.path.normcase(str(Path(path).resolve()))
    except OSError:
        return os.path.normcase(str(path))


def read_image_list(path: Path, split_dir: Path) -> tuple[list[str], int]:
    """读取"相对 split 根目录"的图像清单，返回 (归一化路径键列表, 清单内条目数)。"""
    keys: list[str] = []
    total = 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        name = line.strip()
        if not name:
            continue
        total += 1
        p = Path(name)
        keys.append(_path_key(p if p.is_absolute() else split_dir / p))
    return keys, total


def resolve_protocol(split_dir: Path, calib_list: str | None,
                     eval_list: str | None) -> dict | None:
    """决定 calib / eval 协议：显式参数优先，其次自动探测 known/eval_split。

    返回 None 表示沿用旧行为（calib 与 eval 同为 known/val）；
    否则返回 {"calib": set[str], "eval": set[str], "source": "arg"|"auto"}。
    """
    explicit = [bool(calib_list), bool(eval_list)]
    if any(explicit):
        if not all(explicit):
            raise ValueError("--calib-list 与 --eval-list 必须同时提供")
        result = {"source": "arg"}
        pairs = {"calib": Path(str(calib_list)), "eval": Path(str(eval_list))}
    else:
        auto_dir = Path(split_dir) / "known" / "eval_split"
        calib_path, eval_path = auto_dir / "calib.txt", auto_dir / "eval.txt"
        if not (calib_path.is_file() and eval_path.is_file()):
            return None
        result = {"source": "auto"}
        pairs = {"calib": calib_path, "eval": eval_path}

    for name, path in pairs.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name} 清单不存在：{path}")
        keys, total = read_image_list(path, Path(split_dir))
        if not keys:
            raise ValueError(f"{name} 清单为空：{path}")
        result[name] = set(keys)
        result[f"{name}_entries"] = total
        result[f"{name}_missing"] = len([k for k in keys
                                         if not Path(k).is_file()])
    overlap = result["calib"] & result["eval"]
    if overlap:
        raise ValueError(f"calib 与 eval 清单存在 {len(overlap)} 张重叠图像，"
                         "两者必须无交集")
    return result


def protocol_block(protocol: dict | None, known_images: int,
                   unknown_images: int) -> dict:
    """metrics.json 的 protocol 字段：calib / eval / unknown 图数与来源。"""
    if protocol is None:
        return {
            "calib_images": int(known_images),
            "eval_images": int(known_images),
            "unknown_images": int(unknown_images),
            "calib_source": "fallback",
        }
    return {
        "calib_images": len(protocol["calib"]),
        "eval_images": len(protocol["eval"]),
        "unknown_images": int(unknown_images),
        "calib_source": protocol["source"],
    }


def filter_unknown_by_list(data: dict, list_path: Path, split_dir: Path) -> dict:
    """按清单过滤 unknown 图像，用于把未知池拆成 calib / eval 两部分。

    清单行可以是绝对路径，也可以是相对 ``split_dir`` 的路径；为了容忍手工
    编辑，同时按文件名兜底匹配。返回新的 data 字典，不修改入参。
    """
    keys, total = read_image_list(list_path, split_dir)
    if not keys:
        raise ValueError(f"unknown 清单为空：{list_path}")
    wanted = set(keys)
    wanted_names = {Path(key).name for key in keys}
    images, labels = [], []
    for image, label in zip(data["unknown_images"], data["unknown_labels"]):
        if _path_key(image) in wanted or Path(image).name in wanted_names:
            images.append(image)
            labels.append(label)
    if not images:
        raise ValueError(
            f"清单与 unknown 图像没有交集：{list_path}；"
            "请确认清单写的是 unknown/val/images 下的图片")
    result = dict(data)
    result["unknown_images"] = images
    result["unknown_labels"] = labels
    result["unknown_list_entries"] = total
    return result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not 0.0 <= args.calib_ratio <= 1.0:
        print("[错误] --calib-ratio 必须在 0~1 之间")
        return 1
    if not args.recommend_ratio > 0:
        print("[错误] --recommend-ratio 必须为正数")
        return 1
    try:
        cost_ratios = [float(x) for x in re.split(r"[,，]", args.cost_ratios) if x.strip()]
    except ValueError:
        print("[错误] --cost-ratios 需要逗号分隔的正数，如 1,2,5,10")
        return 1
    if not cost_ratios or any(r <= 0 for r in cost_ratios):
        print("[错误] --cost-ratios 需要逗号分隔的正数，如 1,2,5,10")
        return 1
    if not any(abs(r - args.recommend_ratio) < 1e-9 for r in cost_ratios):
        cost_ratios.append(args.recommend_ratio)   # 保证推荐工作点也出现在扫描表里
    cost_ratios = sorted(set(cost_ratios))
    selected = [x.strip().lower() for x in args.scorer.replace("，", ",").split(",") if x.strip()]
    unknown_scorers = [s for s in selected if s not in SCORERS]
    if unknown_scorers:
        print(f"[错误] 未知打分器：{'、'.join(unknown_scorers)}；可选 {', '.join(SCORERS)}")
        return 1
    if not selected:
        print("[错误] --scorer 至少需要一个打分器")
        return 1

    split_dir = Path(args.split_dir)
    if not split_dir.is_dir():
        print(f"[错误] 划分目录不存在：{split_dir}")
        return 1
    try:
        data = _load_pair(split_dir)
    except (FileNotFoundError, ValueError) as e:
        print(f"[错误] 读取划分失败：{e}")
        print("       请确认目录中有 data_known.yaml / data_unknown.yaml，且 val 下有图片。")
        return 1

    if args.unknown_list:
        try:
            data = filter_unknown_by_list(data, Path(args.unknown_list), split_dir)
        except (FileNotFoundError, ValueError) as e:
            print(f"[错误] 读取 unknown 清单失败：{e}")
            return 1
        print(f"[协议] unknown 清单过滤后：{len(data['unknown_images'])} 张"
              f"（清单条目 {data.get('unknown_list_entries', 0)}）")

    known_names = [canon(n) for n in data["known_names"]]
    out_dir = Path(args.out) if args.out else split_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # calib / eval 协议：显式清单优先，其次自动探测 known/eval_split/
    try:
        protocol = resolve_protocol(split_dir, args.calib_list, args.eval_list)
    except (FileNotFoundError, ValueError) as e:
        print(f"[错误] {e}")
        return 1
    protocol_info = protocol_block(protocol, len(data["known_images"]),
                                   len(data["unknown_images"]))
    if protocol is not None:
        print(f"[协议] 阈值校准集（calib）：{protocol['calib_entries']} 图清单，"
              f"指标评估集（eval）：{protocol['eval_entries']} 图清单"
              f"（来源：{'显式参数' if protocol['source'] == 'arg' else '自动探测 eval_split'}）")
        for name in ("calib", "eval"):
            if protocol.get(f"{name}_missing"):
                print(f"[警告] {name} 清单中有 {protocol[f'{name}_missing']} 张图像不存在")
    else:
        print("[协议] 未找到 calib/eval 清单：沿用旧行为，"
              "阈值校准与指标评估都使用 known/val")
    print(f"协议：calib={protocol_info['calib_images']} 图 / "
          f"eval={protocol_info['eval_images']} 图 / "
          f"unknown={protocol_info['unknown_images']} 图")

    try:
        require_weights(args.model, hint="请先完成第 3 步训练，或确认 --model 指向 6 类权重")
        from ultralytics import YOLO

        yolo = YOLO(args.model)
    except Exception as e:  # noqa: BLE001 - 模型加载失败直接给明确原因
        print(f"[错误] 加载模型失败：{e}")
        return 1
    model_names = {int(k): canon(str(v)) for k, v in (yolo.names or {}).items()}
    model_to_known = build_model_to_known(yolo.names or {}, known_names)

    print(f"[信息] 模型：{args.model}")
    print(f"[信息] 已知类别（{len(known_names)}）：{'、'.join(known_names)}")
    print(f"[信息] known/val {len(data['known_images'])} 张 ｜ "
          f"unknown/val {len(data['unknown_images'])} 张")
    print(f"[信息] imgsz={args.imgsz} conf={args.conf} device={args.device} "
          f"calib_ratio={args.calib_ratio} C_mis={args.cost_mis} C_ref={args.cost_ref}")

    # RQ1 口径提醒：若模型本身还认识留出类（例如用 8 类权重评估 S1），
    # 它可以把未知框"正确"预测为留出类，此时的误诊率会被低估；
    # 论文主结果应使用"已去掉该类的 7 类 LOCO 权重"。
    extra = sorted(set(model_names.values()) - set(known_names))
    if extra:
        print(f"[警告] 模型含划分外的类别：{'、'.join(extra)}")
        print("       这些框不会被计为已知类误诊，RQ1 误诊率可能偏低；"
              "论文主结果请使用对应的 LOCO 权重。")

    capture = DetectCapture()
    t0 = time.time()

    # 预热：先跑一张图，让 Ultralytics 建立 predictor 并完成 warmup；
    # 之后对 predictor 内部的模型（setup_model 会 deepcopy）挂 hook，避免
    # 把 warmup 前向误当成真实图片，也避免 hook 挂在未被使用的副本上。
    if data["known_images"]:
        try:
            yolo.predict(source=str(data["known_images"][0]), conf=args.conf,
                         imgsz=args.imgsz, device=_device(args.device), verbose=False)
        except Exception as e:  # noqa: BLE001
            print(f"[错误] 预热推理失败，无法继续：{e}")
            return 1
        backend = getattr(yolo.predictor, "model", None)
        target = getattr(backend, "model", backend)
        if target is not None:
            capture.attach(target)

    capture.reset()
    capture.armed = capture.status == "ok"
    print("[推理] known/val ……")
    try:
        known = infer_known(yolo, data["known_images"], data["known_labels"],
                            known_names, model_to_known, model_names, capture, args)
        capture.reset()
        capture.armed = capture.status == "ok"
        print("[推理] unknown/val ……")
        unknown = infer_unknown(yolo, data["unknown_images"], data["unknown_labels"],
                                model_names, capture, args,
                                n_unknown_classes=len(data["unknown_names"]))
    except Exception as e:  # noqa: BLE001 - 推理失败给出明确原因而不是堆栈
        capture.detach()
        print(f"[错误] 推理失败：{e}")
        return 1
    capture.armed = False
    capture.detach()

    if capture.status == "ok" and capture.n_batches == 0:
        capture.status = "unavailable"
        capture.reason = ("未捕获到任何 Detect 前向输出（可能 hook 未挂在 predictor 实际使用的模型上，"
                          "或 Ultralytics 版本差异）")

    unavailable: dict[str, str] = {}
    if capture.status != "ok":
        unavailable["entropy"] = capture.reason or "Detect hook 不可用"
        unavailable["energy"] = capture.reason or "Detect hook 不可用"
        unavailable["mahalanobis"] = capture.reason or "Detect hook 不可用"
        unavailable["proto"] = capture.reason or "Detect hook 不可用"

    known_items = known["items"]
    unknown_items = unknown["items"]
    if not known_items:
        print("[错误] known/val 没有可用检测框（conf 过高或权重与数据不匹配），无法校准阈值")
        print("       可尝试降低 --conf（如 0.01）后重跑。")
        return 1

    # ---- calib / eval 拆分：先用 calib 拟合，再用 eval 上报 ----
    if protocol is not None:
        calib_items = [it for it in known_items if _path_key(it["image"]) in protocol["calib"]]
        eval_items = [it for it in known_items if _path_key(it["image"]) in protocol["eval"]]
        unassigned = len(known_items) - len(calib_items) - len(eval_items)
        if unassigned:
            print(f"[警告] {unassigned} 个已知框所在图像不在 calib/eval 清单中，已忽略")
        if not calib_items or not eval_items:
            print(f"[错误] calib 或 eval 子集没有可用已知检测框（calib {len(calib_items)}，"
                  f"eval {len(eval_items)}）；请检查清单路径或降低 --conf")
            return 1
        print(f"[信息] 阈值校准集（calib）：{len(calib_items)} 框；"
              f"指标评估集（eval）：{len(eval_items)} 框；unknown：{len(unknown_items)} 框")
    else:
        # 旧行为：校准与上报共用 known/val
        calib_items = eval_items = known_items

    # ---- 特征分布（Mahalanobis / Prototype）：只在 calib 上拟合 ----
    stats, stats_reason = fit_feature_stats(calib_items, len(known_names))
    if stats is None:
        for name in ("mahalanobis", "proto"):
            unavailable.setdefault(name, stats_reason)
    else:
        add_feature_scores(calib_items, stats)
        if eval_items is not calib_items:
            add_feature_scores(eval_items, stats)
        add_feature_scores(unknown_items, stats)

    # ---- SOTA 后处理基线：OpenMax（logits + EVT）与 kNN-OOD（calib 特征近邻）----
    # 两者都只用 calib 已知框拟合，参数不跨集泄漏；kNN 给 calib 自身打分时排除自身。
    openmax, openmax_reason = fit_openmax(calib_items)
    if openmax is None:
        unavailable.setdefault("openmax", openmax_reason)
    else:
        add_openmax_scores(calib_items, openmax)
        if eval_items is not calib_items:
            add_openmax_scores(eval_items, openmax)
        add_openmax_scores(unknown_items, openmax)

    knn, knn_reason = fit_knn(calib_items)
    if knn is None:
        unavailable.setdefault("knn", knn_reason)
    else:
        add_knn_scores(calib_items, knn, leave_self_out=True)
        if eval_items is not calib_items:
            add_knn_scores(eval_items, knn)
        add_knn_scores(unknown_items, knn)

    # ---- 融合分数：权重在 calib + unknown 上拟合 ----
    if all(name not in unavailable for name in FUSION_INPUTS):
        fusion, fusion_reason = fit_fusion(calib_items + unknown_items)
        if fusion is None:
            unavailable["fusion"] = fusion_reason
        else:
            apply_fusion(calib_items, fusion)
            if eval_items is not calib_items:
                apply_fusion(eval_items, fusion)
            apply_fusion(unknown_items, fusion)
    else:
        missing = [n for n in FUSION_INPUTS if n in unavailable]
        unavailable["fusion"] = f"依赖的打分器不可用：{'、'.join(missing)}"

    # 只评估实际可用的打分器
    available = [s for s in selected if s not in unavailable]
    if not available:
        available = ["msp"]
        unavailable.pop("msp", None)
    primary = "fusion" if "fusion" in available else available[0]

    n_unknown_gt = int(unknown["n_gt"])
    rejection: dict[str, dict] = {}
    rq2: dict[str, dict] = {}
    for scorer in available:
        summary = scorer_summary(scorer, calib_items, eval_items, unknown_items,
                                 n_unknown_gt, args)
        rq2[scorer] = {
            "n_known": summary["n_known"],
            "n_unknown": summary["n_unknown"],
            "auroc": summary["auroc"],
            "auprc": summary["auprc"],
            "fpr_at_95tpr": summary["fpr_at_95tpr"],
        }
        rejection[scorer] = {
            "tau_calib": summary["tau_calib"],
            "calib": summary["calib"],
            "tau_cost": summary["tau_cost"],
            "cost": summary["cost"],
            "cost_optimal": summary["cost_optimal"],
        }

    # ---- 打分器两两 McNemar（框级配对，各自 τ_calib）：只在 eval/unknown 上统计 ----
    mcnemar_pairs = scorer_mcnemar(eval_items, unknown_items, rejection, available)

    # ---- 选择性预测（框级 + 图级）：只在 eval 上计算 ----
    selective: dict[str, dict] = {}
    for scorer in available:
        selective[scorer] = selective_metrics(eval_items, unknown_items, scorer)

    # ---- 代价比扫描（C_ref 固定为 1）：只在 eval 上计算 ----
    n_images = protocol_info["eval_images"] + len(data["unknown_images"])
    sweep_rows = scan_cost_ratios(eval_items, unknown_items, n_unknown_gt, primary,
                                  cost_ratios, n_images)
    recommend_row = next((row for row in sweep_rows
                          if abs(row["cost_ratio"] - args.recommend_ratio) < 1e-9), None)
    for row in sweep_rows:
        tag = "（推荐）" if row is recommend_row else ""
        print(f"  [代价比] {row['cost_ratio']:>6g}:1 τ={_fmt(row.get('tau'))} "
              f"误诊率={_fmt(row.get('misdiagnosis_rate'), pct=True)} "
              f"转人工率={_fmt(row.get('referral_rate'), pct=True)} "
              f"代价/图={_fmt(row.get('expected_cost_per_image'))}{tag}")

    eval_records = known["images"]
    if protocol is not None:
        eval_records = [rec for rec in known["images"]
                        if _path_key(rec["image"]) in protocol["eval"]]
    known_map = compute_map50_95(eval_records, known_names)
    anchor_ious = [it["anchor_iou"] for it in known_items + unknown_items
                   if it["anchor_iou"] == it["anchor_iou"]]
    anchor_median = float(np.median(anchor_ious)) if anchor_ious else float("nan")

    rq1 = {
        "closed_set_misdiagnosis_rate": (round(len(unknown_items) / n_unknown_gt, 4)
                                         if n_unknown_gt else None),
        "unknown_mean_conf": (round(float(np.mean([it["conf"] for it in unknown_items])), 4)
                              if unknown_items else None),
        "known_mean_conf": (round(float(np.mean([it["conf"] for it in eval_items])), 4)
                            if eval_items else None),
        "unknown_detected_boxes": len(unknown_items),
        "unknown_gt_boxes": n_unknown_gt,
    }

    if protocol is not None:
        notes = [
            "协议：阈值 τ_calib、Mahalanobis/Prototype 均值协方差、融合权重仅在 known/val 的 "
            "calib 子集上拟合，未知类不参与；",
            "所有上报指标（AUROC/AUPR/FPR@95TPR/AURC/E-AURC/coverage@risk/代价曲线/已知类 mAP）"
            "只在 eval 子集上计算，calib 与 eval 无交集；",
            "τ_cost 在 eval 已知 + 全部 unknown 上扫描，仅用于 RQ5 代价敏感性分析；",
            "融合权重拟合仍使用 unknown 检测框，存在轻度乐观偏差，论文需注明。",
        ]
    else:
        notes = [
            "主结果阈值 τ_calib 只在 known/val 的已知类检测框上按固定误拒率标定，测试/验证集不调参；",
            "τ_cost 在已知+未知验证数据上扫描，仅用于 RQ5 代价敏感性分析；",
            "Mahalanobis/Prototype 的类均值与共享协方差仅在 known/val 上拟合，未知类不参与；",
            "融合权重在同一个 known/val + unknown/val 上拟合，存在轻度乐观偏差，论文需注明。",
        ]

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": str(args.model),
        "split_dir": str(split_dir.resolve()),
        "known_classes": known_names,
        "n_known_classes": len(known_names),
        "model_classes": {str(k): canon(v) for k, v in model_names.items()},
        "class_mapping": {str(k): v for k, v in model_to_known.items()},
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": IOU_MATCH,
        "device": args.device,
        "calib_ratio": args.calib_ratio,
        "cost_mis": args.cost_mis,
        "cost_ref": args.cost_ref,
        "protocol": protocol_info,
        "scorers_requested": selected,
        "scorers_available": available,
        "scorer_unavailable": unavailable,
        "data": {
            "known_val_images": len(data["known_images"]),
            "unknown_val_images": len(data["unknown_images"]),
            "known_boxes": len(eval_items),
            "calib_boxes": len(calib_items),
            "unknown_gt_boxes": n_unknown_gt,
            "unknown_detected_boxes": len(unknown_items),
            "anchor_parse_failures": known["failed_boxes"] + unknown["failed_boxes"],
        },
        "rq1": rq1,
        "rq2": rq2,
        "rejection": rejection,
        "selective_prediction": {
            "scores_direction": "分数越大越像已知（未知度已取负）；覆盖 = 不拒识",
            "scorers": selective,
            "image_level": {
                "implemented": bool(selective),
                "definition": ("同图多个框时取最可疑框（未知度最大）代表整图；"
                               "图内含未知框且未被拒识即记该图错误"),
                "reason": "" if selective else "没有可用的检测框打分结果，无法做图级聚合",
            },
            "notes": [
                "已知框要求同类且 IoU ≥ 0.5，已知侧的类别错误（未匹配 FP）不进入选择集；"
                "AURC 只衡量保留已知框 vs 拒识未知框的权衡，属已知简化。",
                "AURC 为标准定义（覆盖率必到 1，完美分离也不为 0，约等于未知占比）；"
                "E-AURC 为相对完美排序基线的超出量，完美分离为 0。两者需同时报告。",
            ],
        },
        "cost_ratio_sweep": {
            "scorer": primary,
            "cost_ref": 1.0,
            "n_images": n_images,
            "recommend_ratio": args.recommend_ratio,
            "ratios": cost_ratios,
            "rows": sweep_rows,
            "recommend": recommend_row,
        },
        "scorer_mcnemar": mcnemar_pairs,
        "known_map": known_map,
        "anchor_iou_median": anchor_median,
        "primary_scorer": primary,
        "notes": notes,
        "conclusion": "",
    }
    report["conclusion"] = build_conclusion(report)

    # ---- 落盘 ----
    json_path = out_dir / "metrics.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = out_dir / "metrics.md"
    write_markdown(md_path, report)

    primary_row = rejection[primary]
    tau_calib = (primary_row["tau_calib"] if primary_row["tau_calib"] is not None
                 else float("nan"))
    tau_cost = (primary_row["tau_cost"] if primary_row["tau_cost"] is not None
                else float("nan"))
    csv_path = out_dir / "scores.csv"
    write_scores_csv(csv_path, eval_items + unknown_items, primary, tau_calib, tau_cost)

    png_path = out_dir / "risk_coverage.png"
    try:
        plot_risk_coverage(png_path, eval_items, unknown_items, n_unknown_gt,
                           primary, tau_calib, tau_cost, args)
    except Exception as e:  # noqa: BLE001 - 画图失败不应丢掉已有指标
        print(f"[警告] 绘制风险-覆盖率曲线失败：{e}")

    cost_csv_path = out_dir / "cost_ratio.csv"
    write_cost_ratio_csv(cost_csv_path, sweep_rows)
    decision_png = out_dir / "decision_curve.png"
    try:
        plot_decision_curve(decision_png, sweep_rows, args.recommend_ratio, primary)
    except Exception as e:  # noqa: BLE001
        print(f"[警告] 绘制代价比决策曲线失败：{e}")

    elapsed = time.time() - t0
    print(f"\n[完成] 校准已知框 {len(calib_items)}，评估已知框 {len(eval_items)}，"
          f"未知 GT {n_unknown_gt}，检出未知 {len(unknown_items)}，耗时 {elapsed:.0f}s")
    for scorer in available:
        row = rq2[scorer]
        print(f"  {scorer:<12} AUROC={_fmt(row['auroc'])} AUPR={_fmt(row['auprc'])} "
              f"FPR@95TPR={_fmt(row['fpr_at_95tpr'])} "
              f"AURC={_fmt(selective[scorer]['aurc'])} "
              f"E-AURC={_fmt(selective[scorer]['e_aurc'])} "
              f"AURC_img={_fmt(selective[scorer]['aurc_image'])}")
    for name, reason in unavailable.items():
        print(f"  [降级] {name}：{reason}")
    print(f"[输出] {json_path}")
    print(f"[输出] {md_path}")
    print(f"[输出] {csv_path}")
    print(f"[输出] {png_path}")
    print(f"[输出] {cost_csv_path}")
    print(f"[输出] {decision_png}")
    print(f"[结论] {report['conclusion']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
