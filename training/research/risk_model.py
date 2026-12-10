"""代价敏感的开放集风险模型（论文 RQ2 / RQ3 / RQ5 的补齐件）。

现有 ``open_set_eval.py`` 已经有 AUROC / AURC / coverage@risk，但风险部分只有
两个标量 ``C_mis`` / ``C_ref``，且 ``tau_cost`` 是在 eval 集（含未知）上扫描的。
本模块补三件事：

A. 类别相关代价矩阵
   把“未知病被判成 Black rot → 喷杀菌剂”和“被判成 Tea Mosquito bug → 喷杀虫剂”
   区分开。矩阵用 JSON 配置，专家打分可直接落盘，并支持导出/合并。

B. 分布无关的风险控制阈值
   在只含检测框的 ``scores.csv`` 上选 tau，使未知类被接受后的期望误施药代价
   有有限样本上界：``P(risk > alpha) <= delta``。实现 Hoeffding / Bernstein /
   Wilson 三种上界；支持按预测类别做 Mondrian（分组）阈值。

C. 不依赖测试集调参的估计
   - ``tau`` 只在 calib 上选（没有 calib 时显式标记 in-sample）；
   - ``crossfit_crc`` 做 K 折交叉拟合，给出诚实的风险覆盖率；
   - ``bootstrap_ci`` 按图像聚类重采样，避免同图多框被当成独立样本。

口径与 ``open_set_eval.py`` 完全一致：
- ``scores.csv`` 每行是一个已检出的框；
  ``source=known`` 表示 class 与 gt_class 同类的 TP（gt_class 是数字 id），
  ``source=unknown`` 表示 gt_class=-1，class 是模型强行判成的已知类；
- 打分器输出“未知度”，``score > tau`` 判为拒识/转人工；
- 未知 GT 总数从 ``metrics.json`` 的 ``data.unknown_gt_boxes`` 读取。检测器
  完全没框出的未知 GT 计入“静默漏检”，不计入误施药风险（没有施药动作）。

用法（在仓库根目录）::

    python training/research/risk_model.py \
        --scores research_out/eval/S1_s42/scores.csv \
        --metrics research_out/eval/S1_s42/metrics.json \
        --scorer fusion --alpha 0.05 --delta 0.05 \
        --cost-matrix training/research/cost_matrix.example.json \
        --out research_out/risk/S1_s42

输出：
- ``risk_metrics.json`` / ``risk_metrics.md``
- ``risk_coverage.csv`` / ``risk_coverage.png``
- ``cost_ratio.csv`` / ``cost_ratio.png``
- ``dangerous_accepts.csv``（高代价误判样例，便于人工复核）
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

SCORERS = ("msp", "entropy", "energy", "mahalanobis", "proto", "fusion")

# 阈值下探步长：必须比输出精度大，否则 round(6) 会把 0.9-1e-9 又变回 0.9，
# 导致“全拒识”的阈值实际变成“全接受”。1e-5 对 OOD 分数尺度足够小。
_TAU_EPS = 1e-5

# 数据集类别名的多种写法（figshare 原始名 / 划分脚本简化名）统一到同一口径。
_ALIASES = {
    "black rot": "Black rot",
    "black rot of tea": "Black rot",
    "brown blight": "Brown blight",
    "brown blight of tea": "Brown blight",
    "leaf rust": "Leaf rust",
    "leaf rust of tea": "Leaf rust",
    "red spider": "Red Spider",
    "red spider infested tea leaf": "Red Spider",
    "tea mosquito bug": "Tea Mosquito bug",
    "tea mosquito bug infested leaf": "Tea Mosquito bug",
    "white spot": "White spot",
    "white spot of tea": "White spot",
    "healthy": "Healthy",
    "tea leaf": "Healthy",
    "tea leaf healthy": "Healthy",
    "disease": "disease",
}


def canonical_class(name: object) -> str:
    """把类别名归一到项目统一写法；无法识别时保留原字符串（去掉首尾空白）。"""
    text = str(name or "").strip()
    key = " ".join(text.lower().replace("_", " ").replace("-", " ").split())
    return _ALIASES.get(key, text)


def _num(value: object) -> float | None:
    """宽容的浮点解析：空串 / None / NaN / 非数字都返回 None。"""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


# ============================================================
# 数据结构与读取
# ============================================================
@dataclass(frozen=True)
class BoxRecord:
    """一个已检出框。scores 里缺失的打分器用 None 表示。"""

    source: str
    image: str
    pred_class: str
    gt_class: str
    conf: float
    scores: Mapping[str, float | None]

    @property
    def is_unknown(self) -> bool:
        return self.source == "unknown"

    def score(self, scorer: str) -> float | None:
        value = self.scores.get(scorer)
        return value if value is not None and math.isfinite(value) else None


def load_scores(path: str | Path, scorer: str | None = None) -> list[BoxRecord]:
    """读取 ``scores.csv``。

    只做结构解析，不做筛选：缺少指定打分器分数的行会被保留，后续统计时跳过，
    这样同一份 CSV 可以反复换 scorer 分析。
    """
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"scores.csv 不存在：{csv_path}")
    records: list[BoxRecord] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if "source" not in fields or "class" not in fields:
            raise ValueError(f"{csv_path} 缺少 source/class 列，实际列：{fields}")
        available = [s for s in SCORERS if s in fields]
        if scorer and scorer not in available:
            raise ValueError(f"{csv_path} 没有打分器列 '{scorer}'，可用：{available}")
        for row in reader:
            source = str(row.get("source", "")).strip().lower()
            scores = {name: _num(row.get(name)) for name in available}
            if scorer and scores.get(scorer) is None:
                continue
            records.append(BoxRecord(
                source="unknown" if source == "unknown" else "known",
                image=str(row.get("image", "")).strip(),
                pred_class=canonical_class(row.get("class")),
                gt_class=str(row.get("gt_class", "")).strip(),
                conf=_num(row.get("conf")) or 0.0,
                scores=scores,
            ))
    if not records:
        raise ValueError(f"{csv_path} 没有可用记录")
    return records


def load_metrics(path: str | Path | None) -> dict:
    """读取 ``metrics.json`` 中的协议信息（类别、GT 计数）。缺失时返回空字典。"""
    if not path:
        return {}
    metrics_path = Path(path)
    if not metrics_path.is_file():
        return {}
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def metrics_counts(metrics: Mapping) -> dict:
    """从 metrics.json 里抽取分母，字段名兼容 open_set_eval 的多种写法。"""
    data = metrics.get("data") if isinstance(metrics, Mapping) else None
    data = data if isinstance(data, Mapping) else {}
    protocol = metrics.get("protocol") if isinstance(metrics, Mapping) else None
    protocol = protocol if isinstance(protocol, Mapping) else {}

    def pick(*keys: str) -> int | None:
        for key in keys:
            for source in (data, protocol, metrics):
                if isinstance(source, Mapping):
                    value = _num(source.get(key))
                    if value is not None:
                        return int(value)
        return None

    return {
        "known_boxes": pick("known_boxes", "n_known_boxes"),
        "unknown_gt_boxes": pick("unknown_gt_boxes", "n_unknown_gt"),
        "unknown_detected_boxes": pick("unknown_detected_boxes", "n_unknown_detected"),
        "known_images": pick("known_val_images", "n_known_images"),
        "unknown_images": pick("unknown_val_images", "n_unknown_images"),
    }


# ============================================================
# 代价矩阵
# ============================================================
_DEFAULT_COST = {
    "Healthy": {"cost": 1.0, "action": "none", "note": "把未知判成健康：不喷药，但错过防治"},
    "Black rot": {"cost": 4.0, "action": "fungicide", "note": "真菌病害，按杀菌剂处理"},
    "Brown blight": {"cost": 4.0, "action": "fungicide", "note": "真菌病害，按杀菌剂处理"},
    "Leaf rust": {"cost": 4.0, "action": "fungicide", "note": "真菌病害，按杀菌剂处理"},
    "White spot": {"cost": 4.0, "action": "fungicide", "note": "真菌病害，按杀菌剂处理"},
    "Red Spider": {"cost": 5.0, "action": "acaricide", "note": "螨害，误用杀菌剂基本无效"},
    "Tea Mosquito bug": {"cost": 5.0, "action": "insecticide", "note": "虫害，误用杀菌剂会伤天敌"},
    "disease": {"cost": 3.5, "action": "generic", "note": "泛化类别，处置不确定"},
}


@dataclass
class CostModel:
    """类别 -> (处置动作, 相对代价) 的映射。

    代价单位约定为“一次人工复核 = 1”。数值越大表示把该未知样本当成该类
    并按其方案施药的后果越严重。默认值只是可运行的模板，论文必须换成
    植保专家打分并做敏感性分析。
    """

    entries: dict[str, dict]
    review_cost: float = 1.0
    undetected_cost: float = 0.0
    default_cost: float = 3.0
    source: str = "<builtin>"

    @classmethod
    def default(cls) -> "CostModel":
        return cls(entries={k: dict(v) for k, v in _DEFAULT_COST.items()})

    @classmethod
    def load(cls, path: str | Path | None) -> "CostModel":
        if not path:
            return cls.default()
        cost_path = Path(path)
        if not cost_path.is_file():
            raise FileNotFoundError(f"代价矩阵不存在：{cost_path}")
        raw = json.loads(cost_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{cost_path} 顶层必须是 JSON 对象")
        entries_raw = raw.get("classes") or raw.get("actions") or {}
        if not isinstance(entries_raw, dict) or not entries_raw:
            raise ValueError(f"{cost_path} 缺少 classes/actions 字段")
        entries: dict[str, dict] = {}
        for name, value in entries_raw.items():
            key = canonical_class(name)
            if isinstance(value, dict):
                cost = _num(value.get("cost"))
                action = str(value.get("action", "")).strip() or "unknown"
                note = str(value.get("note", "")).strip()
            else:
                cost, action, note = _num(value), "unknown", ""
            entries[key] = {
                "cost": float(cost) if cost is not None else float(raw.get("default_cost", 3.0)),
                "action": action,
                "note": note,
            }
        return cls(
            entries=entries,
            review_cost=float(_num(raw.get("review_cost")) or 1.0),
            undetected_cost=float(_num(raw.get("undetected_cost")) or 0.0),
            default_cost=float(_num(raw.get("default_cost")) or 3.0),
            source=str(cost_path),
        )

    def entry(self, pred_class: str) -> dict:
        return self.entries.get(canonical_class(pred_class), {
            "cost": self.default_cost,
            "action": "unknown",
            "note": "未在代价矩阵中配置，使用默认值",
        })

    def cost(self, pred_class: str) -> float:
        return float(self.entry(pred_class)["cost"])

    def action(self, pred_class: str) -> str:
        return str(self.entry(pred_class)["action"])

    @property
    def max_cost(self) -> float:
        values = [float(v["cost"]) for v in self.entries.values()]
        values.extend([self.default_cost, self.review_cost, 1.0])
        return max(values)

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "source": self.source,
            "review_cost": self.review_cost,
            "undetected_cost": self.undetected_cost,
            "default_cost": self.default_cost,
            "classes": {k: dict(v) for k, v in self.entries.items()},
        }


def load_cost_matrix(path: str | Path | None) -> CostModel:
    return CostModel.load(path)


# ============================================================
# 风险定义
# ============================================================
def _tau_for(tau: float | Mapping[str, float], pred_class: str) -> float:
    """Mondrian 阈值：按预测类别取 tau，未配置则回退到 ``__default__``。"""
    if isinstance(tau, Mapping):
        if pred_class in tau:
            return float(tau[pred_class])
        return float(tau.get("__default__", math.inf))
    return float(tau)


def _is_rejected(record: BoxRecord, tau: float | Mapping[str, float], scorer: str) -> bool:
    score = record.score(scorer)
    if score is None:
        return False  # 缺分数按“未拒识”处理，宁可多算风险，不虚报安全
    return score > _tau_for(tau, record.pred_class)


def misapplication_loss(record: BoxRecord, tau: float | Mapping[str, float],
                        scorer: str, model: CostModel,
                        mode: str = "severity") -> float:
    """单框的风险损失，仅对“未知框被接受”为正。

    - ``severity``：按类别代价归一化到 [0,1]，用于“代价加权的风险保证”；
    - ``binary``：只要有未知被接受就记 1，用于“误施药事件率”的保证
      （alpha=0.05 即“未知接受率不超过 5%”）。
    """
    if not record.is_unknown:
        return 0.0
    if _is_rejected(record, tau, scorer):
        return 0.0
    if mode == "binary":
        return 1.0
    if mode != "severity":
        raise ValueError(f"未知损失口径：{mode}")
    return model.cost(record.pred_class) / model.max_cost


def evaluate_threshold(records: Sequence[BoxRecord],
                       tau: float | Mapping[str, float],
                       scorer: str,
                       model: CostModel,
                       n_unknown_gt: int | None = None,
                       cost_multiplier: float = 1.0) -> dict:
    """在给定 tau 下统计风险、转人工率与期望代价。

    ``cost_multiplier`` 只用于代价比敏感性扫描，默认 1.0。
    """
    known = [r for r in records if not r.is_unknown and r.score(scorer) is not None]
    unknown = [r for r in records if r.is_unknown and r.score(scorer) is not None]

    known_rejected = sum(1 for r in known if _is_rejected(r, tau, scorer))
    unknown_rejected = sum(1 for r in unknown if _is_rejected(r, tau, scorer))
    accepted = [r for r in unknown if not _is_rejected(r, tau, scorer)]
    severity_sum = sum(model.cost(r.pred_class) / model.max_cost for r in accepted)
    raw_cost = sum(model.cost(r.pred_class) * cost_multiplier for r in accepted)
    raw_cost += model.review_cost * (known_rejected + unknown_rejected)

    n_unknown = int(n_unknown_gt) if n_unknown_gt and n_unknown_gt > 0 else len(unknown)
    undetected = max(0, n_unknown - len(unknown))
    raw_cost += model.undetected_cost * undetected

    total_boxes = len(known) + len(unknown)
    dangerous = [r for r in accepted
                 if model.cost(r.pred_class) >= 0.8 * model.max_cost]

    return {
        "tau": (round(float(tau), 6) if not isinstance(tau, Mapping)
                else {k: round(float(v), 6) for k, v in tau.items()}),
        "cost_multiplier": round(float(cost_multiplier), 4),
        "known_boxes": len(known),
        "known_rejected": known_rejected,
        "known_false_rejection_rate": round(known_rejected / len(known), 4) if known else None,
        "known_accept_rate": round(1 - known_rejected / len(known), 4) if known else None,
        "unknown_gt_boxes": n_unknown,
        "unknown_detected_boxes": len(unknown),
        "unknown_rejected": unknown_rejected,
        "unknown_recall": round(unknown_rejected / n_unknown, 4) if n_unknown else None,
        "unknown_accepted": len(accepted),
        "misapplication_rate": round(len(accepted) / n_unknown, 4) if n_unknown else None,
        "risk": round(severity_sum / n_unknown, 6) if n_unknown else None,
        "risk_detected": round(severity_sum / len(unknown), 6) if unknown else None,
        "mean_accepted_severity": round(severity_sum / len(accepted), 6) if accepted else 0.0,
        "dangerous_accepts": len(dangerous),
        "dangerous_accept_rate": round(len(dangerous) / n_unknown, 6) if n_unknown else None,
        "referral_rate": (round((known_rejected + unknown_rejected) / total_boxes, 4)
                          if total_boxes else None),
        "referral_rate_known": (round(known_rejected / len(known), 4) if known else None),
        "expected_cost": round(raw_cost, 4),
        "expected_cost_per_box": round(raw_cost / total_boxes, 6) if total_boxes else None,
        "expected_cost_per_1000_unknown": (round(raw_cost / n_unknown * 1000, 2)
                                           if n_unknown else None),
        "undetected_unknown": undetected,
        "undetected_cost": round(undetected * model.undetected_cost, 4),
    }


# ============================================================
# 风险上界与阈值选择
# ============================================================
def upper_bound(mean: float, n: int, delta: float, kind: str = "hoeffding",
                values: Sequence[float] | None = None) -> float:
    """[0,1] 有界损失的 (1-delta) 单侧置信上界。

    - hoeffding：不依赖方差，最稳但最保守；
    - bernstein：利用经验方差，n 大时更紧；
    - wilson：把“是否有误施药”当伯努利，返回比例上界；
    - empirical：不加上界，仅用于对照（不可用于声称保证）。
    """
    if n <= 0:
        return 1.0
    mean = max(0.0, min(1.0, float(mean)))
    delta = max(1e-12, min(0.5, float(delta)))
    if kind == "empirical":
        return mean
    if kind == "hoeffding":
        return min(1.0, mean + math.sqrt(math.log(1.0 / delta) / (2.0 * n)))
    if kind == "bernstein":
        data = np.asarray(list(values or []), dtype=float)
        if data.size <= 1:
            return min(1.0, mean + math.sqrt(math.log(1.0 / delta) / (2.0 * n)))
        var = float(data.var(ddof=1))
        log_term = math.log(2.0 / delta)
        return min(1.0, mean + math.sqrt(2.0 * var * log_term / n) + 7.0 * log_term / (3.0 * (n - 1)))
    if kind == "wilson":
        k = int(round(mean * n))
        z = 1.6448536269514722 if delta >= 0.05 else 2.3263478740408408
        p = k / n
        denom = 1.0 + z * z / n
        centre = p + z * z / (2.0 * n)
        margin = z * math.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n))
        return min(1.0, (centre + margin) / denom)
    raise ValueError(f"未知上界类型：{kind}")


def select_threshold_crc(records: Sequence[BoxRecord], scorer: str, model: CostModel,
                         alpha: float = 0.05, delta: float = 0.05,
                         bound: str = "hoeffding",
                         mondrian: bool = False,
                         loss_mode: str = "severity") -> dict:
    """在 calib 记录上选满足 ``risk_upper <= alpha`` 的最大 tau。

    为什么取“最大”：tau 越大转人工越少。风险随 tau 单调不减，因此可行域是
    tau 的下区间，取上确界即“在保证风险的前提下尽量少打扰人”。

    ``mondrian=True`` 时按预测类别分组，每组单独选 tau；返回
    ``tau`` 为 ``{类别: tau, "__default__": 全局 tau}``。
    """
    unknown = [r for r in records if r.is_unknown and r.score(scorer) is not None]
    if not unknown:
        raise ValueError(
            "校准集里没有未知类检测框。风险受控阈值必须有未知类校准样本；"
            "请用 --calib-scores 传入含 unknown 的划分，或先用 crossfit_crc 估计。"
        )

    def one_group(pool: Sequence[BoxRecord], default_tau: float | None = None) -> dict:
        scores = sorted({float(r.score(scorer)) for r in pool if r.score(scorer) is not None})
        min_tau = scores[0] - _TAU_EPS
        candidates = [min_tau, *scores]
        best_row: dict | None = None
        for tau in candidates:
            losses = [misapplication_loss(r, tau, scorer, model, loss_mode) for r in pool]
            mean = float(np.mean(losses)) if losses else 0.0
            upper = upper_bound(mean, len(losses), delta, bound, losses)
            if upper <= alpha:
                best_row = {
                    "tau": round(float(tau), 6),
                    "risk": round(mean, 6),
                    "upper": round(float(upper), 6),
                    "n": len(losses),
                    "feasible": True,
                    # 退化为“全部拒识”：数学上满足约束，但没有可用性
                    "degenerate": bool(tau <= min_tau + 1e-12),
                }
            else:
                break  # 损失随 tau 单调不减，后面不可能再满足
        if best_row is None:
            best_row = {"tau": round(min_tau, 6), "risk": 0.0, "upper": 0.0,
                        "n": len(pool), "feasible": False, "degenerate": True}
        if default_tau is not None and best_row["degenerate"]:
            return {**best_row, "tau": round(float(default_tau), 6),
                    "fallback_global": True}
        return best_row

    global_row = one_group(unknown)
    result = {
        "alpha": alpha,
        "delta": delta,
        "bound": bound,
        "loss_mode": loss_mode,
        "n_unknown_calib": len(unknown),
        "global": global_row,
        "tau": global_row["tau"],
        "in_sample": False,
    }
    if mondrian:
        by_class: dict[str, dict] = {}
        for name in sorted({r.pred_class for r in unknown}):
            pool = [r for r in unknown if r.pred_class == name]
            row = one_group(pool, default_tau=global_row["tau"])
            by_class[name] = row
        tau_map = {name: row["tau"] for name, row in by_class.items()}
        tau_map["__default__"] = global_row["tau"]
        result["mondrian"] = by_class
        result["tau"] = tau_map
    return result


def crossfit_crc(records: Sequence[BoxRecord], scorer: str, model: CostModel,
                 alpha: float = 0.05, delta: float = 0.05,
                 bound: str = "hoeffding", folds: int = 5,
                 seed: int = 42, loss_mode: str = "severity") -> dict:
    """K 折交叉拟合：每折用其余折选 tau，在本折评估，汇总风险覆盖率。

    这是在没有独立未知校准集时，对“风险控制是否真的成立”的诚实估计；
    比在全量 eval 上选 tau 再报同一批数据要可信得多。
    """
    unknown = [r for r in records if r.is_unknown and r.score(scorer) is not None]
    if len(unknown) < folds:
        return {"folds": [], "error": "未知样本少于折数，无法交叉拟合"}
    by_image: dict[str, list[BoxRecord]] = defaultdict(list)
    for r in unknown:
        by_image[r.image].append(r)
    images = list(by_image)
    random.Random(seed).shuffle(images)
    assignment = {img: i % folds for i, img in enumerate(images)}

    fold_rows: list[dict] = []
    pooled_loss = 0.0
    pooled_unknown = 0
    for k in range(folds):
        calib = [r for r in records if r.is_unknown
                 and r.score(scorer) is not None
                 and assignment.get(r.image, -1) != k]
        test = [r for r in unknown if assignment.get(r.image, -1) == k]
        if not calib or not test:
            continue
        selected = select_threshold_crc(calib, scorer, model, alpha, delta, bound,
                                        loss_mode=loss_mode)
        tau = float(selected["tau"])
        detail = evaluate_threshold(test, tau, scorer, model, n_unknown_gt=len(test))
        losses = [misapplication_loss(r, tau, scorer, model, loss_mode) for r in test]
        fold_risk = float(np.mean(losses)) if losses else 0.0
        pooled_loss += float(np.sum(losses))
        pooled_unknown += len(test)
        fold_rows.append({
            "fold": k,
            "n_calib": len(calib),
            "n_test": len(test),
            "tau": round(tau, 6),
            "risk": round(fold_risk, 6),
            "misapplication_rate": detail["misapplication_rate"],
            "covered": bool(fold_risk <= alpha),
            "degenerate": bool(selected.get("degenerate")),
        })
    covered = [row["covered"] for row in fold_rows]
    return {
        "folds": fold_rows,
        "n_folds": len(fold_rows),
        "fold_coverage": round(sum(covered) / len(covered), 4) if covered else None,
        "pooled_risk": round(pooled_loss / pooled_unknown, 6) if pooled_unknown else None,
        "loss_mode": loss_mode,
        "alpha": alpha,
        "delta": delta,
        "bound": bound,
        "seed": seed,
    }


# ============================================================
# 代价敏感工作点
# ============================================================
def _cost_at(records: Sequence[BoxRecord], tau: float, scorer: str,
             model: CostModel, multiplier: float) -> float:
    detail = evaluate_threshold(records, tau, scorer, model, cost_multiplier=multiplier)
    return float(detail["expected_cost"])


def best_cost_threshold(records: Sequence[BoxRecord], scorer: str, model: CostModel,
                        multiplier: float = 1.0) -> tuple[float, float]:
    """在给定记录上最小化期望代价的 tau（只应在 calib 上调用）。"""
    pool = [r for r in records if r.score(scorer) is not None]
    scores = sorted({float(r.score(scorer)) for r in pool})
    if not scores:
        return float("nan"), float("inf")
    candidates = [scores[0] - _TAU_EPS, *scores, scores[-1] + _TAU_EPS]
    best_tau, best_cost = candidates[0], float("inf")
    for tau in candidates:
        cost = _cost_at(pool, tau, scorer, model, multiplier)
        if cost < best_cost:
            best_tau, best_cost = tau, cost
    return float(best_tau), float(best_cost)


def cost_ratio_sweep(calib: Sequence[BoxRecord], evaluate: Sequence[BoxRecord],
                     scorer: str, model: CostModel,
                     ratios: Iterable[float], n_unknown_gt: int | None = None) -> list[dict]:
    """代价比扫描：calib 选 tau，eval 报风险（避免测试集调参）。"""
    rows: list[dict] = []
    for ratio in ratios:
        ratio = float(ratio)
        if ratio <= 0:
            continue
        tau, _ = best_cost_threshold(calib, scorer, model, multiplier=ratio)
        detail = evaluate_threshold(evaluate, tau, scorer, model,
                                    n_unknown_gt=n_unknown_gt,
                                    cost_multiplier=ratio)
        rows.append({
            "cost_ratio": ratio,
            "tau": round(tau, 6),
            "unknown_recall": detail["unknown_recall"],
            "misapplication_rate": detail["misapplication_rate"],
            "risk": detail["risk"],
            "referral_rate": detail["referral_rate"],
            "referral_rate_known": detail["referral_rate_known"],
            "expected_cost_per_unknown": detail["expected_cost_per_1000_unknown"],
        })
    return rows


# ============================================================
# 风险-覆盖率与置信区间
# ============================================================
def risk_coverage_curve(records: Sequence[BoxRecord], scorer: str, model: CostModel,
                        n_unknown_gt: int | None = None,
                        max_points: int = 200) -> list[dict]:
    """扫描 tau，返回转人工率-风险-期望代价曲线。

    点太少时可读性差、点太多则文件大；超过 max_points 时按分位抽样。
    """
    pool = [r for r in records if r.score(scorer) is not None]
    scores = sorted({float(r.score(scorer)) for r in pool})
    if not scores:
        return []
    candidates = [scores[0] - _TAU_EPS, *scores, scores[-1] + _TAU_EPS]
    if len(candidates) > max_points:
        idx = np.linspace(0, len(candidates) - 1, max_points).round().astype(int)
        candidates = [candidates[i] for i in dict.fromkeys(idx)]
    rows: list[dict] = []
    for tau in candidates:
        detail = evaluate_threshold(pool, tau, scorer, model, n_unknown_gt=n_unknown_gt)
        rows.append({
            "tau": round(float(tau), 6),
            "referral_rate": detail["referral_rate"],
            "referral_rate_known": detail["referral_rate_known"],
            "misapplication_rate": detail["misapplication_rate"],
            "risk": detail["risk"],
            "expected_cost": detail["expected_cost"],
            "known_accept_rate": detail["known_accept_rate"],
        })
    return rows


def _percentile(values: Sequence[float], q: float) -> float | None:
    clean = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.percentile(clean, q)) if clean else None


def bootstrap_ci(records: Sequence[BoxRecord], tau: float | Mapping[str, float],
                 scorer: str, model: CostModel, n_boot: int = 1000,
                 confidence: float = 0.95, seed: int = 42) -> dict:
    """按图像聚类 bootstrap（同图多框不是独立样本）。"""
    groups: dict[str, list[BoxRecord]] = defaultdict(list)
    for r in records:
        if r.score(scorer) is not None:
            groups[r.image].append(r)
    if not groups:
        return {}
    keys = list(groups)
    rng = random.Random(seed)
    metrics: dict[str, list[float]] = {"risk": [], "misapplication_rate": [],
                                       "referral_rate": [], "known_false_rejection_rate": []}
    for _ in range(max(1, int(n_boot))):
        sample: list[BoxRecord] = []
        for _ in range(len(keys)):
            sample.extend(groups[keys[rng.randrange(len(keys))]])
        detail = evaluate_threshold(sample, tau, scorer, model, n_unknown_gt=None)
        for key in metrics:
            value = detail.get(key)
            if value is not None:
                metrics[key].append(float(value))
    low = (1.0 - confidence) / 2.0 * 100.0
    high = 100.0 - low
    return {
        "n_boot": int(n_boot),
        "n_images": len(keys),
        "confidence": confidence,
        "seed": seed,
        **{f"{key}_ci": [_percentile(vals, low), _percentile(vals, high)]
           for key, vals in metrics.items()},
    }


# ============================================================
# 输出
# ============================================================
def dangerous_examples(records: Sequence[BoxRecord], tau: float | Mapping[str, float],
                       scorer: str, model: CostModel, top: int = 20) -> list[dict]:
    rows = []
    for r in records:
        if not r.is_unknown or _is_rejected(r, tau, scorer):
            continue
        rows.append({
            "image": r.image,
            "pred_class": r.pred_class,
            "pred_action": model.action(r.pred_class),
            "cost": model.cost(r.pred_class),
            "conf": round(r.conf, 4),
            "score": round(float(r.score(scorer)), 6),
        })
    rows.sort(key=lambda x: (x["cost"], x["score"]), reverse=True)
    return rows[:max(0, int(top))]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    names = list(fields or rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in names})


def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot_risk_coverage(path: Path, curve: Sequence[dict], point: dict,
                       alpha: float, scorer: str) -> None:
    if not curve:
        return
    plt = _setup_matplotlib()
    x = [row["referral_rate"] or 0.0 for row in curve]
    y = [row["misapplication_rate"] or 0.0 for row in curve]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), dpi=150)
    axes[0].plot(x, y, color="#1f77b4", lw=2, label=scorer)
    if point.get("referral_rate") is not None and point.get("misapplication_rate") is not None:
        axes[0].scatter([point["referral_rate"]], [point["misapplication_rate"]],
                        color="#d62728", zorder=5, label="selected tau")
    axes[0].set_xlabel("Referral rate (all boxes)")
    axes[0].set_ylabel("Misapplication rate (unknown accepted / unknown GT)")
    axes[0].set_title(f"Risk-coverage ({scorer})")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    cost = [row["expected_cost"] or 0.0 for row in curve]
    axes[1].plot(x, cost, color="#ff7f0e", lw=2)
    axes[1].set_xlabel("Referral rate")
    axes[1].set_ylabel("Expected cost (review=1)")
    axes[1].set_title(f"Expected cost (alpha={alpha})")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_cost_ratio(path: Path, rows: Sequence[dict]) -> None:
    valid = [r for r in rows if r.get("expected_cost_per_unknown") is not None]
    if not valid:
        return
    plt = _setup_matplotlib()
    ratios = [r["cost_ratio"] for r in valid]
    costs = [r["expected_cost_per_unknown"] for r in valid]
    risk = [r["risk"] or 0.0 for r in valid]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150)
    axes[0].plot(ratios, costs, marker="o", color="#d62728")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Misapplication : review cost ratio")
    axes[0].set_ylabel("Expected cost per 1000 unknown")
    axes[0].set_title("Cost-optimal operating point")
    axes[0].grid(alpha=0.3)
    axes[1].plot(ratios, risk, marker="o", color="#1f77b4")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Misapplication : review cost ratio")
    axes[1].set_ylabel("Risk (normalized severity)")
    axes[1].set_title("Risk under cost-sensitive threshold")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def build_markdown(payload: dict) -> str:
    sel = payload["selection"]
    point = payload["operating_point"]
    ci = payload.get("bootstrap", {})
    lines = [
        "# 代价敏感开放集风险评估",
        "",
        f"- 输入：`{payload['input']}`",
        f"- 打分器：`{payload['scorer']}`；代价矩阵：`{payload['cost_matrix']}`",
        f"- 风险约束：alpha={payload['alpha']}，delta={payload['delta']}，"
        f"上界={payload['bound']}，损失口径={payload.get('loss_mode', 'severity')}",
        f"- 校准口径：{payload['calibration']}",
        "",
        "## 1. 工作点",
        "",
        "| 指标 | 值 |",
        "|---|---:|",
        f"| 阈值 tau | {_fmt(point.get('tau'), 6)} |",
        f"| 已知误拒率 | {_fmt(point.get('known_false_rejection_rate'))} |",
        f"| 未知误施药率 | {_fmt(point.get('misapplication_rate'))} |",
        f"| 归一化风险（全部未知 GT） | {_fmt(point.get('risk'), 6)} |",
        f"| 归一化风险（仅已检出） | {_fmt(point.get('risk_detected'), 6)} |",
        f"| 高风险接受数 | {_fmt(point.get('dangerous_accepts'))} |",
        f"| 转人工率（全部框） | {_fmt(point.get('referral_rate'))} |",
        f"| 转人工率（仅已知框） | {_fmt(point.get('referral_rate_known'))} |",
        f"| 每千未知框期望代价 | {_fmt(point.get('expected_cost_per_1000_unknown'))} |",
        f"| 检测器未框出的未知 GT | {_fmt(point.get('undetected_unknown'))} |",
        "",
        "## 2. 风险受控阈值",
        "",
        f"- 校准未知框：{sel.get('n_unknown_calib')}",
        f"- 经验风险：{_fmt(sel.get('global', {}).get('risk'), 6)}",
        f"- 置信上界：{_fmt(sel.get('global', {}).get('upper'), 6)}",
        f"- 是否满足 alpha：{sel.get('global', {}).get('feasible')}",
        f"- 是否退化为全拒识：{sel.get('global', {}).get('degenerate')}",
        "",
    ]
    if ci:
        lines += [
            "## 3. 图像级 Bootstrap 置信区间",
            "",
            f"- 重采样 {ci.get('n_boot')} 次，图像数 {ci.get('n_images')}，"
            f"置信度 {ci.get('confidence')}",
            "",
            "| 指标 | 95% CI |",
            "|---|---|",
        ]
        for key, value in ci.items():
            if key.endswith("_ci") and isinstance(value, list):
                lines.append(f"| {key[:-3]} | [{_fmt(value[0])}, {_fmt(value[1])}] |")
        lines.append("")
    cross = payload.get("crossfit")
    if cross and cross.get("folds"):
        lines += [
            "## 4. 交叉拟合风险覆盖率",
            "",
            f"- 折数：{cross.get('n_folds')}；折覆盖率：{_fmt(cross.get('fold_coverage'))}；"
            f"合并风险：{_fmt(cross.get('pooled_risk'), 6)}",
            "",
            "| fold | n_calib | n_test | tau | risk | covered |",
            "|---:|---:|---:|---:|---:|---|",
        ]
        for row in cross["folds"]:
            lines.append(
                f"| {row['fold']} | {row['n_calib']} | {row['n_test']} | "
                f"{_fmt(row['tau'], 6)} | {_fmt(row['risk'], 6)} | {row['covered']} |"
            )
        lines.append("")
    lines += [
        "## 5. 口径与限制",
        "",
        "1. `scores.csv` 只包含已检出框；检测器完全漏掉的未知 GT 单列为"
        "“静默漏检”，不计入误施药（因为没有施药动作），但其危害需在论文中单独讨论。",
        "2. 代价矩阵默认值是模板，不是植保结论；论文必须使用专家打分并做"
        "代价比敏感性分析。",
        "3. 若 `calibration` 标注为 in-sample，说明没有独立未知校准集，"
        "该工作点只能用于调试，不能作为主结果。",
        "4. AUROC/AURC 等排序指标仍由 `open_set_eval.py` 负责；本文件只补"
        "“决策 + 风险”这一层，两者口径需保持一致。",
        "5. 选阈值时的风险上界按“已检出未知框”计算；工作点的 `risk` 按"
        "“全部未知 GT”计算。前者用于风险保证，后者用于部署口径，两者不能直接对比。",
        "",
    ]
    return "\n".join(lines)


# ============================================================
# CLI
# ============================================================
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="代价敏感开放集风险模型：类别代价矩阵 + conformal 阈值 + 图像级 CI")
    parser.add_argument("--scores", required=True, help="open_set_eval.py 产出的 scores.csv")
    parser.add_argument("--metrics", default="", help="同目录 metrics.json（读取 GT 计数与类别）")
    parser.add_argument("--calib-scores", default="",
                        help="含未知类的校准划分 scores.csv；缺省时用交叉拟合估计")
    parser.add_argument("--scorer", default="fusion", choices=list(SCORERS))
    parser.add_argument("--cost-matrix", default="",
                        help="代价矩阵 JSON；缺省用内置模板")
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="允许的归一化误施药风险上界")
    parser.add_argument("--delta", type=float, default=0.05,
                        help="风险上界失效概率")
    parser.add_argument("--bound", default="hoeffding",
                        choices=["hoeffding", "bernstein", "wilson", "empirical"])
    parser.add_argument("--loss", default="severity", choices=["severity", "binary"],
                        help="severity=按类别代价加权；binary=未知接受事件率")
    parser.add_argument("--mondrian", action="store_true",
                        help="按预测类别分组选阈值（类别条件风险控制）")
    parser.add_argument("--folds", type=int, default=5, help="交叉拟合折数")
    parser.add_argument("--bootstrap", type=int, default=1000, help="bootstrap 次数，0 关闭")
    parser.add_argument("--cost-ratios", default="1,2,5,10,20,50,100")
    parser.add_argument("--top-dangerous", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="", help="输出目录；缺省为 scores.csv 同级 risk/")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model = load_cost_matrix(args.cost_matrix or None)
    metrics = load_metrics(args.metrics or None)
    counts = metrics_counts(metrics)

    records = load_scores(args.scores, scorer=args.scorer)
    eval_records = [r for r in records if r.score(args.scorer) is not None]
    if not eval_records:
        print(f"[错误] {args.scores} 中没有打分器 {args.scorer} 的分数", file=sys.stderr)
        return 2

    calib_records: list[BoxRecord] | None = None
    calibration = "in-sample（无独立校准集，仅供调试）"
    if args.calib_scores:
        calib_records = [r for r in load_scores(args.calib_scores, scorer=args.scorer)
                         if r.score(args.scorer) is not None]
        calibration = f"calib={args.calib_scores}"

    if calib_records is not None:
        selection = select_threshold_crc(calib_records, args.scorer, model,
                                         args.alpha, args.delta, args.bound,
                                         mondrian=args.mondrian, loss_mode=args.loss)
        selection["in_sample"] = False
        tau = selection["tau"]
    else:
        # 没有独立校准集：先做交叉拟合给出诚实估计，再用全量选一个参考工作点。
        selection = select_threshold_crc(eval_records, args.scorer, model,
                                         args.alpha, args.delta, args.bound,
                                         mondrian=args.mondrian, loss_mode=args.loss)
        selection["in_sample"] = True
        tau = selection["tau"]

    n_unknown_gt = counts.get("unknown_gt_boxes")
    point = evaluate_threshold(eval_records, tau, args.scorer, model,
                               n_unknown_gt=n_unknown_gt)

    curve = risk_coverage_curve(eval_records, args.scorer, model,
                                n_unknown_gt=n_unknown_gt)
    cross = crossfit_crc(eval_records, args.scorer, model,
                         args.alpha, args.delta, args.bound,
                         folds=max(2, args.folds), seed=args.seed,
                         loss_mode=args.loss)
    ci = (bootstrap_ci(eval_records, tau, args.scorer, model,
                       n_boot=args.bootstrap, seed=args.seed)
          if args.bootstrap > 0 else {})

    ratios = [float(x) for x in str(args.cost_ratios).split(",") if x.strip()]
    sweep = cost_ratio_sweep(calib_records or eval_records, eval_records,
                             args.scorer, model, ratios, n_unknown_gt)
    dangerous = dangerous_examples(eval_records, tau, args.scorer, model,
                                   args.top_dangerous)

    out_dir = Path(args.out) if args.out else Path(args.scores).parent / "risk"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "input": str(Path(args.scores)),
        "metrics": str(args.metrics or ""),
        "scorer": args.scorer,
        "cost_matrix": model.source,
        "alpha": args.alpha,
        "delta": args.delta,
        "bound": args.bound,
        "loss_mode": args.loss,
        "calibration": calibration,
        "counts": counts,
        "selection": selection,
        "operating_point": point,
        "bootstrap": ci,
        "crossfit": cross,
        "cost_ratio_sweep": sweep,
    }
    write_json(out_dir / "risk_metrics.json", payload)
    write_csv(out_dir / "risk_coverage.csv", curve)
    write_csv(out_dir / "cost_ratio.csv", sweep)
    write_csv(out_dir / "dangerous_accepts.csv", dangerous)
    (out_dir / "risk_metrics.md").write_text(build_markdown(payload), encoding="utf-8")
    plot_risk_coverage(out_dir / "risk_coverage.png", curve, point, args.alpha, args.scorer)
    plot_cost_ratio(out_dir / "cost_ratio.png", sweep)

    print(f"[完成] tau={_fmt(point.get('tau'), 6)}  "
          f"risk={_fmt(point.get('risk'), 6)}  "
          f"misapplication={_fmt(point.get('misapplication_rate'))}  "
          f"referral={_fmt(point.get('referral_rate'))}")
    print(f"[输出] {out_dir}")
    if selection.get("in_sample"):
        print("[警告] 没有独立校准集，当前 tau 为 in-sample，仅供调试；"
              "论文主结果请用 --calib-scores。", file=sys.stderr)
    global_row = selection.get("global") or {}
    if global_row.get("degenerate"):
        print("[警告] 风险上界太紧，阈值退化为“全部拒识”；"
              "可改用 --loss binary 或增大 alpha。", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
