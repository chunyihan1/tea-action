# risk_system · 视觉—气象多模态茶园风险预警与分级处置

路线 B 的实现（与 `src/`、`pages/`、`app.py` 的演示系统完全独立，不互相 import）。

## 快速开始

```powershell
# 1) 端到端跑一条（安溪示例地块 + 数据集测试图）
python risk_system/pipeline.py --plot P02 --images training/datasets/figshare/images/test --limit 5

# 2) 只看气象侧（不给图）
python risk_system/pipeline.py --plot P01

# 3) 未来 7 天风险曲线（时序）
python risk_system/horizon.py --plot P02 --visual-risk 0.6 --driver anthracnose

# 4) 历史回溯：命中率 / 提前量 / 空报率（需发病台账 CSV）
python risk_system/backtest.py --plot P02 --ledger risk_system/reports/ledger_P02.csv --days 90

# 5) 起看板
streamlit run risk_system/dashboard.py

# 6) 出论文图
python risk_system/make_figures.py --plot P02
```

产出：
- `risk_system/reports/<地块>_<时间>.md|.json` 预警报告（含全部中间量）
- `risk_system/reports/horizon_<地块>_<日期>.json` 风险曲线序列
- `risk_system/reports/backtest_<地块>_<日期>.json` 回溯评估指标
- `risk_system/figures/fig1_fusion_heatmap.png`、`fig2_suitability_trend.png`、`fig3_risk_horizon.png`
- `risk_system/data/weather_cache/*.json` 气象缓存（断网可用）

## 模块

| 文件 | 职责 |
|---|---|
| `config.py` | 地块、阈值、危害权重、分级规则、处置文本（全部集中，便于复现） |
| `weather.py` | Open-Meteo 预报 + 历史归档，日聚合（均温/均湿/连续高湿小时/降雨），带缓存与离线回退 |
| `suitability.py` | 6 个病虫害驱动源的温湿度适宜度模型（梯形隶属度，含"叶螨与病害湿度响应相反"） |
| `visual_risk.py` | YOLO 检测 → 单框风险 → 地块视觉风险 V + 拒识标志（MSP 代理） |
| `fusion.py` | R = max(V^0.65·S^0.35, 0.55·V)，无图时 R = 0.65·S；含 V×S 敏感性网格 |
| `alert.py` | 四级预警（红/橙/黄/蓝）+ 趋势升级 + 纯气象封顶橙 |
| `decision.py` | 代价敏感分级处置（direct / review / expert，带 SLA） |
| `horizon.py` | 时序引擎：预报逐日滚动 → 未来 N 天 R(t) 曲线 + 首次达橙/红的提前量 |
| `backtest.py` | 历史回溯：台账对齐 → 命中率 POD / 提前量分布 / 空报率 FAR |
| `pipeline.py` | 端到端编排 + Markdown/JSON 报告（含风险曲线章节） |
| `dashboard.py` | Streamlit 三页：地块总览 / 预警看板 / 复核队列 |
| `make_figures.py` | 论文图（融合热图、适宜度趋势） |

## 关键设计

1. **融合用几何平均而非加权和**：加权和在"病斑明显但气候不宜"时会给高分，与植保常识冲突；几何平均下任一因子为 0 则 R=0。但几何平均会把"已检出病斑"在 S→0 时抹成 0，故引入症状下限 `R_floor = 0.55·V` 兜底。
2. **纯气象封顶橙色**：没有视觉症状证据时（无图 / 多数图被拒识），气象再适宜也不报红色（`R_prevent = 0.65·S < 0.70`）——这是与"只看气象"方案的差异点。"有图但只见健康叶"仍算有证据，走几何融合，风险自然很低。
3. **拒识优先**：模型拒识（MSP < 0.45）时强制转植保专家，不允许自动下结论。
4. **代价敏感直出门槛**：`R_direct = 0.25 / (1 + log10(C_mis/C_ref))`，与开放集评估的代价比口径一致。
5. **不输出农药品种与剂量**：处置文本只给农业措施与"由植保员按当地登记用药方案处置"，规避合规风险。
6. **提前量要如实报告**：风险曲线用 `[t, t+3)` 滑窗峰值，天然带 1~2 天前置量，这只是滑窗效应、不是预测能力；真实的命中率与提前量由 `backtest.py` 用历史台账算，且明确标注为 nowcast 回溯（用实测气象，不含预报误差）。

## 依赖

仅用项目已有环境：`ultralytics`、`numpy`、`matplotlib`、`streamlit`。气象走 Open-Meteo 公共接口，**无需 API Key**。

## 已知边界

- 示例地块坐标是产区代表点，不是真实地块；正式使用要替换 `config.PLOTS`。
- 适宜度阈值取教科书通用区间，未做本地标定。
- 拒识用 top1 置信度均值代理，正式论文应替换为 `open_set_eval.py` 的 fusion 打分器。
- **尚无田间真实预警准确率**：`backtest.py` 已能算 POD / 提前量 / FAR，但需要真实发病台账（模板见 `reports/ledger_P02.csv`），当前无台账时不产出任何指标。
