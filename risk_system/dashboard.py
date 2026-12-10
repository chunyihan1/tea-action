"""Streamlit 看板：地块总览 / 预警看板 / 复核队列。

启动：
    streamlit run risk_system/dashboard.py

说明：本看板属于"路线 B 系统层"，与仓库内 src/pages/app.py 的演示系统相互独立，
不 import 演示系统任何模块；只读取本目录流水线产出（reports/*.json）。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import PLOTS                                    # noqa: E402
from pipeline import collect_images, run, to_markdown       # noqa: E402
from suitability import DRIVERS, daily_suitability          # noqa: E402
from weather import WeatherError, fetch_forecast, fetch_history  # noqa: E402

REPORT_DIR = Path(__file__).resolve().parent / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="茶园风险预警与决策支持", page_icon=None, layout="wide")

LEVEL_STYLE = {
    "红色": ("error", "立即人工确诊并上报"),
    "橙色": ("warning", "24 小时内人工复核"),
    "黄色": ("info", "3 日内复核，维持巡园"),
    "蓝色": ("success", "常规监测，无需处置"),
}
ACTION_LABEL = {"direct": "自动出结论", "review": "人工复核", "expert": "转植保专家"}


@st.cache_data(ttl=1800, show_spinner=False)
def _forecast(lat: float, lon: float, days: int = 7) -> dict:
    return fetch_forecast(lat, lon, days=days)


@st.cache_data(ttl=1800, show_spinner=False)
def _history(lat: float, lon: float, past_days: int = 7) -> dict:
    return fetch_history(lat, lon, past_days=past_days)


def _load_reports() -> list[dict]:
    out = []
    for p in sorted(REPORT_DIR.glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return sorted(out, key=lambda r: r.get("generated_at", ""), reverse=True)


st.sidebar.title("茶园风险预警")
plot_id = st.sidebar.selectbox("选择地块", list(PLOTS), index=min(1, len(PLOTS) - 1))
plot = PLOTS[plot_id]
st.sidebar.caption(f"{plot['name']}\n\n{plot['lat']:.3f}N, {plot['lon']:.3f}E · "
                   f"{plot['tea_variety']} · {plot['area_mu']} 亩")
page = st.sidebar.radio("页面", ["地块总览", "预警看板", "复核队列"])

if page == "地块总览":
    st.title("地块总览")
    try:
        fc = _forecast(plot["lat"], plot["lon"], 7)
    except WeatherError as exc:
        st.error(f"气象数据不可用：{exc}")
        st.stop()

    rows = daily_suitability(fc)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("数据来源", fc["source"])
    c2.metric("未来均温", f"{sum(r['t_mean'] for r in rows if r['t_mean'] is not None) / max(len(rows), 1):.1f} ℃")
    c3.metric("未来均湿", f"{sum(r['rh_mean'] for r in rows if r['rh_mean'] is not None) / max(len(rows), 1):.0f} %")
    c4.metric("累计降雨", f"{sum(r['precip_sum'] or 0 for r in rows):.1f} mm")

    st.subheader("未来 7 天气象")
    st.dataframe(
        [{"日期": r["date"], "均温℃": r["t_mean"], "均湿%": r["rh_mean"],
          "高湿时长h": r["wet_hours"], "降雨mm": r["precip_sum"]} for r in rows],
        width="stretch", hide_index=True,
    )

    st.subheader("病虫害气象适宜度趋势")
    st.line_chart({r["date"]: {"病害适宜度": r["disease_suit"], "虫害适宜度": r["pest_suit"]} for r in rows},
                  height=280)

    with st.expander("各驱动源逐日适宜度"):
        table = []
        for r in rows:
            item = {"日期": r["date"]}
            for key, spec in DRIVERS.items():
                item[spec.label] = r["drivers"][key]["suit"]
            table.append(item)
        st.dataframe(table, width="stretch", hide_index=True)

    st.subheader("近 7 天回顾")
    try:
        hist = _history(plot["lat"], plot["lon"], 7)
        hrows = daily_suitability(hist)
        st.dataframe(
            [{"日期": r["date"], "均温℃": r["t_mean"], "均湿%": r["rh_mean"],
              "病害适宜度": r["disease_suit"], "虫害适宜度": r["pest_suit"]} for r in hrows],
            width="stretch", hide_index=True,
        )
    except WeatherError as exc:
        st.info(f"历史数据不可用：{exc}")

elif page == "预警看板":
    st.title("预警看板")
    st.caption("上传或指定巡检图片，系统给出融合风险、预警等级与处置建议。")

    uploaded = st.file_uploader("上传巡检图片（可多选）", type=["jpg", "jpeg", "png", "bmp"],
                                accept_multiple_files=True)
    sample_dir = st.text_input("或使用本地图片目录", value="training/datasets/figshare/images/test")
    limit = st.slider("最多分析张数", 1, 10, 3)
    device = st.radio("推理设备", ["cpu", "0"], horizontal=True,
                      help="cpu 稳定不占显存；0 使用 GPU")

    images: list[Path] = []
    if uploaded:
        tmp_dir = REPORT_DIR / "_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for f in uploaded:
            p = tmp_dir / f.name
            p.write_bytes(f.getbuffer())
            images.append(p)
    elif sample_dir:
        images = collect_images(sample_dir, limit)

    st.write(f"待分析图片：{len(images)} 张" if images else "未选择图片（仅做气象侧评估）")

    if st.button("运行分析", type="primary"):
        with st.spinner("分析中…"):
            try:
                result = run(plot_id, images, device=device)
            except SystemExit as exc:
                st.error(str(exc))
                st.stop()
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            (REPORT_DIR / f"{plot_id}_{stamp}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            (REPORT_DIR / f"{plot_id}_{stamp}.md").write_text(to_markdown(result), encoding="utf-8")
        st.session_state["last_result"] = result
        st.success("分析完成，报告已写入 risk_system/reports/")

    result = st.session_state.get("last_result")
    if result:
        alert, fused, action = result["alert"], result["fusion"], result["decision"]
        style, headline = LEVEL_STYLE[alert["level"]]
        getattr(st, style)(f"**{alert['level']}预警（{alert['urgency']}）** · {headline}")

        a, b, c, d = st.columns(4)
        a.metric("融合风险 R", f"{fused['risk']:.3f}")
        b.metric("视觉风险 V", f"{fused['visual_risk']:.3f}")
        c.metric("气象适宜度 S", f"{fused['suitability']:.3f}")
        d.metric("处置动作", ACTION_LABEL[action["action"]], f"SLA {action['sla_hours']} h")

        st.subheader("判定依据")
        for why in alert["reasons"] + action["reasons"]:
            st.write(f"- {why}")

        st.subheader("融合分解")
        w = fused["weights"]
        st.dataframe(
            [{"项": f"R_confirm = V^{w['visual']}·S^{w['weather']}", "值": fused["r_confirm"]},
             {"项": f"R_prevent = S×{w['prevent']}", "值": fused["r_prevent"]},
             {"项": f"R_floor = V×{w['floor']}", "值": fused["r_floor"]},
             {"项": "最终 R", "值": fused["risk"]},
             {"项": "模式", "值": "有症状融合" if fused["mode"] == "confirm" else "纯气象预防"},
             {"项": "主导驱动源", "值": fused["driver"] or "-"},
             {"项": "气象趋势", "值": fused["trend"]}],
            width="stretch", hide_index=True,
        )

        if result["visual"]["n_images"]:
            st.subheader("视觉检测明细")
            st.dataframe(
                [{"图片": Path(d["image"]).name, "V": d["visual_risk"], "MSP": d["msp"],
                  "拒识": "是" if d["rejected"] else "否", "主导类别": d["dominant_class"] or "-",
                  "有效框": d["n_boxes"]} for d in result["visual"]["images"]],
                width="stretch", hide_index=True,
            )

        hz = result.get("horizon", {})
        if hz.get("series"):
            st.subheader("未来风险曲线 R(t)")
            series = hz["series"]
            st.line_chart(
                pd.DataFrame({"风险 R": [r["risk"] for r in series],
                              "适宜度 S": [r["suitability"] for r in series]},
                             index=[r["date"] for r in series]),
                height=260,
            )
            hs = hz.get("summary", {})
            fo, fr = hs.get("first_orange"), hs.get("first_red")
            st.caption(
                (f"首个橙警 {fo['date']}（提前 {fo['lead_days']} 天）；" if fo else "窗口内无橙警；")
                + (f"首个红警 {fr['date']}（提前 {fr['lead_days']} 天）" if fr else "窗口内无红警")
            )

        st.subheader("气象与适宜度")
        st.dataframe(
            [{"日期": r["date"], "均温℃": r["t_mean"], "均湿%": r["rh_mean"],
              "高湿h": r["wet_hours"], "病害": round(r["disease_suit"], 2),
              "虫害": round(r["pest_suit"], 2)} for r in result["weather"]["daily"]],
            width="stretch", hide_index=True,
        )

        st.info(result["decision"]["text"])
        with st.expander("报告 Markdown"):
            st.code(to_markdown(result), language="markdown")

else:
    st.title("复核队列")
    reports = _load_reports()
    pending = [r for r in reports if r["decision"]["action"] in ("review", "expert")]
    st.caption(f"共 {len(reports)} 份报告，其中待复核 {len(pending)} 份（数据来自 risk_system/reports/）")

    if not pending:
        st.success("当前无待复核项")
    else:
        for r in pending:
            alert, action = r["alert"], r["decision"]
            style, _ = LEVEL_STYLE[alert["level"]]
            with st.container(border=True):
                left, right = st.columns([3, 1])
                with left:
                    getattr(st, style)(
                        f"**{r['plot']['id']} {r['plot']['name']}** · {alert['level']}预警 · "
                        f"R={alert['risk']:.3f} · {ACTION_LABEL[action['action']]}")
                    st.write(f"生成时间：{r['generated_at']}　SLA：{action['sla_hours']} 小时")
                    st.write(" / ".join(action["reasons"]))
                with right:
                    st.metric("视觉 V", f"{r['fusion']['visual_risk']:.2f}")
                    st.metric("气象 S", f"{r['fusion']['suitability']:.2f}")
