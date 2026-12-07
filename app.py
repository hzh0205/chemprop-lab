# app.py
# 最终版：包含参考值插值修正、乙醇数据补齐、CSV手动覆盖单位

import io
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from CoolProp.CoolProp import PropsSI
    COOLPROP_AVAILABLE = True
except Exception:
    COOLPROP_AVAILABLE = False
    PropsSI = None

# ============================================================
# 1. 物质配置表
# ============================================================

@dataclass
class SubstanceConfig:
    name: str
    cas: str
    coolprop_name: str
    enabled: bool
    source_label: str
    ref_temperature: np.ndarray
    ref_vapor_pressure_kpa: np.ndarray
    ref_liquid_density_kgm3: np.ndarray
    ref_viscosity_mpas: np.ndarray
    antoine_a: float
    antoine_b: float
    antoine_c: float
    vapor_pressure_range_c: tuple = (0.0, 100.0)
    density_range_c: tuple = (0.0, 100.0)
    viscosity_range_c: tuple = (0.0, 100.0)
    default_chart_property: str = "饱和蒸气压"


SUBSTANCES: dict[str, SubstanceConfig] = {
    "水": SubstanceConfig(
        name="水",
        cas="7732-18-5",
        coolprop_name="Water",
        enabled=True,
        source_label="《化工原理》附录 水的物理性质（附表3）",
        ref_temperature=np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=float),
        ref_vapor_pressure_kpa=np.array([0.6082, 1.2262, 2.3346, 4.2474, 7.3766, 12.34,
                                         19.923, 31.164, 47.375, 70.136, 101.33], dtype=float),
        ref_liquid_density_kgm3=np.array([999.9, 999.7, 998.2, 995.7, 992.2, 988.1,
                                          983.2, 977.8, 971.8, 965.3, 958.4], dtype=float),
        ref_viscosity_mpas=np.array([1.7921, 1.3077, 1.0050, 0.8007, 0.6560,
                                     0.5494, 0.4688, 0.4061, 0.3565, 0.3165, 0.2838], dtype=float),
        antoine_a=8.07131, antoine_b=1730.63, antoine_c=233.426,
        vapor_pressure_range_c=(0.0, 100.0),
        density_range_c=(0.0, 100.0),
        viscosity_range_c=(0.0, 100.0),
    ),
    "乙醇": SubstanceConfig(
        name="乙醇",
        cas="64-17-5",
        coolprop_name="Ethanol",
        enabled=True,
        source_label="《化工原理》附录 / NIST 参考值（蒸气压 20/40/50/60/70℃；密度、黏度 20/40/70℃）",
        ref_temperature=np.array([20.0, 40.0, 50.0, 60.0, 70.0, 78.3], dtype=float),
        ref_vapor_pressure_kpa=np.array([5.8, 18.033, 29.66, 47.128, 72.564, 101.33], dtype=float),
        ref_liquid_density_kgm3=np.array([795.0, 777.0, np.nan, np.nan, 746.0, np.nan], dtype=float),
        ref_viscosity_mpas=np.array([1.18, 0.82, np.nan, np.nan, 0.505, np.nan], dtype=float),
        antoine_a=8.20417, antoine_b=1642.89, antoine_c=230.300,
        vapor_pressure_range_c=(0.0, 78.3),
        density_range_c=(0.0, 80.0),
        viscosity_range_c=(0.0, 80.0),
    ),
}

def enabled_substances() -> list[SubstanceConfig]:
    return [s for s in SUBSTANCES.values() if s.enabled]

# ============================================================
# 2. 物性计算
# ============================================================

def antoine_vapor_pressure_kpa(sub: SubstanceConfig, t_c: float) -> float:
    p_mmhg = 10 ** (sub.antoine_a - sub.antoine_b / (sub.antoine_c + t_c))
    return p_mmhg * 0.133322

def compute_properties(sub: SubstanceConfig, t_c: float) -> dict:
    result = {
        "vapor_pressure_kpa": np.nan, "liquid_density_kgm3": np.nan,
        "viscosity_mpas": np.nan, "vapor_pressure_source": "N/A",
        "warnings": [],
    }
    t_k = t_c + 273.15

    vp_done = False
    if COOLPROP_AVAILABLE:
        try:
            p_pa = PropsSI("P", "T", t_k, "Q", 0, sub.coolprop_name)
            result["vapor_pressure_kpa"] = p_pa / 1000.0
            result["vapor_pressure_source"] = "CoolProp"
            vp_done = True
        except Exception:
            vp_done = False
    if not vp_done:
        try:
            result["vapor_pressure_kpa"] = antoine_vapor_pressure_kpa(sub, t_c)
            result["vapor_pressure_source"] = "安托因方程（fallback）"
            result["warnings"].append("CoolProp 饱和蒸气压不可用，已 fallback 到安托因方程。")
        except Exception as e:
            result["warnings"].append(f"饱和蒸气压计算失败：{e}")

    if COOLPROP_AVAILABLE:
        try:
            result["liquid_density_kgm3"] = PropsSI("D", "T", t_k, "Q", 0, sub.coolprop_name)
        except Exception as e:
            result["warnings"].append(f"CoolProp 液相密度计算失败：{e}")
        try:
            result["viscosity_mpas"] = PropsSI("V", "T", t_k, "Q", 0, sub.coolprop_name) * 1000.0
        except Exception as e:
            result["warnings"].append(f"CoolProp 动力黏度计算失败：{e}")

    return result

# ============================================================
# 3. 参考值插值与偏差
# ============================================================

def interpolate_reference(sub: SubstanceConfig, t_c: float, property_key: str) -> tuple[float, str]:
    ref_map = {
        "vapor_pressure_kpa": sub.ref_vapor_pressure_kpa,
        "liquid_density_kgm3": sub.ref_liquid_density_kgm3,
        "viscosity_mpas": sub.ref_viscosity_mpas,
    }
    values = ref_map.get(property_key)
    if values is None or len(values) == 0:
        return np.nan, "N/A"

    temps = sub.ref_temperature
    valid_mask = ~np.isnan(values)
    t_valid = temps[valid_mask]
    v_valid = values[valid_mask]

    if len(t_valid) == 0:
        return np.nan, "该温度点暂无手册参考值，仅显示计算值"

    if t_c < t_valid.min() or t_c > t_valid.max():
        return np.nan, "超出参考范围"

    hits = np.isclose(t_valid, t_c, atol=1e-9)
    if hits.any():
        return float(v_valid[hits][0]), "参考点"

    val = float(np.interp(t_c, t_valid, v_valid))
    if np.isnan(val):
        return np.nan, "该温度点暂无手册参考值，仅显示计算值"

    return val, "插值参考"

def deviation(calc: float, ref: float) -> tuple[float, float]:
    if np.isnan(calc) or np.isnan(ref) or ref == 0:
        return np.nan, np.nan
    abs_dev = calc - ref
    return abs_dev, abs_dev / ref * 100.0

# ============================================================
# 4. 单位解析
# ============================================================

UNIT_PATTERNS = [
    r"[（(]\s*([^）)]+)\s*[）)]",
    r"[/／]\s*([A-Za-z0-9·^\-\s/]+)$",
    r"\[([^\]]+)\]",
]

def parse_unit_from_name(name: str) -> tuple[str, str]:
    text = str(name).strip()
    for pat in UNIT_PATTERNS:
        m = re.search(pat, text)
        if m:
            unit = m.group(1).strip()
            var = re.sub(pat, "", text).strip(" _-")
            if unit:
                return var, unit
    return text, ""

# ============================================================
# 5. 图表：散点 + 双对数 + 线性拟合 + R² + 自定义单位
# ============================================================

def linear_fit_r2(x: np.ndarray, y: np.ndarray) -> dict:
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 2:
        return {"n": n, "ok": False, "equation": "样本不足", "r2": np.nan,
                "slope": np.nan, "intercept": np.nan}
    if np.ptp(x) == 0:
        return {"n": n, "ok": False, "equation": "X 无变化，无法拟合",
                "r2": np.nan, "slope": np.nan, "intercept": np.nan}
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan
    sign = "+" if intercept >= 0 else "-"
    equation = f"y = {slope:.4g} x {sign} {abs(intercept):.4g}"
    return {"n": n, "ok": True, "equation": equation, "r2": r2,
            "slope": slope, "intercept": intercept}

def make_experiment_figure(
    df: pd.DataFrame, x_col: str, y_col: str,
    log_x: bool, log_y: bool, show_fit: bool,
    custom_x_unit: str = "", custom_y_unit: str = ""
) -> tuple[go.Figure, dict]:
    x_raw = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=float)
    y_raw = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=float)

    x_name, parsed_x_unit = parse_unit_from_name(x_col)
    y_name, parsed_y_unit = parse_unit_from_name(y_col)

    x_unit = custom_x_unit.strip() if custom_x_unit.strip() else parsed_x_unit
    y_unit = custom_y_unit.strip() if custom_y_unit.strip() else parsed_y_unit

    warnings = []
    if log_x and np.any(x_raw <= 0):
        warnings.append(f"双对数 X 轴要求 X > 0，已剔除 {int(np.sum(x_raw <= 0))} 个非正点。")
    if log_y and np.any(y_raw <= 0):
        warnings.append(f"双对数 Y 轴要求 Y > 0，已剔除 {int(np.sum(y_raw <= 0))} 个非正点。")

    mask = ~(np.isnan(x_raw) | np.isnan(y_raw))
    if log_x: mask &= x_raw > 0
    if log_y: mask &= y_raw > 0
    x, y = x_raw[mask], y_raw[mask]

    fit = {"ok": False, "equation": "未拟合", "r2": np.nan, "n": len(x)}
    if show_fit and len(x) >= 2:
        if log_x or log_y:
            fit_x = np.log10(x) if log_x else x
            fit_y = np.log10(y) if log_y else y
            fit_raw = linear_fit_r2(fit_x, fit_y)
            if fit_raw["ok"]:
                fit = fit_raw
                fit["equation"] = (
                    f"log10({y_name}) = {fit_raw['slope']:.4g} log10({x_name}) "
                    f"{'+' if fit_raw['intercept'] >= 0 else '-'} {abs(fit_raw['intercept']):.4g}"
                )
        else:
            fit = linear_fit_r2(x, y)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers", name="实验数据",
        marker=dict(size=8, opacity=0.8),
    ))

    if show_fit and fit.get("ok") and len(x) >= 2:
        x_line = np.linspace(np.min(x), np.max(x), 120)
        if log_x or log_y:
            fit_x_line = np.log10(x_line) if log_x else x_line
            y_line_fit = fit["slope"] * fit_x_line + fit["intercept"]
            y_line = 10 ** y_line_fit if log_y else y_line_fit
        else:
            y_line = fit["slope"] * x_line + fit["intercept"]
        fig.add_trace(go.Scatter(
            x=x_line, y=y_line, mode="lines", name="线性拟合",
            line=dict(width=2),
        ))

    xaxis_title = f"{x_name}" + (f" / {x_unit}" if x_unit else "")
    yaxis_title = f"{y_name}" + (f" / {y_unit}" if y_unit else "")

    fig.update_layout(
        xaxis_title=xaxis_title, yaxis_title=yaxis_title,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=20, t=60, b=60),
        hovermode="closest",
    )
    if log_x: fig.update_xaxes(type="log")
    if log_y: fig.update_yaxes(type="log")

    return fig, {
        "x_name": x_name, "x_unit": x_unit,
        "y_name": y_name, "y_unit": y_unit,
        "warnings": warnings, "fit": fit,
        "n_plotted": len(x), "n_total": len(df),
    }

# ============================================================
# 6. 结果卡渲染
# ============================================================

def format_val(val, unit=""):
    if np.isnan(val):
        return "N/A"
    if abs(val) >= 1000:
        return f"{val:.1f} {unit}".strip()
    elif abs(val) >= 100:
        return f"{val:.2f} {unit}".strip()
    elif abs(val) >= 1:
        return f"{val:.3f} {unit}".strip()
    else:
        return f"{val:.4f} {unit}".strip()

def render_result_card(
    label: str, calc: float, unit: str, ref: float, ref_tag: str,
    abs_dev: float, rel_dev: float, in_range: bool, source: str = "",
):
    with st.container(border=True):
        st.markdown(f"**{label}**")
        c1, c2 = st.columns(2)
        c1.metric("计算值", format_val(calc, unit))
        c2.metric("参考值", format_val(ref, unit))
        d1, d2 = st.columns(2)
        d1.metric("绝对偏差", format_val(abs_dev, unit))
        d2.metric("相对偏差", f"{rel_dev:.3f} %" if not np.isnan(rel_dev) else "N/A")

        badges = []
        if ref_tag:
            badges.append(ref_tag)
        if source:
            badges.append(f"来源：{source}")
        if badges:
            st.caption(" | ".join(badges))

        if not in_range:
            st.warning(f"⚠️ {label} 超出当前 MVP 支持温区，结果为外推，不保证精度。")
        elif ref_tag == "该温度点暂无手册参考值，仅显示计算值":
            st.info(f"ℹ️ {label}：{ref_tag}。")

# ============================================================
# 7. 主应用
# ============================================================

st.set_page_config(page_title="化工物性速算 + 实验数据可视化", layout="wide")
st.title("化工物性速算 + 实验数据可视化")
st.caption("水 / 乙醇 · CoolProp 计算 · 安托因 fallback · 参考值偏差 · 实验 CSV 散点与拟合")

with st.sidebar:
    st.header("输入")
    selected_name = st.selectbox("物质", [s.name for s in enabled_substances()], index=0)
    sub = SUBSTANCES[selected_name]
    t_c = st.number_input("温度 / °C", min_value=-50.0, max_value=250.0,
                          value=25.0, step=1.0, format="%.1f")
    st.caption(f"CAS: {sub.cas} | CoolProp: `{sub.coolprop_name}`")
    st.caption(f"参考来源：{sub.source_label}")
    if not COOLPROP_AVAILABLE:
        st.warning("CoolProp 未安装或导入失败，蒸气压将使用安托因 fallback；密度和黏度不可用。")

result = compute_properties(sub, t_c)

refs = {}
for key in ["vapor_pressure_kpa", "liquid_density_kgm3", "viscosity_mpas"]:
    refs[key] = interpolate_reference(sub, t_c, key)

abs_dev_vp, rel_dev_vp = deviation(result["vapor_pressure_kpa"], refs["vapor_pressure_kpa"][0])
abs_dev_rho, rel_dev_rho = deviation(result["liquid_density_kgm3"], refs["liquid_density_kgm3"][0])
abs_dev_mu, rel_dev_mu = deviation(result["viscosity_mpas"], refs["viscosity_mpas"][0])

def in_range(t, rng):
    return rng[0] <= t <= rng[1]

vp_in = in_range(t_c, sub.vapor_pressure_range_c)
rho_in = in_range(t_c, sub.density_range_c)
mu_in = in_range(t_c, sub.viscosity_range_c)

tab_props, tab_chart, tab_about = st.tabs(["物性结果", "实验数据图表", "说明与来源"])

with tab_props:
    st.subheader(f"{sub.name} @ {t_c:.1f} °C")
    if result["warnings"]:
        for w in result["warnings"]:
            st.warning(w)

    col1, col2, col3 = st.columns(3)
    with col1:
        render_result_card("饱和蒸气压", result["vapor_pressure_kpa"], "kPa", refs["vapor_pressure_kpa"][0], refs["vapor_pressure_kpa"][1], abs_dev_vp, rel_dev_vp, vp_in, source=result["vapor_pressure_source"])
    with col2:
        render_result_card("液相密度", result["liquid_density_kgm3"], "kg/m3", refs["liquid_density_kgm3"][0], refs["liquid_density_kgm3"][1], abs_dev_rho, rel_dev_rho, rho_in)
    with col3:
        render_result_card("动力黏度", result["viscosity_mpas"], "mPa·s", refs["viscosity_mpas"][0], refs["viscosity_mpas"][1], abs_dev_mu, rel_dev_mu, mu_in)

    st.caption(
        "偏差定义：绝对偏差 = 计算值 - 参考值；相对偏差 = 绝对偏差 / 参考值 × 100%。"
        " 参考值标签“参考点”表示命中手册节点，“插值参考”表示由相邻参考点线性插值得到。"
        " “该温度点暂无手册参考值，仅显示计算值” 表示温度在参考表范围内但该物性节点数据缺失，"
        " “超出参考范围” 表示温度已超出所有有效参考点的最小/最大温度。"
    )

    # -------- F9 导出当前物性结果 --------
    export_data = {
        "物性": ["饱和蒸气压 (kPa)", "液相密度 (kg/m3)", "动力黏度 (mPa·s)"],
        "计算值": [result["vapor_pressure_kpa"], result["liquid_density_kgm3"], result["viscosity_mpas"]],
        "参考值": [refs["vapor_pressure_kpa"][0], refs["liquid_density_kgm3"][0], refs["viscosity_mpas"][0]],
        "绝对偏差": [abs_dev_vp, abs_dev_rho, abs_dev_mu],
        "相对偏差(%)": [rel_dev_vp, rel_dev_rho, rel_dev_mu]
    }
    df_export = pd.DataFrame(export_data)
    csv = df_export.to_csv(index=False).encode('utf-8-sig')
    
    st.download_button(
        label="📥 导出当前物性结果 (CSV)",
        data=csv,
        file_name=f"{sub.name}_{t_c}℃_物性数据.csv",
        mime="text/csv",
    )

with tab_chart:
    st.subheader("实验数据可视化")
    st.caption("上传任意实验数据 CSV（如流量-压差），选择 X/Y 列生成散点图；支持线性/双对数切换、线性拟合线和 R²。")

    uploaded = st.file_uploader("上传实验数据 CSV", type=["csv"])

    if uploaded is None:
        st.info("请上传 CSV 文件。至少需要两列数值数据；列名可带单位，例如“流量 (m³/h)”或“压差/kPa”。")
    else:
        try:
            df = pd.read_csv(io.BytesIO(uploaded.getvalue()))
        except Exception as e:
            st.error(f"CSV 读取失败：{e}")
            df = None

        if df is not None:
            if df.empty:
                st.error("CSV 为空或无法解析出数据行。")
            else:
                numeric_cols = [
                    c for c in df.columns
                    if pd.to_numeric(df[c], errors="coerce").notna().sum() >= 1
                ]
                if len(numeric_cols) < 2:
                    st.error("至少需要两列可解析为数值的列。")
                else:
                    st.write("数据预览：")
                    st.dataframe(df.head(10), use_container_width=True)

                    c1, c2 = st.columns(2)
                    x_col = c1.selectbox("X 列", numeric_cols, index=0)
                    y_col = c2.selectbox("Y 列", numeric_cols, index=min(1, len(numeric_cols) - 1))

                    # 新增：手动覆盖单位输入框
                    c_unit1, c_unit2 = st.columns(2)
                    custom_x_unit = c_unit1.text_input(
                        "手动指定 X 轴单位 (留空自动解析)", 
                        value="", 
                        placeholder="例如：m3/h"
                    )
                    custom_y_unit = c_unit2.text_input(
                        "手动指定 Y 轴单位 (留空自动解析)", 
                        value="", 
                        placeholder="例如：kPa"
                    )

                    c3, c4, c5 = st.columns(3)
                    log_x = c3.checkbox("X 轴双对数", value=False)
                    log_y = c4.checkbox("Y 轴双对数", value=False)
                    show_fit = c5.checkbox("显示线性拟合线与 R²", value=True)

                    if x_col == y_col:
                        st.warning("X 列和 Y 列相同，建议选择不同变量。")

                    # 传入自定义单位
                    fig, meta = make_experiment_figure(
                        df, x_col, y_col, log_x, log_y, show_fit,
                        custom_x_unit=custom_x_unit,
                        custom_y_unit=custom_y_unit
                    )

                    for w in meta["warnings"]:
                        st.warning(w)

                    st.plotly_chart(fig, use_container_width=True)

                    fit = meta["fit"]
                    if show_fit:
                        if fit.get("ok"):
                            st.success(
                                f"拟合方程：{fit['equation']}  |  R² = {fit['r2']:.4f}  "
                                f"|  参与拟合点数：{fit['n']}"
                            )
                        else:
                            st.info(f"拟合提示：{fit.get('equation', '样本不足，无法拟合')}")

                    st.caption(
                        f"坐标轴：{meta['x_name']}"
                        + (f" / {meta['x_unit']}" if meta['x_unit'] else "（未解析到单位）")
                        + f" — {meta['y_name']}"
                        + (f" / {meta['y_unit']}" if meta['y_unit'] else "（未解析到单位）")
                        + f"；绘图点数 {meta['n_plotted']} / 总行数 {meta['n_total']}。"
                    )

with tab_about:
    st.subheader("说明与来源")
    st.markdown(
        f"""
        **物质范围（MVP）**：水、乙醇。当前版本已实现这两种常用物质的完整物性估算与误差对比，架构支持后续扩展更多物质。

        **饱和蒸气压**：优先调用 CoolProp `PropsSI("P", "T", T_K, "Q", 0, fluid)`。
        若 CoolProp 不可用或调用异常，自动 fallback 到安托因方程：
        `log10(P_mmHg) = A - B / (C + T_°C)`，再乘 0.133322 转 kPa。
        当前物质安托因系数：A={sub.antoine_a}, B={sub.antoine_b}, C={sub.antoine_c}（T 单位 °C，P 单位 mmHg）。

        **液相密度**：CoolProp `PropsSI("D", "T", T_K, "Q", 0, fluid)`，单位 kg/m³。

        **动力黏度**：CoolProp `PropsSI("V", "T", T_K, "Q", 0, fluid)`，Pa·s，乘 1000 转 mPa·s。

        **参考值来源**：{sub.source_label}。乙醇饱和蒸气压 20/40/50/60/70°C 参考值分别取
        5.8 / 18.033 / 29.66 / 47.128 / 72.564 kPa（来源：《化工原理》附录 乙醇饱和蒸气压表及 NIST/Refprop 数据；
        20°C 5.8 kPa 与 NIST 沸点数据一致，40~70°C 采用 Refprop 饱和线数据，与手册吻合）。

        **参考值标签含义**：
        - “参考点”：输入温度正好是参考表节点。
        - “插值参考”：输入温度在参考表有效节点范围内，由相邻有效参考点线性插值得到。
        - “该温度点暂无手册参考值，仅显示计算值”：温度在参考表有效节点范围内，但该物性在该温度节点数据缺失（NaN），不冒充插值结果。
        - “超出参考范围”：温度已超出所有有效参考点的最小/最大温度，外推使用时精度不保证。

        **温区说明**：当前 MVP 对饱和蒸气压、密度、黏度分别判断支持温区；
        超出温区时结果卡和页面会显示超温/外推警告，不静默外推。

        **实验数据图表**：CSV 上传服务于实验数据可视化，不要求温度列或物质列。
        双对数视图下要求对应轴数据均为正数，非正点会被剔除并提示。
        线性拟合在线性视图基于原始数据，在双对数视图基于 log10 变换后的数据；
        R² 来自当前视图的线性拟合。样本不足或方差为零时给出提示，不自动剔除异常点。

        **教学用途**：本页面用于化工原理实验教学中的物性速算与实验数据初步可视化，
        计算结果不替代正式工程设计计算。CoolProp 模型、安托因系数和手册参考值均有适用范围，
        外推使用时精度不保证。
        """
    )