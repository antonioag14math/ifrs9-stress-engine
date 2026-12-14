from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from stress_engine import (
    AuditStore,
    CapitalConfig,
    MacroEquilibrium,
    MacroPath,
    PortfolioValidationError,
    Segment,
    StressTestConfig,
    StressTestResult,
    build_excel_report,
    build_executive_pdf_report,
    compute_scenario_ecl,
    generate_european_portfolio,
    load_portfolio_csv,
    run_stress_test,
)
from ui.charts import (
    build_cet1_waterfall_figure,
    build_convexity_figure,
    build_loan_explorer_df,
    build_migration_heatmap,
    build_scenario_ecl_figure,
    build_stage_breakdown_figure,
    compute_convexity_curve,
    compute_stage_summary,
)

DEFAULT_AUDIT_DB = Path("data/audit_runs.duckdb")

_MACRO_PRESETS: dict[str, dict[str, dict[str, float]]] = {
    "EBA Severe Tail (Default)": {
        "Baseline": {"gdp": 2.1, "unemp": 7.4, "rate": 2.5, "hpi": 3.0},
        "Adverse": {"gdp": -2.0, "unemp": 9.5, "rate": 3.0, "hpi": -5.0},
        "Severe": {"gdp": -4.5, "unemp": 11.5, "rate": 3.5, "hpi": -10.0},
    },
    "Moderate Recession (Passing Capital)": {
        "Baseline": {"gdp": 2.0, "unemp": 7.4, "rate": 2.5, "hpi": 2.8},
        "Adverse": {"gdp": -0.5, "unemp": 8.4, "rate": 2.8, "hpi": -2.0},
        "Severe": {"gdp": -1.8, "unemp": 9.3, "rate": 3.0, "hpi": -4.5},
    },
}

_CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .kpi-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0F3D6E;
        border-radius: 8px;
        padding: 0.85rem 1rem;
    }
    .kpi-card.pass { border-left-color: #16A34A; background: #F0FDF4; }
    .kpi-card.breach { border-left-color: #DC2626; background: #FEF2F2; }
    .kpi-label { font-size: 0.78rem; color: #475569; font-weight: 600; text-transform: uppercase; }
    .kpi-value { font-size: 1.45rem; color: #0F172A; font-weight: 700; margin-top: 0.2rem; }
    .kpi-sub { font-size: 0.8rem; color: #64748B; margin-top: 0.15rem; }
</style>
"""


@st.cache_data(show_spinner=False)
def _cached_synthetic_portfolio(n_loans: int, seed: int) -> pd.DataFrame:
    return generate_european_portfolio(n_loans=n_loans, seed=seed)


@st.cache_data(show_spinner=False)
def _cached_sample_csv_bytes() -> bytes:
    return generate_european_portfolio(n_loans=250, seed=42).to_csv(index=False).encode("utf-8")


def _fmt_eur_m(value: float) -> str:
    if abs(value) >= 1e9:
        return f"€{value / 1e9:,.2f}B"
    if abs(value) >= 1e6:
        return f"€{value / 1e6:,.2f}M"
    return f"€{value:,.0f}"


def _render_kpi_card(label: str, value: str, subtext: str, tone: str = "default") -> None:
    css_class = "kpi-card" if tone == "default" else f"kpi-card {tone}"
    st.markdown(
        f'<div class="{css_class}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{subtext}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def _build_three_year_path(
    name: str,
    weight: float,
    gdp_pct: float,
    unemp_pct: float,
    rate_pct: float,
    hpi_pct: float,
) -> MacroPath:
    """Build a 3-year mean-reverting macro path from Year-1 shock inputs (in %)."""
    eq = MacroEquilibrium()
    gdp_1 = gdp_pct / 100.0
    unemp_1 = unemp_pct / 100.0
    rate_1 = rate_pct / 100.0
    hpi_1 = hpi_pct / 100.0
    return MacroPath(
        name=name,
        weight=weight,
        gdp_growth=[gdp_1, 0.5 * (gdp_1 + eq.gdp_growth), eq.gdp_growth],
        unemployment_rate=[unemp_1, 0.5 * (unemp_1 + eq.unemployment_rate), eq.unemployment_rate],
        interest_rate=[rate_1, 0.5 * (rate_1 + eq.interest_rate), eq.interest_rate],
        hpi_growth=[hpi_1, 0.5 * (hpi_1 + eq.hpi_growth), eq.hpi_growth],
    )


def _render_sidebar() -> tuple[pd.DataFrame, StressTestConfig]:
    st.sidebar.title("Risk Control Panel")
    st.sidebar.caption("IFRS 9 ECL • Vasicek/Frye-Jacobs • Basel III IRB")

    # 1. Portfolio selection
    st.sidebar.subheader("1. Loan Portfolio")
    source_mode = st.sidebar.radio(
        "Portfolio source",
        options=["Synthetic European Book", "Upload Custom CSV"],
        horizontal=False,
    )

    portfolio_df: pd.DataFrame | None = None
    if source_mode == "Synthetic European Book":
        n_loans = st.sidebar.slider("Number of loans", 1_000, 25_000, 5_000, step=1_000)
        seed = int(st.sidebar.number_input("Random seed", min_value=1, max_value=9999, value=42))
        portfolio_df = _cached_synthetic_portfolio(n_loans, seed)
    else:
        st.sidebar.download_button(
            label="Download sample CSV template (250 loans)",
            data=_cached_sample_csv_bytes(),
            file_name="sample_portfolio.csv",
            mime="text/csv",
            use_container_width=True,
        )
        uploaded = st.sidebar.file_uploader("Upload loan tape (.csv)", type=["csv"])
        if uploaded is not None:
            try:
                portfolio_df = load_portfolio_csv(io.BytesIO(uploaded.getvalue()))
                st.sidebar.success(f"Validated {len(portfolio_df):,} loans.")
            except PortfolioValidationError as exc:
                st.error("Uploaded CSV failed data contract validation:")
                for err in exc.errors:
                    st.error(f"• {err}")
                st.stop()
        else:
            st.sidebar.info("No file uploaded yet — using default 2,000-loan European book.")
            portfolio_df = _cached_synthetic_portfolio(2_000, 42)

    assert portfolio_df is not None
    total_ead = float(portfolio_df["ead"].sum())

    # 2. Macroeconomic Scenarios
    st.sidebar.subheader("2. Macroeconomic Scenarios")
    preset_name = st.sidebar.selectbox("Scenario preset", list(_MACRO_PRESETS.keys()))
    preset = _MACRO_PRESETS[preset_name]

    raw_weights: dict[str, float] = {}
    shocks: dict[str, dict[str, float]] = {}
    default_weights = {"Baseline": 50, "Adverse": 35, "Severe": 15}

    for scen_name in ("Baseline", "Adverse", "Severe"):
        p = preset[scen_name]
        with st.sidebar.expander(f"{scen_name} Scenario", expanded=(scen_name == "Severe")):
            raw_weights[scen_name] = float(
                st.slider(
                    f"{scen_name} weight (%)",
                    0,
                    100,
                    default_weights[scen_name],
                    key=f"w_{scen_name}_{preset_name}",
                )
            )
            shocks[scen_name] = {
                "gdp": st.slider(
                    "Year-1 GDP Growth (%)",
                    -8.0,
                    5.0,
                    float(p["gdp"]),
                    step=0.1,
                    key=f"gdp_{scen_name}_{preset_name}",
                ),
                "unemp": st.slider(
                    "Year-1 Unemployment (%)",
                    4.0,
                    18.0,
                    float(p["unemp"]),
                    step=0.1,
                    key=f"unemp_{scen_name}_{preset_name}",
                ),
                "rate": st.slider(
                    "Year-1 Euribor Rate (%)",
                    0.0,
                    8.0,
                    float(p["rate"]),
                    step=0.1,
                    key=f"rate_{scen_name}_{preset_name}",
                ),
                "hpi": st.slider(
                    "Year-1 HPI Growth (%)",
                    -20.0,
                    10.0,
                    float(p["hpi"]),
                    step=0.5,
                    key=f"hpi_{scen_name}_{preset_name}",
                ),
            }

    weight_sum = math.fsum(raw_weights.values())
    if weight_sum <= 0.0:
        norm_weights = {"Baseline": 0.50, "Adverse": 0.35, "Severe": 0.15}
    else:
        norm_weights = {k: v / weight_sum for k, v in raw_weights.items()}

    scenarios = [
        _build_three_year_path(
            name=scen_name,
            weight=norm_weights[scen_name],
            gdp_pct=shocks[scen_name]["gdp"],
            unemp_pct=shocks[scen_name]["unemp"],
            rate_pct=shocks[scen_name]["rate"],
            hpi_pct=shocks[scen_name]["hpi"],
        )
        for scen_name in ("Baseline", "Adverse", "Severe")
    ]

    # 3. Capital & Regulatory Thresholds
    st.sidebar.subheader("3. Basel III Capital & SICR")
    initial_cet1_pct = st.sidebar.slider("Initial CET1 Ratio (%)", 10.0, 22.0, 14.5, step=0.25)
    srep_pct = st.sidebar.slider("SREP / MDA Threshold (%)", 8.0, 14.0, 10.5, step=0.25)
    tax_pct = st.sidebar.slider("Corporate Tax Shield (%)", 0.0, 40.0, 25.0, step=1.0)
    sicr_ratio = st.sidebar.slider("SICR PD Multiplier (Stage 2)", 1.5, 4.0, 2.0, step=0.25)

    initial_rwa = total_ead
    initial_cet1 = (initial_cet1_pct / 100.0) * initial_rwa
    config = StressTestConfig(
        scenarios=scenarios,
        equilibrium=MacroEquilibrium(),
        capital=CapitalConfig(
            initial_cet1=initial_cet1,
            initial_rwa=initial_rwa,
            tax_rate=tax_pct / 100.0,
            srep_threshold=srep_pct / 100.0,
        ),
        sicr_pd_ratio=sicr_ratio,
    )
    return portfolio_df, config


def _render_kpis(
    portfolio_df: pd.DataFrame,
    config: StressTestConfig,
    result: StressTestResult,
    worst_stage2_migration: float,
) -> None:
    total_ead = float(portfolio_df["ead"].sum())
    ecl_bps = (result.weighted_ecl / total_ead) * 10_000.0 if total_ead > 0 else 0.0
    uplift_pct = (
        (result.convexity_uplift / result.baseline_ecl) * 100.0
        if result.baseline_ecl > 0
        else 0.0
    )
    rwa_delta_pct = (
        ((result.stressed_rwa / config.capital.initial_rwa) - 1.0) * 100.0
        if config.capital.initial_rwa > 0
        else 0.0
    )
    headroom_bps = (result.stressed_cet1_ratio - config.capital.srep_threshold) * 10_000.0
    cet1_tone = "breach" if result.srep_breached else "pass"
    cet1_badge = "SREP BREACH" if result.srep_breached else "SREP PASS"

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _render_kpi_card(
            "Prob.-Weighted ECL",
            _fmt_eur_m(result.weighted_ecl),
            f"{ecl_bps:,.0f} bps of EAD ({_fmt_eur_m(total_ead)})",
        )
    with c2:
        _render_kpi_card(
            "Stage 1 → 2 Migration",
            f"{worst_stage2_migration * 100.0:.1f}%",
            "Performing loans downgraded (worst)",
        )
    with c3:
        _render_kpi_card(
            "Convexity Uplift (Jensen)",
            _fmt_eur_m(result.convexity_uplift),
            f"{uplift_pct:+.1f}% vs. Baseline ECL",
        )
    with c4:
        _render_kpi_card(
            "Stressed RWA (Binding)",
            _fmt_eur_m(result.stressed_rwa),
            f"{rwa_delta_pct:+.1f}% vs. initial RWA",
        )
    with c5:
        _render_kpi_card(
            f"Stressed CET1 ({cet1_badge})",
            f"{result.stressed_cet1_ratio * 100.0:.2f}%",
            f"{headroom_bps:+.0f} bps vs. {config.capital.srep_threshold * 100.0:.2f}% SREP",
            tone=cet1_tone,
        )


def main() -> None:
    """Run the Streamlit IFRS 9 & Basel III Stress Testing SaaS platform."""
    st.set_page_config(
        page_title="IFRS 9 & Basel III Stress Testing Engine",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    st.title("IFRS 9 Expected Credit Loss & Basel III IRB Stress Testing Engine")
    st.caption(
        "Quantitative credit risk platform: Vasicek PiT PD • Frye-Jacobs Downturn LGD • "
        "IFRS 9 SICR Staging • Basel III IRB RWA & CET1 Waterfall • DuckDB Audit Trail"
    )

    portfolio_df, config = _render_sidebar()
    result = run_stress_test(portfolio_df, config)

    worst_result = max(result.scenarios, key=lambda s: s.ecl)
    worst_path = next(s for s in config.scenarios if s.name == worst_result.name)
    worst_outcome = compute_scenario_ecl(portfolio_df, worst_path, config)
    worst_s1_to_s2 = worst_result.migration_matrix[0][1]

    _render_kpis(portfolio_df, config, result, worst_s1_to_s2)
    st.divider()

    tab_exec, tab_stage, tab_convex, tab_loans, tab_audit = st.tabs(
        [
            "1. Executive Overview & CET1 Waterfall",
            "2. IFRS 9 Staging & Migration",
            "3. Macro Sensitivity & Convexity",
            "4. Loan-Level Explorer & Export",
            "5. Audit Trail (DuckDB)",
        ]
    )

    # --- Tab 1: Executive Overview & CET1 Waterfall ---
    with tab_exec:
        col_left, col_right = st.columns(2)
        with col_left:
            delta_ecl = max(worst_result.ecl - result.baseline_ecl, 0.0)
            waterfall_fig = build_cet1_waterfall_figure(
                initial_cet1=config.capital.initial_cet1,
                initial_rwa=config.capital.initial_rwa,
                delta_ecl=delta_ecl,
                stressed_rwa=result.stressed_rwa,
                tax_rate=config.capital.tax_rate,
                srep_threshold=config.capital.srep_threshold,
            )
            st.plotly_chart(waterfall_fig, use_container_width=True)
        with col_right:
            scen_fig = build_scenario_ecl_figure(result)
            st.plotly_chart(scen_fig, use_container_width=True)

        total_ead = float(portfolio_df["ead"].sum())
        scen_table = pd.DataFrame(
            [
                {
                    "Scenario": s.name,
                    "Weight (%)": round(s.weight * 100.0, 2),
                    "Total ECL (€)": round(s.ecl, 2),
                    "ECL / EAD (%)": round((s.ecl / total_ead) * 100.0, 2),
                    "Mortgage ECL (€)": round(s.ecl_by_segment.get(Segment.MORTGAGE, 0.0), 2),
                    "SME Corp. ECL (€)": round(
                        s.ecl_by_segment.get(Segment.SME_CORPORATE, 0.0), 2
                    ),
                    "Consumer ECL (€)": round(s.ecl_by_segment.get(Segment.CONSUMER, 0.0), 2),
                }
                for s in result.scenarios
            ]
        )
        st.subheader("Scenario Comparison Summary")
        st.dataframe(scen_table, use_container_width=True, hide_index=True)

    # --- Tab 2: IFRS 9 Staging & Migration ---
    with tab_stage:
        selected_name = st.selectbox(
            "Inspect scenario staging",
            options=[s.name for s in result.scenarios],
            index=len(result.scenarios) - 1,
        )
        sel_result = next(s for s in result.scenarios if s.name == selected_name)
        sel_path = next(s for s in config.scenarios if s.name == selected_name)
        sel_outcome = compute_scenario_ecl(portfolio_df, sel_path, config)
        stage_summary = compute_stage_summary(portfolio_df, sel_outcome)

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.plotly_chart(
                build_migration_heatmap(sel_result.migration_matrix, selected_name),
                use_container_width=True,
            )
        with col_m2:
            st.plotly_chart(
                build_stage_breakdown_figure(stage_summary, selected_name),
                use_container_width=True,
            )

        display_stage = stage_summary.copy()
        display_stage["ead_share"] = (display_stage["ead_share"] * 100.0).round(2)
        display_stage["ecl_share"] = (display_stage["ecl_share"] * 100.0).round(2)
        display_stage["coverage_ratio"] = (display_stage["coverage_ratio"] * 100.0).round(2)
        display_stage.columns = [
            "Stage",
            "Loans",
            "EAD (€)",
            "EAD Share (%)",
            "ECL (€)",
            "ECL Share (%)",
            "Coverage Ratio (%)",
        ]
        st.dataframe(display_stage, use_container_width=True, hide_index=True)

    # --- Tab 3: Macro Sensitivity & Convexity ---
    with tab_convex:
        sample_for_curve = (
            portfolio_df.sample(n=2_500, random_state=42)
            if len(portfolio_df) > 2_500
            else portfolio_df
        )
        scale = len(portfolio_df) / len(sample_for_curve)
        curve_df = compute_convexity_curve(sample_for_curve, config)
        curve_df["ecl_eur"] = curve_df["ecl_eur"] * scale

        z_max_sym = min(abs(float(curve_df["mean_z"].min())), abs(float(curve_df["mean_z"].max())))
        z_band = round(min(1.5, max(0.5, z_max_sym * 0.85)), 2)
        eq_ecl = float(np.interp(0.0, curve_df["mean_z"], curve_df["ecl_eur"]))
        neg_ecl = float(np.interp(-z_band, curve_df["mean_z"], curve_df["ecl_eur"]))
        pos_ecl = float(np.interp(+z_band, curve_df["mean_z"], curve_df["ecl_eur"]))
        sym_weighted_ecl = 0.5 * (neg_ecl + pos_ecl)

        st.plotly_chart(
            build_convexity_figure(curve_df, eq_ecl, sym_weighted_ecl, z_band),
            use_container_width=True,
        )
        st.info(
            f"**Jensen's Inequality Verification (±{z_band:.2f}σ symmetric shock):** "
            f"Point-estimate ECL at equilibrium (Z = 0) is **{_fmt_eur_m(eq_ecl)}**, whereas "
            f"the 50/50 probability-weighted ECL is **{_fmt_eur_m(sym_weighted_ecl)}** "
            f"(an explicit convexity uplift of **{_fmt_eur_m(sym_weighted_ecl - eq_ecl)}**). "
            "Because Vasicek PiT PD, Frye-Jacobs LGD, and IFRS 9 Stage 2 cliffs are convex "
            "functions of economic deterioration, multi-scenario weighting strictly exceeds "
            "single-scenario central estimates."
        )

    # --- Tab 4: Loan-Level Explorer & Export ---
    with tab_loans:
        st.subheader(f"Loan-Level Stressed Exposure Explorer ({worst_result.name} Scenario)")
        loan_df = build_loan_explorer_df(portfolio_df, worst_outcome)

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            sel_segments = st.multiselect(
                "Segment",
                options=sorted(loan_df["segment"].unique().tolist()),
                default=sorted(loan_df["segment"].unique().tolist()),
            )
        with f2:
            sel_countries = st.multiselect(
                "Country",
                options=sorted(loan_df["country"].unique().tolist()),
                default=sorted(loan_df["country"].unique().tolist()),
            )
        with f3:
            sel_stages = st.multiselect(
                "Stressed Stage",
                options=[1, 2, 3],
                default=[1, 2, 3],
            )
        with f4:
            top_n = st.slider("Rows to display", 25, 500, 100, step=25)

        filtered = loan_df[
            loan_df["segment"].isin(sel_segments)
            & loan_df["country"].isin(sel_countries)
            & loan_df["stressed_stage"].isin(sel_stages)
        ]
        st.caption(
            f"Showing top {min(top_n, len(filtered)):,} of {len(filtered):,} matching loans "
            "(sorted by stressed ECL descending)."
        )
        st.dataframe(filtered.head(top_n), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Board-Ready Reporting & Audit Persistence")
        btn1, btn2, btn3 = st.columns(3)
        with btn1:
            if st.button("Log Current Run to DuckDB Audit Trail", use_container_width=True):
                store = AuditStore(db_path=DEFAULT_AUDIT_DB)
                new_run_id = store.log_run(portfolio_df, config, result)
                st.session_state["last_run_id"] = new_run_id
                st.success(f"Persisted run `{new_run_id}` to `{DEFAULT_AUDIT_DB}`.")

        run_id_tag = st.session_state.get("last_run_id")
        with btn2:
            pdf_bytes = build_executive_pdf_report(
                portfolio_df, config, result, run_id=run_id_tag
            )
            st.download_button(
                label="Download Executive PDF Report",
                data=pdf_bytes,
                file_name="ifrs9_stress_test_executive_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        with btn3:
            xlsx_bytes = build_excel_report(portfolio_df, config, result, run_id=run_id_tag)
            st.download_button(
                label="Download 5-Sheet Excel Workbook (.xlsx)",
                data=xlsx_bytes,
                file_name="ifrs9_stress_test_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

    # --- Tab 5: Audit Trail (DuckDB) ---
    with tab_audit:
        st.subheader("Persistent DuckDB Model Governance Audit Trail")
        store = AuditStore(db_path=DEFAULT_AUDIT_DB)
        runs_df = store.list_runs(limit=50)
        if runs_df.empty:
            st.info(
                "No runs logged yet. Use **Log Current Run to DuckDB Audit Trail** in Tab 4 "
                "or call `POST /api/v1/stress-test/run` via the FastAPI service to record runs."
            )
        else:
            st.dataframe(runs_df, use_container_width=True, hide_index=True)
            chosen_id = st.selectbox("Inspect audit record", runs_df["run_id"].tolist())
            if chosen_id:
                record = store.get_run(chosen_id)
                if record is not None:
                    with st.expander("Full Audit Payload (Config & Result JSON)"):
                        st.json(
                            {
                                "run_id": record["run_id"],
                                "portfolio_hash": record["portfolio_hash"],
                                "config": record["config"],
                                "result": record["result"],
                            }
                        )


if __name__ == "__main__":
    main()
