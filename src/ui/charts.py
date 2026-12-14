from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from stress_engine import (
    MacroEquilibrium,
    MacroPath,
    ScenarioECL,
    Segment,
    StressTestConfig,
    StressTestResult,
    compute_cet1_impact,
    compute_scenario_ecl,
    compute_systematic_factors,
    prepare_portfolio,
)

PALETTE: dict[str, str] = {
    "navy": "#0F3D6E",
    "navy_light": "#2563EB",
    "slate": "#1E293B",
    "muted": "#64748B",
    "teal": "#0D9488",
    "amber": "#D97706",
    "red": "#DC2626",
    "green": "#16A34A",
    "grid": "#E2E8F0",
    "bg": "#FFFFFF",
}

_SEGMENT_LABELS: dict[Segment, str] = {
    Segment.MORTGAGE: "Mortgage",
    Segment.SME_CORPORATE: "SME Corporate",
    Segment.CONSUMER: "Consumer",
}

_SEGMENT_COLORS: dict[Segment, str] = {
    Segment.MORTGAGE: PALETTE["navy"],
    Segment.SME_CORPORATE: PALETTE["teal"],
    Segment.CONSUMER: PALETTE["amber"],
}


def compute_stage_summary(portfolio_df: pd.DataFrame, outcome: ScenarioECL) -> pd.DataFrame:
    """Aggregate loan count, EAD, ECL, shares, and coverage ratio by IFRS 9 stage."""
    ead = portfolio_df["ead"].to_numpy(dtype=np.float64)
    total_ead = float(ead.sum())
    total_ecl = float(outcome.ecl.sum())

    rows: list[dict[str, object]] = []
    for stage in (1, 2, 3):
        mask = outcome.stage == stage
        stage_ead = float(ead[mask].sum())
        stage_ecl = float(outcome.ecl[mask].sum())
        rows.append(
            {
                "stage": f"Stage {stage}",
                "loan_count": int(mask.sum()),
                "ead_eur": stage_ead,
                "ead_share": stage_ead / total_ead if total_ead > 0.0 else 0.0,
                "ecl_eur": stage_ecl,
                "ecl_share": stage_ecl / total_ecl if total_ecl > 0.0 else 0.0,
                "coverage_ratio": stage_ecl / stage_ead if stage_ead > 0.0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def build_loan_explorer_df(portfolio_df: pd.DataFrame, outcome: ScenarioECL) -> pd.DataFrame:
    """Build a loan-level table combining tape attributes and stressed IFRS 9 metrics."""
    country = (
        portfolio_df["country"].astype(str).to_numpy()
        if "country" in portfolio_df.columns
        else np.full(len(portfolio_df), "UNKNOWN")
    )
    book = prepare_portfolio(portfolio_df)
    frame = pd.DataFrame(
        {
            "loan_id": book.loan_id,
            "segment": book.segment,
            "country": country,
            "ead_eur": book.ead,
            "pd_ttc": book.pd_ttc,
            "lgd_ttc": book.lgd_ttc,
            "dpd": book.dpd.astype(int),
            "initial_stage": book.initial_stage.astype(int),
            "stressed_stage": outcome.stage.astype(int),
            "pd_pit_1": outcome.pd_pit_1,
            "lgd_pit_1": outcome.lgd_pit_1,
            "stressed_ecl_eur": outcome.ecl,
        }
    )
    return frame.sort_values("stressed_ecl_eur", ascending=False).reset_index(drop=True)


def compute_cet1_waterfall_components(
    initial_cet1: float,
    initial_rwa: float,
    delta_ecl: float,
    stressed_rwa: float,
    tax_rate: float,
    srep_threshold: float,
) -> dict[str, float]:
    """Decompose stressed CET1 ratio change into post-tax ECL and RWA inflation bridges."""
    impact = compute_cet1_impact(
        initial_cet1=initial_cet1,
        delta_ecl=delta_ecl,
        stressed_rwa=stressed_rwa,
        tax_rate=tax_rate,
        srep_threshold=srep_threshold,
    )
    initial_ratio = initial_cet1 / initial_rwa
    after_ecl_ratio = impact.stressed_cet1 / initial_rwa
    ecl_impact = after_ecl_ratio - initial_ratio
    rwa_impact = impact.stressed_cet1_ratio - after_ecl_ratio
    return {
        "initial_ratio": initial_ratio,
        "ecl_impact": ecl_impact,
        "rwa_impact": rwa_impact,
        "stressed_ratio": impact.stressed_cet1_ratio,
        "srep_threshold": srep_threshold,
    }


def build_cet1_waterfall_figure(
    initial_cet1: float,
    initial_rwa: float,
    delta_ecl: float,
    stressed_rwa: float,
    tax_rate: float,
    srep_threshold: float,
) -> go.Figure:
    """Create a Plotly CET1 capital ratio waterfall chart with SREP/MDA threshold."""
    comp = compute_cet1_waterfall_components(
        initial_cet1=initial_cet1,
        initial_rwa=initial_rwa,
        delta_ecl=delta_ecl,
        stressed_rwa=stressed_rwa,
        tax_rate=tax_rate,
        srep_threshold=srep_threshold,
    )
    values_pct = [
        comp["initial_ratio"] * 100.0,
        comp["ecl_impact"] * 100.0,
        comp["rwa_impact"] * 100.0,
        comp["stressed_ratio"] * 100.0,
    ]
    labels = [
        f"{values_pct[0]:.2f}%",
        f"{values_pct[1]:+.2f} pp",
        f"{values_pct[2]:+.2f} pp",
        f"{values_pct[3]:.2f}%",
    ]
    total_color = (
        PALETTE["red"]
        if comp["stressed_ratio"] < comp["srep_threshold"]
        else PALETTE["green"]
    )

    fig = go.Figure(
        go.Waterfall(
            name="CET1 Bridge",
            orientation="v",
            measure=["absolute", "relative", "relative", "total"],
            x=[
                "Initial CET1",
                "Post-Tax ECL Shock",
                "RWA Inflation",
                "Stressed CET1",
            ],
            y=values_pct,
            text=labels,
            textposition="outside",
            connector={"line": {"color": PALETTE["muted"], "width": 1.2, "dash": "dot"}},
            increasing={"marker": {"color": PALETTE["teal"]}},
            decreasing={"marker": {"color": PALETTE["amber"]}},
            totals={"marker": {"color": total_color}},
        )
    )
    fig.add_hline(
        y=srep_threshold * 100.0,
        line_dash="dash",
        line_color=PALETTE["red"],
        line_width=2,
        annotation_text=f"SREP / MDA Threshold ({srep_threshold * 100.0:.2f}%)",
        annotation_position="top right",
        annotation_font_color=PALETTE["red"],
    )
    fig.update_layout(
        title="CET1 Capital Ratio Waterfall (Binding Stress Scenario)",
        yaxis_title="CET1 Ratio (%)",
        showlegend=False,
        plot_bgcolor=PALETTE["bg"],
        paper_bgcolor=PALETTE["bg"],
        margin={"l": 40, "r": 25, "t": 55, "b": 40},
        yaxis={"gridcolor": PALETTE["grid"], "zeroline": True, "zerolinecolor": PALETTE["muted"]},
    )
    return fig


def build_scenario_ecl_figure(result: StressTestResult) -> go.Figure:
    """Create a stacked bar chart of ECL by scenario and portfolio segment."""
    names = [s.name for s in result.scenarios]
    fig = go.Figure()
    for seg in Segment:
        seg_vals = [s.ecl_by_segment.get(seg, 0.0) / 1e6 for s in result.scenarios]
        fig.add_trace(
            go.Bar(
                name=_SEGMENT_LABELS[seg],
                x=names,
                y=seg_vals,
                marker_color=_SEGMENT_COLORS[seg],
                hovertemplate="%{x} — " + _SEGMENT_LABELS[seg] + ": €%{y:,.2f}M<extra></extra>",
            )
        )
    fig.add_hline(
        y=result.weighted_ecl / 1e6,
        line_dash="dash",
        line_color=PALETTE["red"],
        line_width=2,
        annotation_text=f"Prob.-Weighted ECL: €{result.weighted_ecl / 1e6:,.2f}M",
        annotation_position="top left",
        annotation_font_color=PALETTE["red"],
    )
    fig.update_layout(
        title="IFRS 9 Expected Credit Loss by Scenario & Segment",
        barmode="stack",
        yaxis_title="ECL (€ Millions)",
        plot_bgcolor=PALETTE["bg"],
        paper_bgcolor=PALETTE["bg"],
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        margin={"l": 40, "r": 25, "t": 65, "b": 40},
        yaxis={"gridcolor": PALETTE["grid"]},
    )
    return fig


def build_migration_heatmap(
    migration_matrix: list[list[float]], scenario_name: str
) -> go.Figure:
    """Render the 3x3 IFRS 9 stage transition matrix as an annotated Plotly heatmap."""
    z_pct = np.asarray(migration_matrix, dtype=np.float64) * 100.0
    text = [[f"{val:.1f}%" for val in row] for row in z_pct]
    x_labels = ["Stage 1 (12m)", "Stage 2 (Lifetime)", "Stage 3 (Default)"]
    y_labels = ["Initial Stage 1", "Initial Stage 2", "Initial Stage 3"]

    fig = go.Figure(
        go.Heatmap(
            z=z_pct,
            x=x_labels,
            y=y_labels,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 13},
            colorscale=[[0.0, "#F8FAFC"], [0.5, "#93C5FD"], [1.0, "#0F3D6E"]],
            zmin=0.0,
            zmax=100.0,
            colorbar={"title": "Share (%)"},
            hovertemplate="%{y} → %{x}: %{z:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"IFRS 9 Stage Migration Matrix ({scenario_name})",
        yaxis={"autorange": "reversed"},
        plot_bgcolor=PALETTE["bg"],
        paper_bgcolor=PALETTE["bg"],
        margin={"l": 40, "r": 25, "t": 55, "b": 40},
    )
    return fig


def build_stage_breakdown_figure(stage_summary: pd.DataFrame, scenario_name: str) -> go.Figure:
    """Compare EAD share vs. ECL share across IFRS 9 stages."""
    stages = stage_summary["stage"].tolist()
    ead_share = (stage_summary["ead_share"] * 100.0).tolist()
    ecl_share = (stage_summary["ecl_share"] * 100.0).tolist()

    fig = go.Figure(
        data=[
            go.Bar(
                name="EAD Share (%)",
                x=stages,
                y=ead_share,
                marker_color=PALETTE["navy"],
                text=[f"{v:.1f}%" for v in ead_share],
                textposition="outside",
            ),
            go.Bar(
                name="ECL Share (%)",
                x=stages,
                y=ecl_share,
                marker_color=PALETTE["amber"],
                text=[f"{v:.1f}%" for v in ecl_share],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        title=f"EAD vs. ECL Concentration by IFRS 9 Stage ({scenario_name})",
        barmode="group",
        yaxis_title="Portfolio Share (%)",
        plot_bgcolor=PALETTE["bg"],
        paper_bgcolor=PALETTE["bg"],
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        margin={"l": 40, "r": 25, "t": 65, "b": 40},
        yaxis={"gridcolor": PALETTE["grid"], "range": [0, 112]},
    )
    return fig


def compute_convexity_curve(
    portfolio_df: pd.DataFrame,
    config: StressTestConfig,
    deltas: np.ndarray | None = None,
) -> pd.DataFrame:
    """Sweep symmetric macro shocks around equilibrium to illustrate Jensen's Inequality."""
    book = prepare_portfolio(portfolio_df)
    eq: MacroEquilibrium = config.equilibrium
    horizon = config.horizon
    grid = (
        np.linspace(-0.045, 0.030, 16)
        if deltas is None
        else np.asarray(deltas, dtype=np.float64)
    )

    rows: list[dict[str, float]] = []
    for delta in grid:
        path = MacroPath(
            name=f"shock_{delta:+.4f}",
            weight=1.0,
            gdp_growth=[eq.gdp_growth + float(delta)] * horizon,
            unemployment_rate=[eq.unemployment_rate - float(delta)] * horizon,
            interest_rate=[eq.interest_rate - float(delta)] * horizon,
            hpi_growth=[eq.hpi_growth + float(delta)] * horizon,
        )
        factors = compute_systematic_factors(path, eq)
        mean_z = float(np.mean([factors[seg][0] for seg in Segment]))
        outcome = compute_scenario_ecl(book, path, config)
        rows.append(
            {
                "macro_delta": float(delta),
                "mean_z": mean_z,
                "ecl_eur": outcome.total_ecl,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_z").reset_index(drop=True)


def build_convexity_figure(
    curve_df: pd.DataFrame,
    equilibrium_ecl: float,
    symmetric_weighted_ecl: float,
    z_band: float,
) -> go.Figure:
    """Plot Portfolio ECL vs. systematic credit factor Z showing Jensen's convexity uplift."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curve_df["mean_z"],
            y=curve_df["ecl_eur"] / 1e6,
            mode="lines+markers",
            name="Portfolio ECL(Z)",
            line={"color": PALETTE["navy"], "width": 3},
            marker={"size": 6},
            hovertemplate="Z = %{x:.2f}σ<br>ECL = €%{y:,.2f}M<extra></extra>",
        )
    )

    neg_ecl = float(np.interp(-z_band, curve_df["mean_z"], curve_df["ecl_eur"]))
    pos_ecl = float(np.interp(+z_band, curve_df["mean_z"], curve_df["ecl_eur"]))
    fig.add_trace(
        go.Scatter(
            x=[-z_band, +z_band],
            y=[neg_ecl / 1e6, pos_ecl / 1e6],
            mode="lines+markers",
            name=f"Symmetric Chord (±{z_band:.1f}σ)",
            line={"color": PALETTE["amber"], "width": 2, "dash": "dash"},
            marker={"size": 8, "symbol": "diamond"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0],
            y=[equilibrium_ecl / 1e6],
            mode="markers",
            name="Point-Estimate ECL (Z = 0)",
            marker={"color": PALETTE["teal"], "size": 12, "symbol": "circle"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0],
            y=[symmetric_weighted_ecl / 1e6],
            mode="markers",
            name="50/50 Weighted ECL (Jensen)",
            marker={"color": PALETTE["red"], "size": 13, "symbol": "star"},
        )
    )
    fig.update_layout(
        title="IFRS 9 Non-Linearity & Jensen's Inequality (Recession ← Z → Expansion)",
        xaxis_title="Mean Systematic Credit Factor Z (σ)",
        yaxis_title="Portfolio ECL (€ Millions)",
        plot_bgcolor=PALETTE["bg"],
        paper_bgcolor=PALETTE["bg"],
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        margin={"l": 40, "r": 25, "t": 65, "b": 40},
        xaxis={"gridcolor": PALETTE["grid"], "zeroline": True, "zerolinecolor": PALETTE["muted"]},
        yaxis={"gridcolor": PALETTE["grid"]},
    )
    return fig


__all__ = [
    "PALETTE",
    "build_cet1_waterfall_figure",
    "build_convexity_figure",
    "build_loan_explorer_df",
    "build_migration_heatmap",
    "build_scenario_ecl_figure",
    "build_stage_breakdown_figure",
    "compute_cet1_waterfall_components",
    "compute_convexity_curve",
    "compute_stage_summary",
]
