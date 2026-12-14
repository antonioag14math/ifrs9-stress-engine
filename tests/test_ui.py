from __future__ import annotations

import importlib
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from stress_engine import (
    compute_scenario_ecl,
    default_eba_config,
    generate_european_portfolio,
    run_stress_test,
)
from ui.charts import (
    build_cet1_waterfall_figure,
    build_convexity_figure,
    build_loan_explorer_df,
    build_migration_heatmap,
    build_scenario_ecl_figure,
    build_stage_breakdown_figure,
    compute_cet1_waterfall_components,
    compute_convexity_curve,
    compute_stage_summary,
)


def test_cet1_waterfall_components_reconcile_exactly() -> None:
    comp = compute_cet1_waterfall_components(
        initial_cet1=145.0,
        initial_rwa=1_000.0,
        delta_ecl=40.0,
        stressed_rwa=1_250.0,
        tax_rate=0.25,
        srep_threshold=0.105,
    )
    reconstructed = comp["initial_ratio"] + comp["ecl_impact"] + comp["rwa_impact"]
    assert reconstructed == pytest.approx(comp["stressed_ratio"], abs=1e-12)
    assert comp["ecl_impact"] < 0.0
    assert comp["rwa_impact"] < 0.0

    fig = build_cet1_waterfall_figure(
        initial_cet1=145.0,
        initial_rwa=1_000.0,
        delta_ecl=40.0,
        stressed_rwa=1_250.0,
        tax_rate=0.25,
        srep_threshold=0.105,
    )
    assert len(fig.data) == 1
    assert fig.data[0].type == "waterfall"


def test_all_ui_charts_and_tables_build_cleanly() -> None:
    portfolio = generate_european_portfolio(n_loans=400, seed=42)
    total_ead = float(portfolio["ead"].sum())
    config = default_eba_config(initial_cet1=0.145 * total_ead, initial_rwa=total_ead)
    result = run_stress_test(portfolio, config)

    worst = max(result.scenarios, key=lambda s: s.ecl)
    worst_path = next(s for s in config.scenarios if s.name == worst.name)
    outcome = compute_scenario_ecl(portfolio, worst_path, config)

    scen_fig = build_scenario_ecl_figure(result)
    assert len(scen_fig.data) == 3

    heat_fig = build_migration_heatmap(worst.migration_matrix, worst.name)
    assert len(heat_fig.data) == 1
    assert np.asarray(heat_fig.data[0].z).shape == (3, 3)

    stage_df = compute_stage_summary(portfolio, outcome)
    assert math.fsum(stage_df["ead_share"]) == pytest.approx(1.0, abs=1e-9)
    assert math.fsum(stage_df["ecl_share"]) == pytest.approx(1.0, abs=1e-9)
    stage_fig = build_stage_breakdown_figure(stage_df, worst.name)
    assert len(stage_fig.data) == 2

    loan_df = build_loan_explorer_df(portfolio, outcome)
    assert len(loan_df) == 400
    assert loan_df["stressed_ecl_eur"].is_monotonic_decreasing


def test_convexity_curve_demonstrates_jensen_inequality() -> None:
    portfolio = generate_european_portfolio(n_loans=300, seed=7)
    total_ead = float(portfolio["ead"].sum())
    config = default_eba_config(initial_cet1=0.145 * total_ead, initial_rwa=total_ead)

    curve_df = compute_convexity_curve(portfolio, config, deltas=np.linspace(-0.03, 0.03, 9))
    assert len(curve_df) == 9
    assert curve_df["mean_z"].is_monotonic_increasing
    assert curve_df["ecl_eur"].is_monotonic_decreasing

    eq_ecl = float(np.interp(0.0, curve_df["mean_z"], curve_df["ecl_eur"]))
    z_band = 1.0
    neg_ecl = float(np.interp(-z_band, curve_df["mean_z"], curve_df["ecl_eur"]))
    pos_ecl = float(np.interp(+z_band, curve_df["mean_z"], curve_df["ecl_eur"]))
    sym_weighted = 0.5 * (neg_ecl + pos_ecl)
    assert sym_weighted > eq_ecl

    fig = build_convexity_figure(curve_df, eq_ecl, sym_weighted, z_band)
    assert len(fig.data) == 4


def test_streamlit_entrypoints_import_cleanly() -> None:
    app_module = importlib.import_module("ui.app")
    assert callable(app_module.main)

    root_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    spec = importlib.util.spec_from_file_location("streamlit_app", root_path)
    assert spec is not None and spec.loader is not None
    root_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(root_module)
    assert callable(root_module.main)
