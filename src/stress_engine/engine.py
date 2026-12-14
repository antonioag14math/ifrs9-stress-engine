from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .basel_capital import compute_cet1_impact, compute_rwa
from .ifrs9 import ScenarioECL, compute_scenario_ecl, prepare_portfolio
from .schemas import (
    CapitalConfig,
    MacroEquilibrium,
    MacroPath,
    ScenarioResult,
    Segment,
    StressTestConfig,
    StressTestResult,
)

BASELINE_NAME = "baseline"


def default_eba_config(
    initial_cet1: float = 1_250.0, initial_rwa: float = 10_000.0
) -> StressTestConfig:
    return StressTestConfig(
        scenarios=[
            MacroPath(
                name="Baseline",
                weight=0.50,
                gdp_growth=[0.021, 0.019, 0.018],
                unemployment_rate=[0.074, 0.073, 0.072],
                interest_rate=[0.025, 0.025, 0.025],
                hpi_growth=[0.030, 0.028, 0.025],
            ),
            MacroPath(
                name="Adverse",
                weight=0.35,
                gdp_growth=[-0.020, -0.005, 0.010],
                unemployment_rate=[0.095, 0.105, 0.100],
                interest_rate=[0.030, 0.032, 0.030],
                hpi_growth=[-0.050, -0.040, 0.000],
            ),
            MacroPath(
                name="Severe",
                weight=0.15,
                gdp_growth=[-0.045, -0.025, 0.005],
                unemployment_rate=[0.115, 0.130, 0.125],
                interest_rate=[0.035, 0.040, 0.035],
                hpi_growth=[-0.100, -0.080, -0.020],
            ),
        ],
        equilibrium=MacroEquilibrium(),
        capital=CapitalConfig(initial_cet1=initial_cet1, initial_rwa=initial_rwa),
    )


def _baseline_index(config: StressTestConfig) -> int:
    for index, scenario in enumerate(config.scenarios):
        if scenario.name.strip().lower() == BASELINE_NAME:
            return index
    weights = [scenario.weight for scenario in config.scenarios]
    return int(np.argmax(weights))


def _ecl_by_segment(segment_idx: np.ndarray, ecl: np.ndarray) -> dict[Segment, float]:
    totals = np.bincount(segment_idx, weights=ecl, minlength=len(Segment))
    return {segment: float(totals[index]) for index, segment in enumerate(Segment)}


def run_stress_test(portfolio_df: pd.DataFrame, config: StressTestConfig) -> StressTestResult:
    portfolio = prepare_portfolio(portfolio_df)

    outcomes: list[ScenarioECL] = []
    scenario_results: list[ScenarioResult] = []
    scenario_rwa: list[float] = []
    for scenario in config.scenarios:
        outcome = compute_scenario_ecl(portfolio, scenario, config)
        rwa = compute_rwa(
            outcome.pd_pit_1,
            outcome.lgd_pit_1,
            portfolio.ead,
            portfolio.maturity_years,
            portfolio.segment,
            outcome.stage,
        )
        outcomes.append(outcome)
        scenario_rwa.append(float(rwa.sum()))
        scenario_results.append(
            ScenarioResult(
                name=scenario.name,
                weight=scenario.weight,
                ecl=outcome.total_ecl,
                ecl_by_segment=_ecl_by_segment(portfolio.segment_idx, outcome.ecl),
                migration_matrix=outcome.migration_matrix.tolist(),
            )
        )

    weighted_ecl = math.fsum(
        scenario.weight * outcome.total_ecl
        for scenario, outcome in zip(config.scenarios, outcomes, strict=True)
    )
    base = _baseline_index(config)
    baseline_ecl = outcomes[base].total_ecl
    baseline_rwa = scenario_rwa[base]

    capital = config.capital
    binding_rwa = capital.initial_rwa
    binding_impact = None
    for rwa, outcome in zip(scenario_rwa, outcomes, strict=True):
        stressed_rwa = capital.initial_rwa + max(rwa - baseline_rwa, 0.0)
        impact = compute_cet1_impact(
            capital.initial_cet1,
            max(outcome.total_ecl - baseline_ecl, 0.0),
            stressed_rwa,
            capital.tax_rate,
            capital.srep_threshold,
        )
        if (
            binding_impact is None
            or impact.stressed_cet1_ratio < binding_impact.stressed_cet1_ratio
        ):
            binding_rwa, binding_impact = stressed_rwa, impact
    if binding_impact is None:
        raise ValueError("at least one scenario is required")

    return StressTestResult(
        scenarios=scenario_results,
        weighted_ecl=weighted_ecl,
        baseline_ecl=baseline_ecl,
        stressed_rwa=binding_rwa,
        stressed_cet1_ratio=binding_impact.stressed_cet1_ratio,
        srep_breached=binding_impact.srep_breached,
    )
