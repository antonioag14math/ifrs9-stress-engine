from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from scipy.special import ndtr, ndtri

from stress_engine import (
    MacroEquilibrium,
    MacroPath,
    Segment,
    StressTestConfig,
    basel_asset_correlation,
    compute_cet1_impact,
    compute_scenario_ecl,
    compute_systematic_factors,
    default_eba_config,
    frye_jacobs_lgd,
    run_stress_test,
    vasicek_pit_pd,
)

SCENARIO_NAMES = ("Baseline", "Adverse", "Severe")
PD_GRID = np.geomspace(1e-5, 0.9, 40)
RHO_GRID = np.array([0.03, 0.12, 0.15, 0.24])
LGD_GRID = np.linspace(0.01, 0.99, 25)


def _make_portfolio(size: int, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    segments = np.array([segment.value for segment in Segment])
    pd_ttc = np.clip(rng.lognormal(-4.0, 0.8, size), 5e-4, 0.30)
    dpd = rng.choice([0, 0, 0, 0, 15, 35, 60, 95, 150], size)
    return pd.DataFrame(
        {
            "loan_id": np.arange(size),
            "segment": segments[np.arange(size) % len(segments)],
            "ead": rng.lognormal(10.0, 0.9, size),
            "pd_origination": pd_ttc * rng.uniform(0.7, 1.1, size),
            "pd_ttc": pd_ttc,
            "lgd_ttc": rng.uniform(0.15, 0.50, size),
            "eir": rng.uniform(0.02, 0.09, size),
            "maturity_years": rng.uniform(0.5, 20.0, size),
            "dpd": dpd,
            "is_default": rng.random(size) < 0.01,
        }
    )


def _loan(**overrides: object) -> pd.DataFrame:
    row: dict[str, object] = {
        "loan_id": "L1",
        "segment": Segment.MORTGAGE.value,
        "ead": 100_000.0,
        "pd_origination": 0.01,
        "pd_ttc": 0.01,
        "lgd_ttc": 0.30,
        "eir": 0.04,
        "maturity_years": 1.0,
        "dpd": 0,
        "is_default": False,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def _initial_stage(portfolio: pd.DataFrame) -> np.ndarray:
    dpd = portfolio["dpd"].to_numpy()
    is_default = portfolio["is_default"].to_numpy(dtype=bool)
    return np.where((dpd >= 90) | is_default, 3, np.where(dpd >= 30, 2, 1))


def _scenario(config: StressTestConfig, name: str) -> MacroPath:
    return next(scenario for scenario in config.scenarios if scenario.name == name)


def _cet1_ratio(portfolio: pd.DataFrame, config: StressTestConfig, name: str) -> float:
    baseline = _scenario(config, "Baseline")
    if name == "Baseline":
        scenarios = [baseline.model_copy(update={"weight": 1.0})]
    else:
        target = _scenario(config, name)
        scenarios = [
            baseline.model_copy(update={"weight": 0.5}),
            target.model_copy(update={"weight": 0.5}),
        ]
    sub_config = StressTestConfig(
        scenarios=scenarios, equilibrium=config.equilibrium, capital=config.capital
    )
    return run_stress_test(portfolio, sub_config).stressed_cet1_ratio


def _shifted_path(name: str, weight: float, sign: int, delta: float) -> MacroPath:
    eq = MacroEquilibrium()
    horizon = 3
    return MacroPath(
        name=name,
        weight=weight,
        gdp_growth=[eq.gdp_growth + sign * delta] * horizon,
        unemployment_rate=[eq.unemployment_rate - sign * delta] * horizon,
        interest_rate=[eq.interest_rate - sign * delta] * horizon,
        hpi_growth=[eq.hpi_growth + sign * delta] * horizon,
    )


@pytest.fixture(scope="module")
def portfolio() -> pd.DataFrame:
    return _make_portfolio(2_500)


@pytest.fixture(scope="module")
def config(portfolio: pd.DataFrame) -> StressTestConfig:
    total_ead = float(portfolio["ead"].sum())
    return default_eba_config(initial_cet1=0.125 * total_ead, initial_rwa=total_ead)


def test_portfolio_fixture_covers_all_segments_and_initial_stages(portfolio: pd.DataFrame) -> None:
    assert set(portfolio["segment"]) == {segment.value for segment in Segment}
    assert set(_initial_stage(portfolio)) == {1, 2, 3}


def test_ecl_and_cet1_ratio_are_monotone_in_scenario_severity(
    portfolio: pd.DataFrame, config: StressTestConfig
) -> None:
    result = run_stress_test(portfolio, config)
    ecl = {scenario.name: scenario.ecl for scenario in result.scenarios}
    assert ecl["Severe"] > ecl["Adverse"] > ecl["Baseline"]

    ratios = {name: _cet1_ratio(portfolio, config, name) for name in SCENARIO_NAMES}
    assert ratios["Severe"] < ratios["Adverse"] < ratios["Baseline"]
    assert result.stressed_cet1_ratio == pytest.approx(ratios["Severe"], rel=1e-12)


def test_vasicek_zero_factor_matches_closed_form_conditional_pd() -> None:
    pit = vasicek_pit_pd(PD_GRID[:, None], np.zeros(1), RHO_GRID[None, :])
    expected = ndtr(ndtri(PD_GRID)[:, None] / np.sqrt(1.0 - RHO_GRID)[None, :])
    np.testing.assert_allclose(pit, expected, rtol=0.0, atol=1e-10)


def test_vasicek_is_ttc_consistent_in_expectation_over_the_systematic_factor() -> None:
    nodes, weights = np.polynomial.hermite_e.hermegauss(256)
    weights = weights / weights.sum()
    pit = vasicek_pit_pd(PD_GRID[:, None, None], nodes[None, None, :], RHO_GRID[None, :, None])
    expected_pd = pit @ weights
    np.testing.assert_allclose(
        expected_pd, np.broadcast_to(PD_GRID[:, None], expected_pd.shape), rtol=0.0, atol=1e-10
    )


@pytest.mark.xfail(
    strict=True,
    reason="With the one-factor Vasicek formula, Z=0 gives Phi(Phi^-1(PD)/sqrt(1-rho)) != PD_TTC.",
)
def test_vasicek_zero_factor_equals_ttc_literal() -> None:
    pit = vasicek_pit_pd(PD_GRID[:, None], np.zeros(1), RHO_GRID[None, :])
    np.testing.assert_allclose(
        pit, np.broadcast_to(PD_GRID[:, None], pit.shape), rtol=0.0, atol=1e-10
    )


def test_vasicek_negative_factor_raises_pd() -> None:
    pd_ttc = PD_GRID[:, None]
    rho = RHO_GRID[None, :]
    pit_neutral = vasicek_pit_pd(pd_ttc, np.zeros(1), rho)
    assert np.all(vasicek_pit_pd(pd_ttc, np.array([-0.25]), rho) > pit_neutral)
    assert np.all(vasicek_pit_pd(pd_ttc, np.array([-2.0]), rho) > pd_ttc)

    z_grid = np.linspace(-3.0, 3.0, 61)
    pit_path = vasicek_pit_pd(pd_ttc[:, :, None], z_grid, rho[:, :, None])
    assert np.all(np.diff(pit_path, axis=-1) < 0.0)


def test_frye_jacobs_is_bounded_under_extreme_shock() -> None:
    lgd_ttc = np.concatenate([[0.0, 1.0], LGD_GRID])[None, :, None]
    pd_ttc = np.concatenate([[0.0, 1.0], PD_GRID])[:, None, None]
    pd_pit = vasicek_pit_pd(pd_ttc, np.array([-5.0]), RHO_GRID[None, None, :])
    lgd_pit = frye_jacobs_lgd(lgd_ttc, pd_ttc, pd_pit)
    assert np.all(np.isfinite(lgd_pit))
    assert np.all(lgd_pit > 0.0)
    assert np.all(lgd_pit < 1.0)


def test_frye_jacobs_exceeds_ttc_under_extreme_shock() -> None:
    lgd_ttc = LGD_GRID[None, :, None]
    pd_ttc = PD_GRID[:, None, None]
    pd_pit = vasicek_pit_pd(pd_ttc, np.array([-5.0]), RHO_GRID[None, None, :])
    lgd_pit = frye_jacobs_lgd(lgd_ttc, pd_ttc, pd_pit)
    assert np.all(lgd_pit > lgd_ttc)
    assert np.all(lgd_pit < 1.0)


def test_frye_jacobs_output_is_strictly_inside_unit_interval_for_arbitrary_inputs() -> None:
    extremes = np.array([0.0, 1e-12, 0.5, 1.0 - 1e-12, 1.0])
    lgd_ttc = extremes[:, None, None]
    pd_ttc = extremes[None, :, None]
    pd_pit = extremes[None, None, :]
    lgd_pit = frye_jacobs_lgd(lgd_ttc, pd_ttc, pd_pit)
    assert np.all(np.isfinite(lgd_pit))
    assert np.all(lgd_pit > 0.0)
    assert np.all(lgd_pit < 1.0)


def _reference_stage_and_ecl(
    loan: Any, scenario: MacroPath, config: StressTestConfig
) -> tuple[int, float]:
    segment = Segment(loan.segment)
    z = compute_systematic_factors(scenario, config.equilibrium)[segment]
    rho = float(basel_asset_correlation(np.array([loan.pd_ttc]), loan.segment)[0])
    horizon = scenario.horizon
    pit = [
        float(ndtr((ndtri(loan.pd_ttc) - math.sqrt(rho) * z[t]) / math.sqrt(1.0 - rho)))
        for t in range(horizon)
    ]
    lgd = [
        float(ndtr(ndtri(loan.lgd_ttc) + ndtri(pit[t]) - ndtri(loan.pd_ttc)))
        for t in range(horizon)
    ]
    if loan.dpd >= 90 or loan.is_default:
        return 3, lgd[0] * loan.ead
    sicr = (
        loan.dpd >= 30
        or pit[0] / loan.pd_origination >= config.sicr_pd_ratio
        or pit[0] - loan.pd_origination >= config.sicr_pd_abs_diff
    )
    if not sicr:
        return 1, pit[0] * lgd[0] * loan.ead / (1.0 + loan.eir)
    horizon_cap = min(math.ceil(loan.maturity_years), horizon)
    ecl = 0.0
    survival = 1.0
    for t in range(1, horizon_cap + 1):
        ead_t = loan.ead * max(1.0 - (t - 1) / loan.maturity_years, 0.0)
        ecl += survival * pit[t - 1] * lgd[t - 1] * ead_t / (1.0 + loan.eir) ** t
        survival *= 1.0 - pit[t - 1]
    return 2, ecl


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_stage_and_ecl_match_scalar_reference_implementation(
    portfolio: pd.DataFrame, config: StressTestConfig, name: str
) -> None:
    scenario = _scenario(config, name)
    sample = portfolio.head(150)
    outcome = compute_scenario_ecl(sample, scenario, config)
    for position, loan in enumerate(sample.itertuples(index=False)):
        stage, ecl = _reference_stage_and_ecl(loan, scenario, config)
        assert outcome.stage[position] == stage
        assert outcome.ecl[position] == pytest.approx(ecl, rel=1e-10)
    if name == "Baseline":
        assert set(outcome.stage) == {1, 2, 3}


@pytest.mark.parametrize("delta", [0.01, 0.02, 0.03])
def test_probability_weighted_ecl_exceeds_equilibrium_ecl_jensen(
    portfolio: pd.DataFrame, config: StressTestConfig, delta: float
) -> None:
    equilibrium_path = _shifted_path("Baseline", 0.0, 0, delta)
    up_path = _shifted_path("Up", 0.5, +1, delta)
    down_path = _shifted_path("Down", 0.5, -1, delta)

    factors_up = compute_systematic_factors(up_path, config.equilibrium)
    factors_down = compute_systematic_factors(down_path, config.equilibrium)
    factors_mid = compute_systematic_factors(equilibrium_path, config.equilibrium)
    for segment in Segment:
        np.testing.assert_allclose(factors_up[segment], -factors_down[segment], atol=1e-12)
        np.testing.assert_allclose(factors_mid[segment], 0.0, atol=1e-12)

    stress_config = StressTestConfig(
        scenarios=[equilibrium_path, up_path, down_path],
        equilibrium=config.equilibrium,
        capital=config.capital,
    )
    result = run_stress_test(portfolio, stress_config)
    equilibrium_ecl = compute_scenario_ecl(portfolio, equilibrium_path, stress_config).total_ecl

    explicit_weighted = math.fsum(s.weight * s.ecl for s in result.scenarios)
    assert result.weighted_ecl == pytest.approx(explicit_weighted, rel=1e-12)
    assert result.baseline_ecl == pytest.approx(equilibrium_ecl, rel=1e-12)
    assert result.weighted_ecl > equilibrium_ecl
    assert result.convexity_uplift > 0.0


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_stage_partition_preserves_total_ead_and_ecl(
    portfolio: pd.DataFrame, config: StressTestConfig, name: str
) -> None:
    outcome = compute_scenario_ecl(portfolio, _scenario(config, name), config)
    ead = portfolio["ead"].to_numpy()
    stages = (1, 2, 3)

    assert set(np.unique(outcome.stage)) <= set(stages)
    assert len(np.unique(outcome.stage)) >= 2

    ead_by_stage = [math.fsum(ead[outcome.stage == stage]) for stage in stages]
    ecl_by_stage = [math.fsum(outcome.ecl[outcome.stage == stage]) for stage in stages]
    assert math.fsum(ead_by_stage) == pytest.approx(math.fsum(ead), rel=0.0, abs=1e-6)
    assert math.fsum(ecl_by_stage) == pytest.approx(math.fsum(outcome.ecl), rel=0.0, abs=1e-6)
    assert outcome.total_ecl == pytest.approx(math.fsum(outcome.ecl), rel=0.0, abs=1e-6)


def test_segment_breakdown_adds_up_to_scenario_ecl(
    portfolio: pd.DataFrame, config: StressTestConfig
) -> None:
    result = run_stress_test(portfolio, config)
    for scenario in result.scenarios:
        assert set(scenario.ecl_by_segment) == set(Segment)
        assert math.fsum(scenario.ecl_by_segment.values()) == pytest.approx(
            scenario.ecl, rel=0.0, abs=1e-6
        )


@pytest.mark.parametrize("index", range(len(SCENARIO_NAMES)))
def test_migration_matrix_rows_are_normalised_and_match_stage_counts(
    portfolio: pd.DataFrame, config: StressTestConfig, index: int
) -> None:
    scenario = config.scenarios[index]
    matrix = np.asarray(run_stress_test(portfolio, config).scenarios[index].migration_matrix)
    initial = _initial_stage(portfolio)
    final = compute_scenario_ecl(portfolio, scenario, config).stage

    assert matrix.shape == (3, 3)
    for stage in (1, 2, 3):
        row = matrix[stage - 1]
        in_stage = initial == stage
        if in_stage.any():
            assert math.fsum(row) == pytest.approx(1.0, rel=0.0, abs=1e-9)
            expected = np.bincount(final[in_stage], minlength=4)[1:] / in_stage.sum()
            np.testing.assert_allclose(row, expected, rtol=0.0, atol=1e-12)
        else:
            assert np.all(row == 0.0)


def test_migration_matrix_rows_without_loans_are_zero(
    portfolio: pd.DataFrame, config: StressTestConfig
) -> None:
    performing = portfolio[(portfolio["dpd"] < 30) & ~portfolio["is_default"]]
    matrix = np.asarray(run_stress_test(performing, config).scenarios[0].migration_matrix)
    assert math.fsum(matrix[0]) == pytest.approx(1.0, rel=0.0, abs=1e-9)
    assert np.all(matrix[1:] == 0.0)


def test_cet1_impact_applies_tax_shield_and_srep_threshold() -> None:
    impact = compute_cet1_impact(
        initial_cet1=1_000.0,
        delta_ecl=100.0,
        stressed_rwa=8_000.0,
        tax_rate=0.25,
        srep_threshold=0.105,
    )
    assert impact.stressed_cet1 == pytest.approx(925.0, abs=1e-9)
    assert impact.stressed_cet1_ratio == pytest.approx(925.0 / 8_000.0, abs=1e-12)
    assert impact.srep_breached is False

    breached = compute_cet1_impact(1_000.0, 400.0, 8_000.0, 0.25, 0.105)
    assert breached.stressed_cet1_ratio == pytest.approx(700.0 / 8_000.0, abs=1e-12)
    assert breached.srep_breached is True


def test_empty_portfolio_raises_value_error(
    portfolio: pd.DataFrame, config: StressTestConfig
) -> None:
    with pytest.raises(ValueError, match="empty"):
        run_stress_test(portfolio.iloc[0:0], config)
    with pytest.raises(ValueError, match="missing required columns"):
        run_stress_test(pd.DataFrame(), config)


def test_scenario_weights_not_summing_to_one_raise_pydantic_error(
    config: StressTestConfig,
) -> None:
    baseline, adverse, _ = config.scenarios
    with pytest.raises(ValidationError, match="sum to 1.0"):
        StressTestConfig(
            scenarios=[
                baseline.model_copy(update={"weight": 0.5}),
                adverse.model_copy(update={"weight": 0.4}),
            ],
            capital=config.capital,
        )


@pytest.mark.parametrize(("excess", "valid"), [(5e-7, True), (2e-6, False)])
def test_scenario_weight_tolerance_boundary(
    config: StressTestConfig, excess: float, valid: bool
) -> None:
    baseline, adverse, _ = config.scenarios
    scenarios = [
        baseline.model_copy(update={"weight": 0.5}),
        adverse.model_copy(update={"weight": 0.5 + excess}),
    ]
    if valid:
        assert StressTestConfig(scenarios=scenarios, capital=config.capital).horizon == 3
    else:
        with pytest.raises(ValidationError):
            StressTestConfig(scenarios=scenarios, capital=config.capital)


@pytest.mark.parametrize("segment", [segment.value for segment in Segment])
@pytest.mark.parametrize(("dpd", "is_default"), [(120, False), (0, True)])
def test_defaulted_loan_is_stage_3_with_ecl_equal_to_lgd_times_ead(
    config: StressTestConfig, segment: str, dpd: int, is_default: bool
) -> None:
    scenario = _scenario(config, "Adverse")
    loan = _loan(segment=segment, maturity_years=1.0, dpd=dpd, is_default=is_default)
    outcome = compute_scenario_ecl(loan, scenario, config)

    factors = compute_systematic_factors(scenario, config.equilibrium)[Segment(segment)]
    pd_ttc = np.array([0.01])
    rho = basel_asset_correlation(pd_ttc, segment)
    pd_pit = vasicek_pit_pd(pd_ttc, factors[:1], rho)
    lgd_pit = frye_jacobs_lgd(np.array([0.30]), pd_ttc, pd_pit)

    assert outcome.stage.tolist() == [3]
    assert outcome.lgd_pit_1[0] == pytest.approx(lgd_pit[0], rel=1e-12)
    assert outcome.ecl[0] == pytest.approx(outcome.lgd_pit_1[0] * 100_000.0, rel=1e-12)
    assert outcome.migration_matrix[2].tolist() == [0.0, 0.0, 1.0]

    result = run_stress_test(loan, config)
    assert result.stressed_rwa == pytest.approx(config.capital.initial_rwa, rel=1e-12)
