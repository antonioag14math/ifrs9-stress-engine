from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from stress_engine import (
    AuditStore,
    PortfolioValidationError,
    Segment,
    compute_portfolio_hash,
    default_eba_config,
    generate_european_portfolio,
    load_portfolio_csv,
    run_stress_test,
    validate_portfolio_df,
)


def test_generate_european_portfolio_is_deterministic_and_realistic() -> None:
    df1 = generate_european_portfolio(n_loans=1_000, seed=42)
    df2 = generate_european_portfolio(n_loans=1_000, seed=42)
    pd.testing.assert_frame_equal(df1, df2)

    assert len(df1) == 1_000
    assert set(df1["segment"]) == {segment.value for segment in Segment}
    assert set(df1["country"]) == {"ES", "DE", "FR", "IT"}
    assert set(df1["initial_stage"]) == {1, 2, 3}

    cleaned = validate_portfolio_df(df1)
    assert len(cleaned) == 1_000


@pytest.mark.parametrize("bad_n", [0, -10])
def test_generate_european_portfolio_rejects_non_positive_size(bad_n: int) -> None:
    with pytest.raises(ValueError, match="n_loans"):
        generate_european_portfolio(n_loans=bad_n)


def test_load_portfolio_csv_handles_missing_optional_columns(tmp_path: Path) -> None:
    base = generate_european_portfolio(n_loans=200, seed=7)
    minimal = base.drop(columns=["country", "initial_stage"])
    csv_path = tmp_path / "minimal.csv"
    minimal.to_csv(csv_path, index=False)

    loaded = load_portfolio_csv(csv_path)
    assert (loaded["country"] == "UNKNOWN").all()
    assert set(loaded["initial_stage"]) == {1, 2, 3}
    pd.testing.assert_series_equal(
        loaded["initial_stage"].reset_index(drop=True),
        base["initial_stage"].reset_index(drop=True),
    )


def test_load_portfolio_csv_detects_missing_required_column(tmp_path: Path) -> None:
    df = generate_european_portfolio(n_loans=20, seed=1).drop(columns=["ead"])
    csv_path = tmp_path / "missing_ead.csv"
    df.to_csv(csv_path, index=False)

    with pytest.raises(PortfolioValidationError) as exc_info:
        load_portfolio_csv(csv_path)
    assert any("missing required column" in err for err in exc_info.value.errors)


def test_load_portfolio_csv_reports_multiple_data_quality_errors(tmp_path: Path) -> None:
    df = generate_european_portfolio(n_loans=20, seed=2)
    df.loc[0, "ead"] = -500.0
    df.loc[1, "pd_ttc"] = 1.25
    df.loc[2, "segment"] = "crypto_loan"
    df.loc[3, "loan_id"] = df.loc[4, "loan_id"]
    df.loc[5, "lgd_ttc"] = None

    csv_path = tmp_path / "dirty.csv"
    df.to_csv(csv_path, index=False)

    with pytest.raises(PortfolioValidationError) as exc_info:
        load_portfolio_csv(csv_path)

    joined = "\n".join(exc_info.value.errors)
    assert "ead" in joined
    assert "pd_ttc" in joined
    assert "segment" in joined
    assert "loan_id" in joined
    assert "lgd_ttc" in joined


def test_compute_portfolio_hash_is_invariant_to_row_and_column_order() -> None:
    df = generate_european_portfolio(n_loans=150, seed=99)
    shuffled = df.sample(frac=1.0, random_state=123).reset_index(drop=True)
    reordered_cols = shuffled[list(reversed(shuffled.columns))]

    expected = compute_portfolio_hash(df)
    assert compute_portfolio_hash(shuffled) == expected
    assert compute_portfolio_hash(reordered_cols) == expected


def test_audit_store_end_to_end_persistence(tmp_path: Path) -> None:
    portfolio = generate_european_portfolio(n_loans=500, seed=42)
    total_ead = float(portfolio["ead"].sum())
    config = default_eba_config(initial_cet1=0.125 * total_ead, initial_rwa=total_ead)
    result = run_stress_test(portfolio, config)

    db_path = tmp_path / "audit.duckdb"
    store = AuditStore(db_path=db_path)
    run_id = store.log_run(portfolio, config, result)

    runs_df = store.list_runs(limit=10)
    assert len(runs_df) == 1
    row = runs_df.iloc[0]
    assert row["run_id"] == run_id
    assert int(row["n_loans"]) == 500
    assert float(row["total_ead"]) == pytest.approx(total_ead, rel=1e-9)
    assert float(row["weighted_ecl"]) == pytest.approx(result.weighted_ecl, rel=1e-9)
    assert float(row["stressed_cet1_ratio"]) == pytest.approx(
        result.stressed_cet1_ratio, rel=1e-9
    )
    assert bool(row["srep_breached"]) is result.srep_breached

    detail = store.get_run(run_id)
    assert detail is not None
    assert detail["run_id"] == run_id
    assert detail["portfolio_hash"] == compute_portfolio_hash(portfolio)
    assert detail["result"]["weighted_ecl"] == pytest.approx(result.weighted_ecl, rel=1e-9)
    assert len(detail["config"]["scenarios"]) == 3

    assert store.get_run("00000000-0000-0000-0000-000000000000") is None
