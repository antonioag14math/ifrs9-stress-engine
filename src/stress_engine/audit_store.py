from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .schemas import StressTestConfig, StressTestResult

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS stress_test_runs (
    run_id VARCHAR PRIMARY KEY,
    created_at_utc TIMESTAMP NOT NULL,
    portfolio_hash VARCHAR NOT NULL,
    n_loans INTEGER NOT NULL,
    total_ead DOUBLE NOT NULL,
    weighted_ecl DOUBLE NOT NULL,
    baseline_ecl DOUBLE NOT NULL,
    convexity_uplift DOUBLE NOT NULL,
    worst_scenario_name VARCHAR NOT NULL,
    worst_scenario_ecl DOUBLE NOT NULL,
    stressed_rwa DOUBLE NOT NULL,
    stressed_cet1_ratio DOUBLE NOT NULL,
    srep_threshold DOUBLE NOT NULL,
    srep_breached BOOLEAN NOT NULL,
    config_json VARCHAR NOT NULL,
    result_json VARCHAR NOT NULL
)
"""

_SUMMARY_COLUMNS = (
    "run_id, created_at_utc, portfolio_hash, n_loans, total_ead, "
    "weighted_ecl, baseline_ecl, convexity_uplift, worst_scenario_name, "
    "worst_scenario_ecl, stressed_rwa, stressed_cet1_ratio, srep_threshold, srep_breached"
)


def compute_portfolio_hash(df: pd.DataFrame) -> str:
    """Return a deterministic SHA-256 hex digest independent of row and column order."""
    if df.empty:
        return hashlib.sha256(b"").hexdigest()

    ordered_cols = sorted(df.columns)
    canonical = df[ordered_cols].copy()
    if "loan_id" in canonical.columns:
        canonical["_sort_key"] = canonical["loan_id"].astype(str)
        canonical = canonical.sort_values("_sort_key", kind="mergesort").drop(columns="_sort_key")
    else:
        canonical = canonical.sort_values(by=ordered_cols, kind="mergesort")

    payload = canonical.reset_index(drop=True).to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AuditStore:
    """Persistent DuckDB audit log for IFRS 9 & Basel III stress test runs."""

    def __init__(self, db_path: str | Path = "data/audit_runs.duckdb") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with duckdb.connect(str(self.db_path)) as con:
            con.execute(_CREATE_TABLE_SQL)

    def log_run(
        self,
        portfolio_df: pd.DataFrame,
        config: StressTestConfig,
        result: StressTestResult,
    ) -> str:
        """Persist a completed stress test execution and return its UUID."""
        run_id = str(uuid.uuid4())
        created_at = datetime.now(UTC).replace(tzinfo=None)
        portfolio_hash = compute_portfolio_hash(portfolio_df)
        n_loans = len(portfolio_df)
        total_ead = float(portfolio_df["ead"].sum()) if "ead" in portfolio_df.columns else 0.0
        worst_scenario = max(result.scenarios, key=lambda s: s.ecl)

        with duckdb.connect(str(self.db_path)) as con:
            con.execute(
                """
                INSERT INTO stress_test_runs (
                    run_id, created_at_utc, portfolio_hash, n_loans, total_ead,
                    weighted_ecl, baseline_ecl, convexity_uplift,
                    worst_scenario_name, worst_scenario_ecl,
                    stressed_rwa, stressed_cet1_ratio, srep_threshold, srep_breached,
                    config_json, result_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    run_id,
                    created_at,
                    portfolio_hash,
                    n_loans,
                    total_ead,
                    float(result.weighted_ecl),
                    float(result.baseline_ecl),
                    float(result.convexity_uplift),
                    worst_scenario.name,
                    float(worst_scenario.ecl),
                    float(result.stressed_rwa),
                    float(result.stressed_cet1_ratio),
                    float(config.capital.srep_threshold),
                    bool(result.srep_breached),
                    config.model_dump_json(),
                    result.model_dump_json(),
                ],
            )
        return run_id

    def list_runs(self, limit: int = 50) -> pd.DataFrame:
        """Return recent stress test runs ordered newest first without JSON payloads."""
        if limit <= 0:
            raise ValueError(f"limit must be >= 1, got {limit}")
        with duckdb.connect(str(self.db_path)) as con:
            return con.execute(
                f"SELECT {_SUMMARY_COLUMNS} FROM stress_test_runs "
                "ORDER BY created_at_utc DESC LIMIT ?",
                [limit],
            ).df()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Return full audit record (with deserialised config & result) or None."""
        with duckdb.connect(str(self.db_path)) as con:
            cursor = con.execute(
                "SELECT * FROM stress_test_runs WHERE run_id = ?",
                [run_id],
            )
            row = cursor.fetchone()
            if row is None:
                return None
            columns = [desc[0] for desc in cursor.description]

        record: dict[str, Any] = dict(zip(columns, row, strict=True))
        record["config"] = json.loads(record.pop("config_json"))
        record["result"] = json.loads(record.pop("result_json"))
        return record


__all__ = ["AuditStore", "compute_portfolio_hash"]
