from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

from .basel_capital import basel_asset_correlation, segment_index
from .lgd import frye_jacobs_lgd
from .macro import compute_systematic_factors
from .schemas import MacroPath, Segment, StressTestConfig
from .vasicek import vasicek_pit_pd

REQUIRED_COLUMNS: Final = (
    "loan_id",
    "segment",
    "ead",
    "pd_origination",
    "pd_ttc",
    "lgd_ttc",
    "eir",
    "maturity_years",
    "dpd",
    "is_default",
)
NUMERIC_COLUMNS: Final = (
    "ead",
    "pd_origination",
    "pd_ttc",
    "lgd_ttc",
    "eir",
    "maturity_years",
    "dpd",
)
DPD_STAGE_3: Final = 90.0
DPD_STAGE_2: Final = 30.0
STAGE_COUNT: Final = 3
PROB_EPS: Final = 1e-6
_SEGMENT_VALUES: Final = np.asarray([segment.value for segment in Segment])


@dataclass(frozen=True, slots=True)
class Portfolio:
    loan_id: np.ndarray
    segment: np.ndarray
    segment_idx: np.ndarray
    ead: np.ndarray
    pd_origination: np.ndarray
    pd_ttc: np.ndarray
    lgd_ttc: np.ndarray
    eir: np.ndarray
    maturity_years: np.ndarray
    dpd: np.ndarray
    is_default: np.ndarray
    initial_stage: np.ndarray
    rho: np.ndarray

    @property
    def size(self) -> int:
        return int(self.ead.shape[0])


@dataclass(frozen=True, slots=True)
class ScenarioECL:
    loan_id: np.ndarray
    stage: np.ndarray
    ecl: np.ndarray
    pd_pit_1: np.ndarray
    lgd_pit_1: np.ndarray
    migration_matrix: np.ndarray

    @property
    def total_ecl(self) -> float:
        return float(self.ecl.sum())

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"loan_id": self.loan_id, "stage": self.stage, "ecl": self.ecl})


def _numeric_column(df: pd.DataFrame, column: str) -> np.ndarray:
    values = pd.to_numeric(df[column], errors="raise").to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"column '{column}' contains NaN or infinite values")
    return values


def _default_flag(df: pd.DataFrame) -> np.ndarray:
    column = df["is_default"]
    if column.isna().any():
        raise ValueError("column 'is_default' contains missing values")
    if column.dtype == bool:
        return column.to_numpy(dtype=bool)
    numeric = pd.to_numeric(column, errors="raise")
    if not numeric.isin((0, 1)).all():
        raise ValueError("column 'is_default' must be boolean or 0/1")
    return numeric.to_numpy(dtype=bool)


def _initial_stage(df: pd.DataFrame, dpd: np.ndarray, is_default: np.ndarray) -> np.ndarray:
    if "initial_stage" in df.columns:
        declared = _numeric_column(df, "initial_stage")
        if not np.isin(declared, (1.0, 2.0, 3.0)).all():
            raise ValueError("column 'initial_stage' must contain only 1, 2 or 3")
        return declared.astype(np.int64)
    return np.select(
        [(dpd >= DPD_STAGE_3) | is_default, dpd >= DPD_STAGE_2], [3, 2], default=1
    ).astype(np.int64)


def prepare_portfolio(portfolio_df: pd.DataFrame) -> Portfolio:
    missing = [column for column in REQUIRED_COLUMNS if column not in portfolio_df.columns]
    if missing:
        raise ValueError(f"portfolio is missing required columns: {missing}")
    if portfolio_df.empty:
        raise ValueError("portfolio is empty")
    if not portfolio_df["loan_id"].is_unique:
        raise ValueError("column 'loan_id' must be unique")

    values = {column: _numeric_column(portfolio_df, column) for column in NUMERIC_COLUMNS}
    valid = {
        "ead": values["ead"] >= 0.0,
        "pd_origination": (values["pd_origination"] >= 0.0) & (values["pd_origination"] <= 1.0),
        "pd_ttc": (values["pd_ttc"] >= 0.0) & (values["pd_ttc"] <= 1.0),
        "lgd_ttc": (values["lgd_ttc"] >= 0.0) & (values["lgd_ttc"] <= 1.0),
        "eir": values["eir"] > -1.0,
        "maturity_years": values["maturity_years"] > 0.0,
        "dpd": values["dpd"] >= 0.0,
    }
    invalid = [column for column, ok in valid.items() if not ok.all()]
    if invalid:
        raise ValueError(f"columns with out-of-range values: {invalid}")

    segment_idx = segment_index(portfolio_df["segment"].to_numpy())
    is_default = _default_flag(portfolio_df)

    return Portfolio(
        loan_id=portfolio_df["loan_id"].to_numpy(),
        segment=_SEGMENT_VALUES[segment_idx],
        segment_idx=segment_idx,
        ead=values["ead"],
        pd_origination=values["pd_origination"],
        pd_ttc=values["pd_ttc"],
        lgd_ttc=values["lgd_ttc"],
        eir=values["eir"],
        maturity_years=values["maturity_years"],
        dpd=values["dpd"],
        is_default=is_default,
        initial_stage=_initial_stage(portfolio_df, values["dpd"], is_default),
        rho=basel_asset_correlation(values["pd_ttc"], _SEGMENT_VALUES[segment_idx]),
    )


def _transition_matrix(initial_stage: np.ndarray, final_stage: np.ndarray) -> np.ndarray:
    flat = (initial_stage - 1) * STAGE_COUNT + (final_stage - 1)
    counts = np.bincount(flat, minlength=STAGE_COUNT**2).reshape(STAGE_COUNT, STAGE_COUNT)
    counts = counts.astype(np.float64)
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0.0)


def compute_scenario_ecl(
    portfolio: Portfolio | pd.DataFrame, scenario: MacroPath, config: StressTestConfig
) -> ScenarioECL:
    book = portfolio if isinstance(portfolio, Portfolio) else prepare_portfolio(portfolio)
    horizon = scenario.horizon

    factors = compute_systematic_factors(scenario, config.equilibrium)
    z_by_segment = np.stack([factors[segment] for segment in Segment])
    z_loans = z_by_segment[book.segment_idx]

    pd_pit = vasicek_pit_pd(book.pd_ttc[:, None], z_loans, book.rho[:, None])
    lgd_pit = frye_jacobs_lgd(book.lgd_ttc[:, None], book.pd_ttc[:, None], pd_pit)
    pd_pit_1 = pd_pit[:, 0]
    lgd_pit_1 = lgd_pit[:, 0]

    stage_3 = (book.dpd >= DPD_STAGE_3) | book.is_default
    pd_ratio = pd_pit_1 / np.clip(book.pd_origination, PROB_EPS, 1.0)
    sicr = (
        (book.dpd >= DPD_STAGE_2)
        | (pd_ratio >= config.sicr_pd_ratio)
        | ((pd_pit_1 - book.pd_origination) >= config.sicr_pd_abs_diff)
    )
    stage = np.where(stage_3, 3, np.where(sicr, 2, 1)).astype(np.int64)

    t = np.arange(1, horizon + 1, dtype=np.float64)
    survival_prev = np.cumprod(
        np.concatenate([np.ones((book.size, 1)), 1.0 - pd_pit[:, :-1]], axis=1), axis=1
    )
    ead_t = book.ead[:, None] * np.maximum(1.0 - (t - 1.0) / book.maturity_years[:, None], 0.0)
    discount = np.power(1.0 + book.eir[:, None], -t)
    lifetime_cap = np.minimum(np.ceil(book.maturity_years), horizon)[:, None]
    lifetime_terms = survival_prev * pd_pit * lgd_pit * ead_t * discount
    ecl_lifetime = np.where(t <= lifetime_cap, lifetime_terms, 0.0).sum(axis=1)

    ecl_12m = pd_pit_1 * lgd_pit_1 * book.ead / (1.0 + book.eir)
    ecl_default = lgd_pit_1 * book.ead
    ecl = np.select([stage == 3, stage == 2], [ecl_default, ecl_lifetime], default=ecl_12m)

    return ScenarioECL(
        loan_id=book.loan_id,
        stage=stage,
        ecl=ecl,
        pd_pit_1=pd_pit_1,
        lgd_pit_1=lgd_pit_1,
        migration_matrix=_transition_matrix(book.initial_stage, stage),
    )
