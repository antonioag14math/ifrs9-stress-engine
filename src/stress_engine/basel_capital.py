from __future__ import annotations

from typing import Final, NamedTuple

import numpy as np
from pandas import Categorical
from scipy.special import ndtr, ndtri

from .schemas import Segment

PROB_EPS: Final = 1e-6
IRB_PD_FLOOR: Final = 3e-4
CONFIDENCE_LEVEL: Final = 0.999
RWA_SCALAR: Final = 12.5
DEFAULT_STAGE: Final = 3

_SEGMENT_VALUES: Final = [segment.value for segment in Segment]
_MORTGAGE_IDX: Final = _SEGMENT_VALUES.index(Segment.MORTGAGE.value)
_SME_IDX: Final = _SEGMENT_VALUES.index(Segment.SME_CORPORATE.value)
_CONSUMER_IDX: Final = _SEGMENT_VALUES.index(Segment.CONSUMER.value)


class CET1Impact(NamedTuple):
    stressed_cet1: float
    stressed_cet1_ratio: float
    srep_breached: bool


def segment_index(segment: object) -> np.ndarray:
    values = np.asarray(segment, dtype=object)
    codes = Categorical(values.ravel(), categories=_SEGMENT_VALUES).codes
    if np.any(codes < 0):
        raise ValueError(f"unknown segment value(s); expected one of {_SEGMENT_VALUES}")
    return codes.astype(np.intp).reshape(values.shape)


def _irb_pd(pd_values: np.ndarray) -> np.ndarray:
    arr = np.asarray(pd_values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("pd must be finite")
    return np.clip(arr, IRB_PD_FLOOR, 1.0 - PROB_EPS)


def basel_asset_correlation(pd: np.ndarray, segment: object) -> np.ndarray:
    pd_arr = _irb_pd(pd)
    idx = segment_index(segment)
    pd_b, idx_b = np.broadcast_arrays(pd_arr, idx)

    weight_corp = (1.0 - np.exp(-50.0 * pd_b)) / (1.0 - np.exp(-50.0))
    corr_corp = 0.12 * weight_corp + 0.24 * (1.0 - weight_corp)
    weight_cons = (1.0 - np.exp(-35.0 * pd_b)) / (1.0 - np.exp(-35.0))
    corr_cons = 0.03 * weight_cons + 0.16 * (1.0 - weight_cons)

    return np.select(
        [idx_b == _MORTGAGE_IDX, idx_b == _SME_IDX, idx_b == _CONSUMER_IDX],
        [np.full_like(pd_b, 0.15), corr_corp, corr_cons],
    )


def maturity_adjustment(pd: np.ndarray, maturity_years: np.ndarray, segment: object) -> np.ndarray:
    pd_arr = _irb_pd(pd)
    maturity = np.clip(np.asarray(maturity_years, dtype=np.float64), 1.0, 5.0)
    idx = segment_index(segment)
    pd_b, maturity_b, idx_b = np.broadcast_arrays(pd_arr, maturity, idx)

    b = (0.11852 - 0.05478 * np.log(pd_b)) ** 2
    corporate_ma = (1.0 + (maturity_b - 2.5) * b) / (1.0 - 1.5 * b)
    return np.where(idx_b == _SME_IDX, corporate_ma, 1.0)


def irb_capital_requirement(
    pd: np.ndarray,
    lgd_downturn: np.ndarray,
    maturity_years: np.ndarray,
    segment: object,
) -> np.ndarray:
    pd_arr = _irb_pd(pd)
    lgd = np.clip(np.asarray(lgd_downturn, dtype=np.float64), 0.0, 1.0)
    rho = basel_asset_correlation(pd_arr, segment)
    ma = maturity_adjustment(pd_arr, maturity_years, segment)

    conditional_pd = ndtr(
        (ndtri(pd_arr) + np.sqrt(rho) * ndtri(CONFIDENCE_LEVEL)) / np.sqrt(1.0 - rho)
    )
    capital = (lgd * conditional_pd - pd_arr * lgd) * ma
    return np.maximum(capital, 0.0)


def compute_rwa(
    pd: np.ndarray,
    lgd_downturn: np.ndarray,
    ead: np.ndarray,
    maturity_years: np.ndarray,
    segment: object,
    stage: np.ndarray,
) -> np.ndarray:
    capital = irb_capital_requirement(pd, lgd_downturn, maturity_years, segment)
    rwa = capital * RWA_SCALAR * np.asarray(ead, dtype=np.float64)
    return np.where(np.asarray(stage) == DEFAULT_STAGE, 0.0, rwa)


def compute_cet1_impact(
    initial_cet1: float,
    delta_ecl: float,
    stressed_rwa: float,
    tax_rate: float,
    srep_threshold: float,
) -> CET1Impact:
    if not stressed_rwa > 0.0:
        raise ValueError("stressed_rwa must be strictly positive")
    if not 0.0 <= tax_rate < 1.0:
        raise ValueError("tax_rate must lie in [0, 1)")
    stressed_cet1 = initial_cet1 - delta_ecl * (1.0 - tax_rate)
    stressed_ratio = stressed_cet1 / stressed_rwa
    return CET1Impact(
        stressed_cet1=float(stressed_cet1),
        stressed_cet1_ratio=float(stressed_ratio),
        srep_breached=bool(stressed_ratio < srep_threshold),
    )
