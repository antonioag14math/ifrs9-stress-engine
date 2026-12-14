from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from .schemas import Segment

REQUIRED_PORTFOLIO_COLUMNS: list[str] = [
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
]
OPTIONAL_PORTFOLIO_COLUMNS: list[str] = ["country", "initial_stage"]

MAX_VALIDATION_ERRORS = 20
UNKNOWN_COUNTRY = "UNKNOWN"
STAGE_3_DPD = 90
STAGE_2_DPD = 30
VALID_STAGES = frozenset({1, 2, 3})
_MAX_EXAMPLES = 5

_NUMERIC_COLUMNS = [
    "ead",
    "pd_origination",
    "pd_ttc",
    "lgd_ttc",
    "eir",
    "maturity_years",
    "dpd",
]
_FLOAT_COLUMNS = ["ead", "pd_origination", "pd_ttc", "lgd_ttc", "eir", "maturity_years"]

_RANGE_RULES: dict[str, tuple[Callable[[pd.Series], pd.Series], str]] = {
    "ead": (lambda s: s > 0.0, "must be > 0"),
    "pd_origination": (lambda s: (s > 0.0) & (s < 1.0), "must satisfy 0 < value < 1"),
    "pd_ttc": (lambda s: (s > 0.0) & (s < 1.0), "must satisfy 0 < value < 1"),
    "lgd_ttc": (lambda s: (s > 0.0) & (s < 1.0), "must satisfy 0 < value < 1"),
    "eir": (lambda s: s >= 0.0, "must be >= 0"),
    "maturity_years": (lambda s: s > 0.0, "must be > 0"),
    "dpd": (lambda s: s >= 0.0, "must be >= 0"),
}

_TRUE_TOKENS = frozenset({"true", "t", "1", "yes", "y"})
_FALSE_TOKENS = frozenset({"false", "f", "0", "no", "n"})

# --------------------------------------------------------------------------- #
# Synthetic portfolio generation
# --------------------------------------------------------------------------- #

_SEGMENT_MIX: dict[Segment, float] = {
    Segment.MORTGAGE: 0.50,
    Segment.SME_CORPORATE: 0.30,
    Segment.CONSUMER: 0.20,
}

# (low, high) bounds per segment.
_SEGMENT_PARAMS: dict[Segment, dict[str, tuple[float, float]]] = {
    Segment.MORTGAGE: {
        "ead": (80_000.0, 450_000.0),
        "maturity": (10.0, 30.0),
        "pd_ttc": (0.003, 0.025),
        "lgd_ttc": (0.12, 0.25),
        "eir": (0.022, 0.045),
    },
    Segment.SME_CORPORATE: {
        "ead": (50_000.0, 1_200_000.0),
        "maturity": (1.0, 7.0),
        "pd_ttc": (0.010, 0.060),
        "lgd_ttc": (0.35, 0.50),
        "eir": (0.035, 0.070),
    },
    Segment.CONSUMER: {
        "ead": (2_000.0, 35_000.0),
        "maturity": (1.0, 5.0),
        "pd_ttc": (0.020, 0.100),
        "lgd_ttc": (0.55, 0.75),
        "eir": (0.065, 0.135),
    },
}

_COUNTRIES = ["ES", "DE", "FR", "IT"]
_COUNTRY_PROBS = [0.30, 0.28, 0.24, 0.18]

_DEFAULT_RATE = 0.025
_EARLY_ARREARS_RATE = 0.065  # 30-89 dpd
_LIGHT_ARREARS_RATE = 0.040  # 1-29 dpd (still Stage 1)


def _infer_stage(dpd: np.ndarray, is_default: np.ndarray) -> np.ndarray:
    """Stage rule used by the IFRS 9 engine (dpd/default backstops only)."""
    return np.where((dpd >= STAGE_3_DPD) | is_default, 3, np.where(dpd >= STAGE_2_DPD, 2, 1))


def generate_european_portfolio(n_loans: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic synthetic European bank loan book."""
    if n_loans <= 0:
        raise ValueError(f"n_loans must be >= 1, got {n_loans}")

    rng = np.random.default_rng(seed)
    segments = list(Segment)
    seg_probs = np.array([_SEGMENT_MIX[s] for s in segments], dtype=float)
    seg_idx = rng.choice(len(segments), size=n_loans, p=seg_probs / seg_probs.sum())

    def bounds(key: str) -> tuple[np.ndarray, np.ndarray]:
        lows = np.array([_SEGMENT_PARAMS[s][key][0] for s in segments])
        highs = np.array([_SEGMENT_PARAMS[s][key][1] for s in segments])
        return lows[seg_idx], highs[seg_idx]

    u_ead = rng.uniform(size=n_loans)
    u_mat = rng.uniform(size=n_loans)
    u_lgd = rng.uniform(size=n_loans)
    u_eir = rng.uniform(size=n_loans)
    pd_shape = rng.beta(1.8, 4.5, size=n_loans)

    lo, hi = bounds("ead")
    ead = np.exp(np.log(lo) + u_ead * (np.log(hi) - np.log(lo)))

    lo, hi = bounds("maturity")
    maturity = lo + np.floor(u_mat * (hi - lo + 1.0))

    lo, hi = bounds("pd_ttc")
    pd_ttc = lo + (hi - lo) * pd_shape

    lo, hi = bounds("lgd_ttc")
    lgd_ttc = lo + (hi - lo) * u_lgd

    lo, hi = bounds("eir")
    eir = lo + (hi - lo) * np.clip(0.5 * pd_shape + 0.5 * u_eir, 0.0, 1.0)

    country = rng.choice(_COUNTRIES, size=n_loans, p=_COUNTRY_PROBS)

    # Delinquency status: defaulted / early arrears / light arrears / performing.
    u_status = rng.uniform(size=n_loans)
    defaulted = u_status < _DEFAULT_RATE
    early = (u_status >= _DEFAULT_RATE) & (u_status < _DEFAULT_RATE + _EARLY_ARREARS_RATE)
    light_start = _DEFAULT_RATE + _EARLY_ARREARS_RATE
    light = (u_status >= light_start) & (u_status < light_start + _LIGHT_ARREARS_RATE)

    dpd = np.zeros(n_loans, dtype=np.int64)
    dpd[early] = rng.integers(30, 90, size=int(early.sum()))
    dpd[light] = rng.integers(1, 30, size=int(light.sum()))
    n_def = int(defaulted.sum())
    hard_default = rng.uniform(size=n_def) < 0.85
    dpd[defaulted] = np.where(
        hard_default,
        rng.integers(90, 721, size=n_def),
        rng.integers(0, 90, size=n_def),  # unlikely-to-pay default
    )
    is_default = defaulted.copy()

    # Origination PD: lower than current TTC PD for deteriorated loans (SICR candidates).
    p_deteriorated = np.where(early | defaulted, 0.65, 0.12)
    deteriorated = rng.uniform(size=n_loans) < p_deteriorated
    deterioration_ratio = rng.uniform(1.8, 4.5, size=n_loans)
    noise = np.exp(rng.normal(0.0, 0.15, size=n_loans))
    pd_origination = np.where(deteriorated, pd_ttc / deterioration_ratio, pd_ttc * noise)
    pd_origination = np.clip(pd_origination, 0.0003, 0.60)

    initial_stage = _infer_stage(dpd, is_default)

    return pd.DataFrame(
        {
            "loan_id": [f"LN{i:07d}" for i in range(1, n_loans + 1)],
            "segment": [segments[i].value for i in seg_idx],
            "ead": np.round(ead, 2),
            "pd_origination": np.round(pd_origination, 6),
            "pd_ttc": np.round(pd_ttc, 6),
            "lgd_ttc": np.round(lgd_ttc, 4),
            "eir": np.round(eir, 5),
            "maturity_years": maturity.astype(float),
            "dpd": dpd,
            "is_default": is_default,
            "country": country.astype(str),
            "initial_stage": initial_stage.astype(np.int64),
        },
        columns=[*REQUIRED_PORTFOLIO_COLUMNS, *OPTIONAL_PORTFOLIO_COLUMNS],
    )


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


class PortfolioValidationError(ValueError):
    """Raised when a portfolio fails validation; ``errors`` lists every finding."""

    def __init__(self, errors: list[str], *, truncated: bool = False) -> None:
        self.errors: list[str] = list(errors)
        self.truncated = truncated
        header = f"portfolio validation failed with {len(self.errors)} error(s)"
        if truncated:
            header += f" (reporting stopped at {MAX_VALIDATION_ERRORS})"
        super().__init__("\n".join([header, *(f"  - {e}" for e in self.errors)]))


class _ErrorLog:
    def __init__(self) -> None:
        self.items: list[str] = []
        self.truncated = False

    def add(self, message: str) -> None:
        if len(self.items) < MAX_VALIDATION_ERRORS:
            self.items.append(message)
        else:
            self.truncated = True

    def raise_if_any(self) -> None:
        if self.items:
            raise PortfolioValidationError(self.items, truncated=self.truncated)


def _describe_rows(mask: pd.Series) -> str:
    idx = mask.index[mask.to_numpy(dtype=bool)]
    shown = ", ".join(str(i) for i in idx[:_MAX_EXAMPLES])
    extra = f", +{len(idx) - _MAX_EXAMPLES} more" if len(idx) > _MAX_EXAMPLES else ""
    return f"{len(idx)} row(s) [{shown}{extra}]"


def _to_numeric(df: pd.DataFrame, column: str, log: _ErrorLog) -> pd.Series:
    raw = df[column]
    coerced = pd.to_numeric(raw, errors="coerce")
    values = pd.Series(
        coerced.to_numpy(dtype="float64", na_value=np.nan),
        index=df.index,
    )
    non_numeric = raw.notna().to_numpy() & values.isna().to_numpy()
    if non_numeric.any():
        mask = pd.Series(non_numeric, index=df.index)
        log.add(f"column '{column}': non-numeric values in {_describe_rows(mask)}")
    non_finite = pd.Series(np.isinf(values.to_numpy()), index=df.index)
    if non_finite.any():
        log.add(f"column '{column}': non-finite (inf) values in {_describe_rows(non_finite)}")
        values = values.mask(non_finite)
    return values


def _parse_bool(value: object) -> bool | None:
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | float | np.integer | np.floating):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    if isinstance(value, str):
        token = value.strip().lower()
        if token in _TRUE_TOKENS:
            return True
        if token in _FALSE_TOKENS:
            return False
    return None


def validate_portfolio_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a loan tape and return a clean, type-normalised copy.

    Missing ``country`` is filled with ``"UNKNOWN"``. Missing ``initial_stage`` (or null
    entries within it) is inferred with the IFRS 9 engine rule: ``dpd >= 90`` or
    ``is_default`` -> 3, ``dpd >= 30`` -> 2, otherwise 1.
    """
    if not isinstance(df, pd.DataFrame):
        raise PortfolioValidationError(
            [f"expected a pandas DataFrame, got {type(df).__name__}"]
        )
    if df.empty:
        raise PortfolioValidationError(["portfolio is empty (no rows)"])

    missing = [c for c in REQUIRED_PORTFOLIO_COLUMNS if c not in df.columns]
    if missing:
        raise PortfolioValidationError([f"missing required column(s): {', '.join(missing)}"])

    work = df.reset_index(drop=True)
    log = _ErrorLog()

    # --- nulls in required columns -------------------------------------------------
    for column in REQUIRED_PORTFOLIO_COLUMNS:
        nulls = work[column].isna()
        if nulls.any():
            log.add(f"column '{column}': null values in {_describe_rows(nulls)}")

    # --- identifiers and segment ---------------------------------------------------
    for column in ("loan_id", "segment"):
        text = work[column].astype("string").str.strip()
        blank = work[column].notna() & text.fillna("").eq("")
        if blank.any():
            log.add(f"column '{column}': blank values in {_describe_rows(blank)}")

    loan_id = work["loan_id"].astype("string").str.strip()
    duplicated = loan_id.notna() & loan_id.duplicated(keep=False)
    if duplicated.any():
        examples = ", ".join(str(v) for v in loan_id[duplicated].unique()[:_MAX_EXAMPLES])
        log.add(
            f"column 'loan_id': duplicated ids in {_describe_rows(duplicated)}, "
            f"e.g. {examples}"
        )

    segment = work["segment"].astype("string").str.strip().str.lower()
    valid_segments = {s.value for s in Segment}
    blank_seg = segment.fillna("").eq("")
    bad_segment = ~blank_seg & ~segment.isin(valid_segments)
    if bad_segment.any():
        offending = ", ".join(repr(v) for v in work["segment"][bad_segment].unique()[:3])
        log.add(
            f"column 'segment': values not in {sorted(valid_segments)} in "
            f"{_describe_rows(bad_segment)}, e.g. {offending}"
        )

    # --- numeric columns and ranges ------------------------------------------------
    numeric: dict[str, pd.Series] = {}
    for column in _NUMERIC_COLUMNS:
        values = _to_numeric(work, column, log)
        numeric[column] = values
        rule, description = _RANGE_RULES[column]
        violated = values.notna() & ~rule(values)
        if violated.any():
            log.add(f"column '{column}': {description} in {_describe_rows(violated)}")

    dpd_fraction = numeric["dpd"].notna() & (numeric["dpd"] != np.floor(numeric["dpd"]))
    if dpd_fraction.any():
        log.add(f"column 'dpd': must be whole numbers in {_describe_rows(dpd_fraction)}")

    # --- is_default ----------------------------------------------------------------
    parsed_default = [_parse_bool(v) for v in work["is_default"]]
    invalid_default = work["is_default"].notna() & pd.Series(
        [v is None for v in parsed_default], index=work.index
    )
    if invalid_default.any():
        log.add(
            "column 'is_default': values must be boolean (true/false/1/0) in "
            f"{_describe_rows(invalid_default)}"
        )

    # --- optional columns ----------------------------------------------------------
    if "country" in work.columns:
        country = work["country"].astype("string").str.strip().str.upper()
        country = country.mask(country.fillna("").eq(""), UNKNOWN_COUNTRY).fillna(UNKNOWN_COUNTRY)
        country = country.astype(str)
    else:
        country = pd.Series(UNKNOWN_COUNTRY, index=work.index, dtype=str)

    stage_given: pd.Series | None = None
    if "initial_stage" in work.columns:
        stage_given = _to_numeric(work, "initial_stage", log)
        fractional = stage_given.notna() & (stage_given != np.floor(stage_given))
        out_of_set = stage_given.notna() & ~stage_given.isin(sorted(VALID_STAGES))
        bad_stage = fractional | out_of_set
        if bad_stage.any():
            log.add(
                "column 'initial_stage': values must be in {1, 2, 3} in "
                f"{_describe_rows(bad_stage)}"
            )

    log.raise_if_any()

    # --- build clean copy ----------------------------------------------------------
    dpd = numeric["dpd"].to_numpy(dtype="int64")
    is_default = np.array(parsed_default, dtype=bool)
    inferred = _infer_stage(dpd, is_default)
    if stage_given is None:
        stage = inferred
    else:
        stage = np.where(stage_given.notna().to_numpy(), stage_given.fillna(0).to_numpy(), inferred)

    clean = pd.DataFrame(
        {
            "loan_id": loan_id.astype(str),
            "segment": segment.astype(str),
            **{column: numeric[column].astype(float) for column in _FLOAT_COLUMNS},
            "dpd": dpd,
            "is_default": is_default,
            "country": country,
            "initial_stage": stage.astype(np.int64),
        },
        index=work.index,
    )
    return clean[[*REQUIRED_PORTFOLIO_COLUMNS, *OPTIONAL_PORTFOLIO_COLUMNS]].copy()


def load_portfolio_csv(source: str | Path | IO[bytes]) -> pd.DataFrame:
    """Read a loan tape from a CSV path or binary stream and validate it."""
    try:
        raw = pd.read_csv(
            source,
            dtype={"loan_id": str, "segment": str, "country": str},
        )
    except pd.errors.EmptyDataError as exc:
        raise PortfolioValidationError(["CSV file is empty"]) from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise PortfolioValidationError([f"could not parse CSV: {exc}"]) from exc
    return validate_portfolio_df(raw)


__all__ = [
    "MAX_VALIDATION_ERRORS",
    "OPTIONAL_PORTFOLIO_COLUMNS",
    "REQUIRED_PORTFOLIO_COLUMNS",
    "PortfolioValidationError",
    "generate_european_portfolio",
    "load_portfolio_csv",
    "validate_portfolio_df",
]
