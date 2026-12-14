from __future__ import annotations

import math
from enum import Enum
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

WEIGHT_TOLERANCE = 1e-6
STAGE_COUNT = 3

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class Segment(str, Enum):  # noqa: UP042
    MORTGAGE = "mortgage"
    SME_CORPORATE = "sme_corporate"
    CONSUMER = "consumer"


class _InputModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _OutputModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class MacroPath(_InputModel):
    name: str = Field(min_length=1)
    weight: float = Field(ge=0.0, le=1.0)
    gdp_growth: list[FiniteFloat]
    unemployment_rate: list[FiniteFloat]
    interest_rate: list[FiniteFloat]
    hpi_growth: list[FiniteFloat]

    @model_validator(mode="after")
    def _check_horizon(self) -> Self:
        lengths = {
            len(self.gdp_growth),
            len(self.unemployment_rate),
            len(self.interest_rate),
            len(self.hpi_growth),
        }
        if len(lengths) != 1:
            raise ValueError(f"scenario '{self.name}': macro series must share the same length")
        if min(lengths) < 1:
            raise ValueError(f"scenario '{self.name}': horizon must be >= 1")
        return self

    @property
    def horizon(self) -> int:
        return len(self.gdp_growth)


class MacroEquilibrium(_InputModel):
    gdp_growth: FiniteFloat = 0.018
    unemployment_rate: FiniteFloat = 0.075
    interest_rate: FiniteFloat = 0.025
    hpi_growth: FiniteFloat = 0.025


class CapitalConfig(_InputModel):
    initial_cet1: float = Field(gt=0.0, allow_inf_nan=False)
    initial_rwa: float = Field(gt=0.0, allow_inf_nan=False)
    tax_rate: float = Field(default=0.25, ge=0.0, lt=1.0)
    srep_threshold: float = Field(default=0.105, gt=0.0, lt=1.0)


class StressTestConfig(_InputModel):
    scenarios: list[MacroPath] = Field(min_length=1)
    equilibrium: MacroEquilibrium = Field(default_factory=MacroEquilibrium)
    capital: CapitalConfig
    sicr_pd_ratio: float = Field(default=2.0, ge=1.0, allow_inf_nan=False)
    sicr_pd_abs_diff: float = Field(default=0.015, ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_scenarios(self) -> Self:
        total_weight = math.fsum(s.weight for s in self.scenarios)
        if abs(total_weight - 1.0) > WEIGHT_TOLERANCE:
            raise ValueError(f"scenario weights must sum to 1.0, got {total_weight:.8f}")
        horizons = {s.horizon for s in self.scenarios}
        if len(horizons) != 1:
            raise ValueError(f"all scenarios must share the same horizon, got {sorted(horizons)}")
        return self

    @property
    def horizon(self) -> int:
        return self.scenarios[0].horizon


class ScenarioResult(_OutputModel):
    name: str
    weight: float = Field(ge=0.0, le=1.0)
    ecl: float = Field(ge=0.0)
    ecl_by_segment: dict[Segment, float]
    migration_matrix: list[list[float]]

    @field_validator("migration_matrix")
    @classmethod
    def _check_migration_matrix(cls, matrix: list[list[float]]) -> list[list[float]]:
        if len(matrix) != STAGE_COUNT or any(len(row) != STAGE_COUNT for row in matrix):
            raise ValueError(f"migration matrix must be {STAGE_COUNT}x{STAGE_COUNT}")
        for row in matrix:
            if any(not 0.0 <= p <= 1.0 for p in row):
                raise ValueError("migration probabilities must lie in [0, 1]")
            row_sum = math.fsum(row)
            if abs(row_sum) > WEIGHT_TOLERANCE and abs(row_sum - 1.0) > WEIGHT_TOLERANCE:
                raise ValueError("each migration matrix row must sum to 1.0 (or be all zeros)")
        return matrix


class StressTestResult(_OutputModel):
    scenarios: list[ScenarioResult]
    weighted_ecl: float = Field(ge=0.0)
    baseline_ecl: float = Field(ge=0.0)
    stressed_rwa: float = Field(gt=0.0)
    stressed_cet1_ratio: float
    srep_breached: bool

    @computed_field
    @property
    def convexity_uplift(self) -> float:
        return self.weighted_ecl - self.baseline_ecl
