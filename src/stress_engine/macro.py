from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import numpy as np

from .schemas import MacroEquilibrium, MacroPath, Segment


@dataclass(frozen=True, slots=True)
class SegmentBetas:
    gdp: float
    unemployment: float
    interest_rate: float
    hpi: float


SEGMENT_BETAS: Final = MappingProxyType(
    {
        Segment.MORTGAGE: SegmentBetas(gdp=20.0, unemployment=12.0, interest_rate=8.0, hpi=10.0),
        Segment.SME_CORPORATE: SegmentBetas(
            gdp=30.0, unemployment=10.0, interest_rate=10.0, hpi=3.0
        ),
        Segment.CONSUMER: SegmentBetas(gdp=22.0, unemployment=18.0, interest_rate=6.0, hpi=2.0),
    }
)


def compute_systematic_factors(
    scenario: MacroPath, equilibrium: MacroEquilibrium
) -> dict[Segment, np.ndarray]:
    gdp_dev = np.asarray(scenario.gdp_growth, dtype=np.float64) - equilibrium.gdp_growth
    unemp_dev = np.asarray(scenario.unemployment_rate, dtype=np.float64) - (
        equilibrium.unemployment_rate
    )
    rate_dev = np.asarray(scenario.interest_rate, dtype=np.float64) - equilibrium.interest_rate
    hpi_dev = np.asarray(scenario.hpi_growth, dtype=np.float64) - equilibrium.hpi_growth

    return {
        segment: (
            betas.gdp * gdp_dev
            - betas.unemployment * unemp_dev
            - betas.interest_rate * rate_dev
            + betas.hpi * hpi_dev
        )
        for segment, betas in SEGMENT_BETAS.items()
    }
