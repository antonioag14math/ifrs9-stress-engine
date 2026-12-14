from __future__ import annotations

from typing import Final

import numpy as np
from scipy.special import ndtr, ndtri

PROB_EPS: Final = 1e-6


def vasicek_pit_pd(pd_ttc: np.ndarray, z_factor: np.ndarray, rho: np.ndarray | float) -> np.ndarray:
    pd_arr = np.asarray(pd_ttc, dtype=np.float64)
    z_arr = np.asarray(z_factor, dtype=np.float64)
    rho_arr = np.asarray(rho, dtype=np.float64)

    if not np.all(np.isfinite(pd_arr)):
        raise ValueError("pd_ttc must be finite")
    if not np.all(np.isfinite(z_arr)):
        raise ValueError("z_factor must be finite")
    if not np.all(np.isfinite(rho_arr)) or np.any((rho_arr <= 0.0) | (rho_arr >= 1.0)):
        raise ValueError("rho must satisfy 0 < rho < 1")

    pd_clipped = np.clip(pd_arr, PROB_EPS, 1.0 - PROB_EPS)
    return ndtr((ndtri(pd_clipped) - np.sqrt(rho_arr) * z_arr) / np.sqrt(1.0 - rho_arr))
