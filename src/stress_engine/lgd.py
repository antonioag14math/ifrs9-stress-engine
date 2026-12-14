from __future__ import annotations

from typing import Final

import numpy as np
from scipy.special import ndtr, ndtri

PROB_EPS: Final = 1e-6


def _clip_probability(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return np.clip(arr, PROB_EPS, 1.0 - PROB_EPS)


def frye_jacobs_lgd(lgd_ttc: np.ndarray, pd_ttc: np.ndarray, pd_pit: np.ndarray) -> np.ndarray:
    lgd = _clip_probability(lgd_ttc, "lgd_ttc")
    pd_t = _clip_probability(pd_ttc, "pd_ttc")
    pd_p = _clip_probability(pd_pit, "pd_pit")
    lgd_pit = ndtr(ndtri(lgd) + ndtri(pd_p) - ndtri(pd_t))
    return np.clip(lgd_pit, PROB_EPS, 1.0 - PROB_EPS)
