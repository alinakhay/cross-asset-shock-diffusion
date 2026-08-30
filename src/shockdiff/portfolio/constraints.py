from __future__ import annotations

import numpy as np


def validate_weights(
    weights: np.ndarray, max_gross: float, max_position: float, max_abs_net: float = 0.02
) -> None:
    if np.abs(weights).sum() > max_gross + 1e-7:
        raise ValueError("Gross exposure limit exceeded")
    if np.abs(weights).max(initial=0) > max_position + 1e-7:
        raise ValueError("Position limit exceeded")
    if abs(weights.sum()) > max_abs_net + 1e-7:
        raise ValueError("Net exposure limit exceeded")
