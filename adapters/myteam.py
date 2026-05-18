from __future__ import annotations

from typing import Any

import numpy as np

from adapter import Adapter


class Engine(Adapter):

    def __init__(
        self,
        stored_patterns: np.ndarray,
        model_params: dict[str, Any]
    ) -> None:

        self.X = stored_patterns
        self.N = stored_patterns.shape[1]

    def predict_precision(
        self,
        corrupted_query: np.ndarray
    ) -> np.ndarray:

        q = corrupted_query
        X = self.X

        similarities = X @ q

        exp_s = np.exp(
            similarities - similarities.max()
        )

        prob = exp_s / exp_s.sum()

        prototype = prob @ X

        residual = np.abs(q - prototype)

        reliability = 1.0 / (
            residual + 1e-3
        )

        weighted = prob[:, None] * X

        cov = np.cov(weighted.T)

        curvature = np.diag(cov)

        precision = 1.0 / np.sqrt(
            curvature + 1e-6
        )

        precision *= reliability

        precision /= precision.mean()

        precision = np.clip(
            precision,
            0.1,
            10.0
        )

        return precision