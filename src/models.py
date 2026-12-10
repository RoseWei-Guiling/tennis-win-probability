"""Probability models.

Stage 3: logistic regression on antisymmetric difference features. No
intercept, so predictions are exactly symmetric in the two players.
Features are scaled by their standard deviation but not centred (centring
would break the symmetry).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class SymmetricLogit:
    """Logistic regression without intercept on player-1-minus-player-2 features."""

    features: list[str]
    alpha: float = 1.0  # L2 strength (sklearn >= 1.10 name for 1/C); light, as data is large
    pipe: Pipeline = field(init=False, repr=False)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "SymmetricLogit":
        self.pipe = make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(fit_intercept=False, alpha=self.alpha, max_iter=1000),
        )
        self.pipe.fit(X[self.features].to_numpy(), np.asarray(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """P(player 1 wins)."""
        return self.pipe.predict_proba(X[self.features].to_numpy())[:, 1]

    def coefficients(self) -> pd.Series:
        """Coefficients on the original (unscaled) feature units."""
        scaler: StandardScaler = self.pipe[0]
        lr: LogisticRegression = self.pipe[-1]
        return pd.Series(lr.coef_[0] / scaler.scale_, index=self.features)
