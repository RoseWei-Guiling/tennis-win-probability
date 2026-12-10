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


# --------------------------------------------------------------------------
# Stage 4: gradient-boosted trees
# --------------------------------------------------------------------------

import xgboost as xgb  # noqa: E402

from src.features import swap_players  # noqa: E402


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class SymmetricXGB:
    """XGBoost classifier made symmetric in the two players.

    Trees are not symmetric by construction, so (1) every training match is
    added twice, once from each player's side (label flipped), and (2) a
    prediction averages P(1 beats 2) with 1 - P(2 beats 1). The result
    satisfies P(A beats B) = 1 - P(B beats A) exactly.
    """

    features: list[str]
    params: dict = field(default_factory=dict)
    n_estimators: int = 2000
    early_stopping_rounds: int | None = 100
    seed: int = 0
    model: xgb.XGBClassifier = field(init=False, repr=False)

    def _both_sides(self, X: pd.DataFrame, y: np.ndarray | None = None):
        Xs = swap_players(X)
        Xa = pd.concat([X[self.features], Xs[self.features]], ignore_index=True)
        if y is None:
            return Xa
        return Xa, np.r_[y, 1 - y]

    def fit(self, X: pd.DataFrame, y, X_val: pd.DataFrame | None = None, y_val=None) -> "SymmetricXGB":
        Xa, ya = self._both_sides(X, np.asarray(y))
        kw = dict(
            n_estimators=self.n_estimators, objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=self.seed, n_jobs=-1, **self.params,
        )
        fit_kw = {"verbose": False}
        if X_val is not None and self.early_stopping_rounds:
            kw["early_stopping_rounds"] = self.early_stopping_rounds
            Xv, yv = self._both_sides(X_val, np.asarray(y_val))
            fit_kw["eval_set"] = [(Xv, yv)]
        self.model = xgb.XGBClassifier(**kw)
        self.model.fit(Xa, ya, **fit_kw)
        return self

    @property
    def best_n_trees(self) -> int:
        """Trees actually used (best early-stopping iteration + 1, or all)."""
        best = getattr(self.model, "best_iteration", None)
        return int(best) + 1 if best is not None else self.n_estimators

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """P(player 1 wins), symmetrised."""
        p = self.model.predict_proba(X[self.features])[:, 1]
        q = self.model.predict_proba(swap_players(X)[self.features])[:, 1]
        return 0.5 * (p + 1 - q)

    def shap_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-feature contributions (log-odds) for player 1's side of each match."""
        d = xgb.DMatrix(X[self.features])
        contrib = self.model.get_booster().predict(d, pred_contribs=True)
        return pd.DataFrame(contrib[:, :-1], columns=self.features, index=X.index)


@dataclass
class TemperatureScaling:
    """Post-hoc calibration: p' = sigmoid(a * logit(p)), fitted by log loss.

    One parameter and no intercept, so it keeps the model symmetric and
    preserves the ranking of predictions; it can only make the model more or
    less confident overall. a < 1 means the raw model was overconfident.
    """

    a: float = 1.0

    def fit(self, p, y) -> "TemperatureScaling":
        z = _logit(np.asarray(p)).reshape(-1, 1)
        lr = LogisticRegression(fit_intercept=False, alpha=1e-8, max_iter=1000).fit(z, np.asarray(y))
        self.a = float(lr.coef_[0, 0])
        return self

    def transform(self, p) -> np.ndarray:
        return 1 / (1 + np.exp(-self.a * _logit(np.asarray(p))))
