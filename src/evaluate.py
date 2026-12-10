"""Time-based splits and probability metrics.

Every model is judged on the same matches with the same metrics:

* **log loss** (headline): punishes confident wrong answers hardest;
* **Brier score**: mean squared error of the probability;
* **accuracy**: reported, but a "pick the better-ranked player" rule already
  gets about 65%, so it says little about probability quality;
* **expected calibration error (ECE)** and calibration tables: does "70%"
  happen about 70% of the time?
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Time-based splits only (never shuffled). Seasons are taken from the
# tournament id, so a late-December event counts towards the season it
# belongs to.
TRAIN_END = 2018
VALID_START, VALID_END = 2019, 2021
TEST_START = 2022

EPS = 1e-12


def assign_split(season: pd.Series | np.ndarray) -> np.ndarray:
    """Label each season 'train', 'valid' or 'test'."""
    s = np.asarray(season)
    return np.select(
        [s <= TRAIN_END, (s >= VALID_START) & (s <= VALID_END), s >= TEST_START],
        ["train", "valid", "test"],
        default="unused",
    )


def _arrays(y: object, p: object) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    if y_arr.shape != p_arr.shape:
        raise ValueError("y and p must have the same shape")
    if np.isnan(p_arr).any():
        raise ValueError("predictions contain NaN")
    return y_arr, p_arr


def log_loss(y: object, p: object) -> float:
    """Mean negative log-likelihood (natural log). 0.693 = coin flip."""
    y_arr, p_arr = _arrays(y, p)
    return float(-np.mean(y_arr * np.log(p_arr) + (1 - y_arr) * np.log(1 - p_arr)))


def brier(y: object, p: object) -> float:
    """Mean squared error of the probability. 0.25 = coin flip."""
    y_arr, p_arr = _arrays(y, p)
    return float(np.mean((p_arr - y_arr) ** 2))


def accuracy(y: object, p: object) -> float:
    """Share of matches where the side given > 50% won (ties count as half)."""
    y_arr, p_arr = _arrays(y, p)
    hit = np.where(p_arr == 0.5, 0.5, (p_arr > 0.5) == (y_arr == 1))
    return float(np.mean(hit))


def calibration_table(y: object, p: object, n_bins: int = 10) -> pd.DataFrame:
    """Observed win rate per bin of predicted probability (equal-width bins)."""
    y_arr, p_arr = _arrays(y, p)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p_arr, edges[1:-1]), 0, n_bins - 1)
    df = pd.DataFrame({"bin": idx, "p": p_arr, "y": y_arr})
    out = df.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"))
    out["lo"], out["hi"] = edges[out.index], edges[out.index + 1]
    return out[["lo", "hi", "n", "mean_pred", "observed"]].reset_index(drop=True)


def ece(y: object, p: object, n_bins: int = 10) -> float:
    """Expected calibration error: bin-size-weighted |observed - predicted|."""
    t = calibration_table(y, p, n_bins)
    return float(np.sum(t["n"] * (t["observed"] - t["mean_pred"]).abs()) / t["n"].sum())


def evaluate(y: object, p: object) -> dict[str, float]:
    """All headline metrics for one set of predictions."""
    y_arr = np.asarray(y)
    return {
        "n": int(len(y_arr)),
        "log_loss": log_loss(y, p),
        "brier": brier(y, p),
        "accuracy": accuracy(y, p),
        "ece": ece(y, p),
    }


@dataclass(frozen=True)
class PairedDiff:
    """Difference in a metric between two models on the same matches."""

    metric: str
    diff: float  # model_b - model_a (negative = b is better for losses)
    lo: float  # 95% bootstrap interval
    hi: float


def paired_bootstrap(
    y: object, p_a: object, p_b: object, metric: str = "log_loss", n_boot: int = 2000, seed: int = 0
) -> PairedDiff:
    """Bootstrap the per-match metric difference between two models.

    Resampling matches (not models) keeps the pairing, so the interval says
    whether model b's improvement over model a is bigger than sampling noise.
    """
    y_arr, pa = _arrays(y, p_a)
    _, pb = _arrays(y, p_b)
    if metric == "log_loss":
        la = -(y_arr * np.log(pa) + (1 - y_arr) * np.log(1 - pa))
        lb = -(y_arr * np.log(pb) + (1 - y_arr) * np.log(1 - pb))
    elif metric == "brier":
        la, lb = (pa - y_arr) ** 2, (pb - y_arr) ** 2
    else:
        raise ValueError(f"unsupported metric {metric!r}")
    d = lb - la
    rng = np.random.default_rng(seed)
    boots = np.concatenate(
        [d[rng.integers(0, len(d), size=(min(200, n_boot - i), len(d)))].mean(axis=1) for i in range(0, n_boot, 200)]
    )
    return PairedDiff(metric, float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))
