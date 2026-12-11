"""Shared figure style and calibration plot for the notebooks."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import calibration_table


def set_style() -> None:
    """One look for every figure in reports/figures."""
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3})


def plot_calibration(
    ax: plt.Axes,
    y: pd.Series | np.ndarray,
    preds: dict[str, pd.Series | np.ndarray],
    colors: dict[str, str],
    n_bins: int = 10,
    min_n: int = 30,
    marker_size: float = 3.5,
) -> None:
    """Calibration curves (mean prediction vs share won) for several models on one axis.

    Bins with fewer than ``min_n`` matches are dropped: their observed share is
    too noisy to read.
    """
    ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls="--")
    for name, p in preds.items():
        t = calibration_table(y, p, n_bins=n_bins)
        t = t[t["n"] >= min_n]
        ax.plot(t["mean_pred"], t["observed"], marker="o", ms=marker_size, color=colors[name], label=name)
