"""Metrics, splits, orientation and model symmetry."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluate import accuracy, assign_split, brier, calibration_table, ece, log_loss, paired_bootstrap
from src.features import baseline_features, orient
from src.models import SymmetricLogit


def test_metrics_known_values() -> None:
    y = np.array([1, 0, 1, 0])
    half = np.full(4, 0.5)
    assert log_loss(y, half) == pytest.approx(np.log(2))
    assert brier(y, half) == pytest.approx(0.25)
    assert accuracy(y, half) == pytest.approx(0.5)
    p = np.array([0.9, 0.1, 0.6, 0.7])
    assert brier(y, p) == pytest.approx((0.01 + 0.01 + 0.16 + 0.49) / 4)
    assert accuracy(y, p) == pytest.approx(0.75)


def test_calibration_perfect_model() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(size=200_000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    assert ece(y, p) < 0.01
    t = calibration_table(y, p)
    assert len(t) == 10 and t["n"].sum() == p.size


def test_paired_bootstrap_detects_better_model() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, size=5000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    d = paired_bootstrap(y, np.full(p.size, 0.5), p)
    assert d.hi < 0  # the true probabilities have lower log loss than a coin flip


def test_splits_are_time_ordered() -> None:
    s = assign_split(np.array([1995, 2018, 2019, 2021, 2022, 2026]))
    assert list(s) == ["train", "train", "valid", "valid", "test", "test"]


def _two_matches() -> pd.DataFrame:
    base = {
        "tour": "atp", "tourney_date": pd.Timestamp("2020-01-06"), "season": 2020, "tourney_name": "T",
        "tourney_level": "A", "surface": "Hard", "best_of": 3, "round": "R32", "outcome": "completed",
    }
    rows = []
    for i in range(400):
        r = dict(base, match_id=f"atp-x-{i}", match_order=i)
        for side, pid, rank in (("winner", 1, 5.0), ("loser", 2, 50.0)):
            r.update({f"{side}_id": pid, f"{side}_name": str(pid), f"{side}_rank": rank,
                      f"{side}_rank_points": 1000.0, f"{side}_age": 25.0, f"{side}_ht": 185.0, f"{side}_hand": "R"})
        rows.append(r)
    return pd.DataFrame(rows)


def test_orientation_is_balanced_and_consistent() -> None:
    o = orient(_two_matches())
    assert 0.4 < o["y"].mean() < 0.6
    winner_is_p1 = o["y"] == 1
    assert (o.loc[winner_is_p1, "p1_id"] == 1).all() and (o.loc[~winner_is_p1, "p2_id"] == 1).all()
    assert orient(_two_matches())["y"].equals(o["y"])  # reproducible


def test_symmetric_logit_swaps_cleanly() -> None:
    o = orient(_two_matches())
    X = baseline_features(o)
    model = SymmetricLogit(["log_rank_diff"]).fit(X, o["y"])
    p = model.predict(X)
    p_swapped = model.predict(-X)
    np.testing.assert_allclose(p + p_swapped, 1.0)
    assert model.coefficients()["log_rank_diff"] > 0  # better rank (smaller number) wins
