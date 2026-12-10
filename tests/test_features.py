"""Leakage and correctness tests for the Stage 4 features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import POST_MATCH_COLUMNS, PROCESSED_DIR, STAT_FIELDS
from src.elo import run_elo
from src.features import (
    _count_prior_within,
    _decayed_prior_sums,
    _trailing_rate,
    build_features,
    player_history_features,
    swap_players,
)


def test_decayed_prior_sums_excludes_current_row() -> None:
    g = np.array(["a", "a", "a", "b", "b"])
    v = np.array([[1.0], [1.0], [np.nan], [5.0], [1.0]])
    out = _decayed_prior_sums(g, v, halflife=1.0)  # decay 0.5 per match
    np.testing.assert_allclose(out[:, 0], [0.0, 1.0, 1.5, 0.0, 5.0])


def test_trailing_rate_uses_strictly_earlier_dates() -> None:
    df = pd.DataFrame({
        "tour": "atp",
        "tourney_date": pd.to_datetime(["2020-01-06", "2020-01-06", "2020-02-03", "2020-12-01", "2021-06-01", "2022-09-01"]),
        "won": [6.0, 4.0, 9.0, 1.0, 5.0, 5.0],
        "tot": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
    })
    r = _trailing_rate(df, ["tour"], "won", "tot", days=365)
    assert np.isnan(r[0]) and np.isnan(r[1])  # nothing earlier than the first date
    assert r[2] == pytest.approx(0.5)  # same-date rows count only for later dates
    assert r[3] == pytest.approx(19 / 30)  # everything in the previous year
    assert r[4] == pytest.approx(0.1)  # rows older than 365 days drop out
    assert np.isnan(r[5])  # gap of more than a year: no baseline


def test_count_prior_within() -> None:
    g = np.array([1, 1, 1, 2])
    d = pd.to_datetime(["2020-01-01", "2020-01-20", "2020-03-01", "2020-03-01"]).to_numpy()
    np.testing.assert_array_equal(_count_prior_within(g, d, 30), [0, 1, 0, 0])


# ------------------------------------------------------------- leakage on real data

needs_data = pytest.mark.skipif(
    not (PROCESSED_DIR / "matches.parquet").exists(), reason="run `python -m src.data` first"
)


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    m = pd.read_parquet(PROCESSED_DIR / "matches.parquet")
    m = m[(m["tour"] == "atp") & m["season"].between(2014, 2016)].copy()
    m["match_order"] = np.arange(len(m))
    return m.reset_index(drop=True)


def _scramble_from(m: pd.DataFrame, k: int) -> pd.DataFrame:
    """Reverse results and swap all post-match statistics for matches at position >= k."""
    alt = m.copy()
    later = alt.index >= k
    for col in ("id", "name", "hand", "ht", "age", "rank", "rank_points", "seed", "entry", "ioc"):
        w, l = alt[f"winner_{col}"].to_numpy(copy=True), alt[f"loser_{col}"].to_numpy(copy=True)
        alt[f"winner_{col}"], alt[f"loser_{col}"] = np.where(later, l, w), np.where(later, w, l)
    for s in STAT_FIELDS:
        # Also change the numbers themselves, not just who they belong to.
        w, l = alt[f"w_{s}"].to_numpy(copy=True), alt[f"l_{s}"].to_numpy(copy=True)
        alt[f"w_{s}"], alt[f"l_{s}"] = np.where(later, l * 0.5, w), np.where(later, w * 0.5, l)
    alt.loc[later, "games_w"] = alt.loc[later, "games_l"] + 7
    alt.loc[later, "minutes"] = 999
    return alt


@needs_data
@pytest.mark.parametrize("frac", [0.25, 0.6])
def test_player_features_do_not_see_current_or_future_matches(sample: pd.DataFrame, frac: float) -> None:
    k = int(len(sample) * frac)
    alt = _scramble_from(sample, k)
    ref = player_history_features(sample, run_elo(sample)).set_index(["match_id", "player_id"]).sort_index()
    got = player_history_features(alt, run_elo(alt)).set_index(["match_id", "player_id"]).sort_index()
    upto = sample.loc[: k, "match_id"]  # matches before k AND match k itself
    r = ref[ref.index.get_level_values(0).isin(upto)]
    g = got[got.index.get_level_values(0).isin(upto)]
    pd.testing.assert_frame_equal(g, r)
    # The test must be able to fail: later features do change.
    later = ~ref.index.get_level_values(0).isin(upto)
    assert not got[later]["spw_rel"].equals(ref[later]["spw_rel"])


@needs_data
def test_model_matrix_has_no_post_match_columns(sample: pd.DataFrame) -> None:
    _, X = build_features(sample, run_elo(sample))
    bare = {c.split("_", 1)[1] if c[:3] in ("p1_", "p2_") or c.startswith("d_") else c for c in X.columns}
    assert not bare & set(POST_MATCH_COLUMNS)
    assert "y" not in X.columns
    # Height leaks career length through its missingness (see STATIC_FEATURES).
    assert not any(c.endswith("_ht") for c in X.columns)


@needs_data
def test_swap_players_is_an_involution(sample: pd.DataFrame) -> None:
    _, X = build_features(sample.head(500), run_elo(sample.head(500)))
    S = swap_players(X)
    pd.testing.assert_frame_equal(swap_players(S), X)
    np.testing.assert_allclose(S["d_blend"], -X["d_blend"])
    np.testing.assert_allclose(S["p1_blend"], X["p2_blend"])
    np.testing.assert_allclose(S["surface_hard"], X["surface_hard"])
