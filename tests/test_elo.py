"""Elo correctness and leakage tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.elo import EloParams, expected, run_elo


def _matches(rows: list[tuple[int, int, str]], outcome: str = "completed") -> pd.DataFrame:
    """rows = (winner_id, loser_id, surface), already in time order."""
    return pd.DataFrame(
        {
            "match_id": [f"m{i}" for i in range(len(rows))],
            "match_order": range(len(rows)),
            "winner_id": [r[0] for r in rows],
            "loser_id": [r[1] for r in rows],
            "surface": [r[2] for r in rows],
            "outcome": outcome,
        }
    )


def test_expected_score() -> None:
    assert expected(1500, 1500) == pytest.approx(0.5)
    assert expected(1900, 1500) == pytest.approx(10 / 11)  # 400 points = 10:1 odds
    assert expected(1500, 1700) + expected(1700, 1500) == pytest.approx(1.0)


def test_first_match_update() -> None:
    p = EloParams()
    e = run_elo(_matches([(1, 2, "Hard"), (1, 2, "Hard")]), p)
    first, second = e.iloc[0], e.iloc[1]
    assert first["w_elo"] == first["l_elo"] == p.initial
    assert first["p_winner"] == pytest.approx(0.5)
    delta = p.k(0) * 0.5
    assert second["w_elo"] == pytest.approx(p.initial + delta)
    assert second["l_elo"] == pytest.approx(p.initial - delta)
    assert second["w_n"] == second["l_n"] == 1


def test_surface_ratings_are_separate() -> None:
    e = run_elo(_matches([(1, 2, "Clay"), (2, 1, "Grass")]))
    grass = e.iloc[1]
    # On grass both start fresh, overall ratings already reflect the clay match.
    assert grass["w_selo"] == grass["l_selo"] == 1500
    assert grass["w_elo"] < 1500 < grass["l_elo"]
    assert grass["w_sn"] == grass["l_sn"] == 0


def test_blend_weight() -> None:
    m = _matches([(1, 2, "Clay"), (1, 2, "Grass")])
    only_overall = run_elo(m, EloParams(surface_weight=1.0)).iloc[1]
    only_surface = run_elo(m, EloParams(surface_weight=0.0)).iloc[1]
    assert only_overall["p_winner"] > 0.5
    assert only_surface["p_winner"] == pytest.approx(0.5)


def test_non_updating_outcomes_leave_ratings_alone() -> None:
    m = _matches([(1, 2, "Hard"), (1, 2, "Hard")])
    m.loc[0, "outcome"] = "default"
    e = run_elo(m)
    assert e.iloc[1]["w_elo"] == e.iloc[1]["l_elo"] == 1500


def _per_player(m: pd.DataFrame, e: pd.DataFrame) -> pd.DataFrame:
    """Pre-match ratings keyed by (match, player), whichever side the player is on."""
    w = pd.DataFrame({"match": e.index, "player": m["winner_id"], "elo": e["w_elo"], "selo": e["w_selo"], "n": e["w_n"]})
    l = pd.DataFrame({"match": e.index, "player": m["loser_id"], "elo": e["l_elo"], "selo": e["l_selo"], "n": e["l_n"]})
    return pd.concat([w, l]).sort_values(["match", "player"]).reset_index(drop=True)


def test_no_leakage_from_current_or_future_results() -> None:
    """Pre-match ratings must not change when the result of that match or any later match changes."""
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(300):
        a, b = rng.choice(20, size=2, replace=False)
        rows.append((int(a), int(b), str(rng.choice(["Hard", "Clay", "Grass"]))))
    base = _matches(rows)
    ref = _per_player(base, run_elo(base))
    for k in (0, 150, 299):
        alt = base.copy()
        # Reverse the result of match k and of every later match.
        w, l, later = base["winner_id"].to_numpy(), base["loser_id"].to_numpy(), base.index >= k
        alt["winner_id"], alt["loser_id"] = np.where(later, l, w), np.where(later, w, l)
        got = _per_player(alt, run_elo(alt))
        upto = ref["match"] <= k
        pd.testing.assert_frame_equal(got[upto], ref[upto])
        # Sanity check that the test can fail: later ratings do change.
        if k < 299:
            assert not got[~upto]["elo"].equals(ref[~upto]["elo"])


def test_requires_time_order() -> None:
    m = _matches([(1, 2, "Hard"), (2, 1, "Hard")])
    m["match_order"] = [1, 0]
    with pytest.raises(ValueError):
        run_elo(m)


def test_load_params_round_trip(tmp_path) -> None:
    import json
    from src.elo import EloParams, load_params
    p = EloParams(k_a=35.0, k_c=0.0, surface_weight=0.5)
    cfg = {"atp": {"k_a": p.k_a, "k_b": p.k_b, "k_c": p.k_c, "surface_weight": p.surface_weight,
                   "initial": p.initial, "update_outcomes": sorted(p.update_outcomes)}}
    f = tmp_path / "elo_params.json"
    f.write_text(json.dumps(cfg))
    assert load_params(f) == {"atp": p}
