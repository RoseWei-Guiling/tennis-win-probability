"""Tests for the cleaning rules in ``src/data.py`` (synthetic data, no downloads)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import (
    PROCESSED_DIR,
    STAT_FIELDS,
    classify_outcome,
    clean_matches,
    parse_score,
    set_is_complete,
    summarise_slam_points,
    to_player_matches,
)


# ---------------------------------------------------------------- score parsing


@pytest.mark.parametrize(
    "score, expected",
    [
        ("6-4 6-3", "completed"),
        ("7-6(4) 6-7(5) 7-6(8)", "completed"),
        ("6-4 3-0 RET", "retirement"),
        ("W/O", "walkover"),
        ("Walkover", "walkover"),
        ("6-3 2-1 DEF", "default"),
        ("4-6 7-6(4) 1-0 Default", "default"),
        ("6-6 Played and unfinished", "unfinished"),
        ("&nbsp;", "unknown"),
        (None, "unknown"),
    ],
)
def test_classify_outcome(score: str | None, expected: str) -> None:
    assert classify_outcome(score) == expected


@pytest.mark.parametrize(
    "score, expected",
    [
        ("6-4 6-3", (2, 0, 12, 7)),
        ("4-6 7-6(5) 6-1", (2, 1, 17, 13)),
        ("6-7(3) 6-4 3-6 7-5 10-8", (3, 2, 32, 30)),  # advantage final set
        ("6-4 3-6 [10-8]", (2, 1, 10, 10)),  # match tiebreak counts as one set/game
        ("6-4 3-0 RET", (1, 0, 9, 4)),  # unfinished set is not a set
    ],
)
def test_parse_score(score: str, expected: tuple[int, int, int, int]) -> None:
    assert parse_score(score) == expected


@pytest.mark.parametrize(
    "a, b, done",
    [(6, 4, True), (7, 5, True), (7, 6, True), (6, 5, False), (5, 3, False), (13, 12, True), (12, 10, True), (12, 11, False)],
)
def test_set_is_complete(a: int, b: int, done: bool) -> None:
    assert set_is_complete(a, b) is done
    assert set_is_complete(b, a) is done


# ---------------------------------------------------------------- match cleaning


def _raw_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "tour": "atp",
        "tourney_id": "2019-0001",
        "tourney_name": "Test Open",
        "surface": "Hard",
        "draw_size": 32,
        "tourney_level": "A",
        "tourney_date": 20190107,
        "match_num": 1,
        "score": "6-4 6-4",
        "best_of": 3,
        "round": "R32",
        "minutes": 80,
    }
    for side in ("winner", "loser"):
        row.update(
            {
                f"{side}_id": 1 if side == "winner" else 2,
                f"{side}_seed": np.nan,
                f"{side}_entry": None,
                f"{side}_name": side,
                f"{side}_hand": "R",
                f"{side}_ht": 185,
                f"{side}_ioc": "USA",
                f"{side}_age": 25.0,
                f"{side}_rank": 10,
                f"{side}_rank_points": 1000,
            }
        )
    stats = {"ace": 5, "df": 2, "svpt": 60, "1stIn": 36, "1stWon": 28, "2ndWon": 12, "SvGms": 10, "bpSaved": 2, "bpFaced": 3}
    for p in ("w", "l"):
        row.update({f"{p}_{k}": v for k, v in stats.items()})
    row.update(overrides)
    return row


def test_clean_matches_filters_orders_and_flags() -> None:
    raw = pd.DataFrame(
        [
            _raw_row(match_num=10, round="F"),
            _raw_row(match_num=1, round="R32"),
            _raw_row(match_num=5, round="QF"),
            _raw_row(match_num=6, round="R16", score="W/O"),  # walkover: dropped
            _raw_row(match_num=7, tourney_level="D", tourney_id="2019-D01"),  # Davis Cup: dropped
            _raw_row(match_num=8, round="SF", score="6-4 2-1 RET"),  # kept, flagged
            _raw_row(match_num=9, round="SF", w_1stWon=40),  # 1stWon > 1stIn: stats nulled
            _raw_row(match_num=11, round="R16", surface="clay"),  # lower-case surface fixed
            _raw_row(match_num=12, round="R16", score="6-4"),  # winner short of 2 sets
        ]
    )
    out = clean_matches(raw)
    assert list(out["round"]) == ["R32", "R16", "R16", "QF", "SF", "SF", "F"]
    assert set(out["match_num"]) == {1, 5, 8, 9, 10, 11, 12}
    assert out.set_index("match_num").loc[8, "outcome"] == "retirement"
    assert out.set_index("match_num").loc[12, "outcome"] == "score_inconsistent"
    assert out.set_index("match_num").loc[11, "surface"] == "Clay"
    bad = out.set_index("match_num").loc[9]
    assert pd.isna(bad["w_1stWon"]) and pd.notna(bad["l_1stWon"]) and not bad["stats_available"]
    assert out["match_id"].is_unique


def test_player_matches_are_symmetric() -> None:
    raw = pd.DataFrame([_raw_row(l_1stWon=20, l_2ndWon=10)])
    m = clean_matches(raw)
    m["match_order"] = range(len(m))
    pm = to_player_matches(m)
    assert len(pm) == 2 and pm["won"].tolist() == [1, 0]
    w, l = pm.iloc[0], pm.iloc[1]
    assert w["spw"] == pytest.approx(40 / 60)
    assert l["spw"] == pytest.approx(30 / 60)
    assert w["rpw"] == pytest.approx(1 - l["spw"])
    assert l["rpw"] == pytest.approx(1 - w["spw"])
    assert w["player_id"] == l["opp_id"]


# ---------------------------------------------------------------- slam points


def _points_for(match_id: str, games: list[tuple[int, int]]) -> pd.DataFrame:
    """Build a point log where each set is (p1_games, p2_games); every game is 4-0 to its winner."""
    rows = []
    for set_no, (g1, g2) in enumerate(games, 1):
        order = [1] * g1 + [2] * g2
        for game_no, winner in enumerate(order, 1):
            for _ in range(4):
                rows.append({"match_id": match_id, "SetNo": set_no, "GameNo": game_no, "PointWinner": winner})
    return pd.DataFrame(rows)


def test_summarise_slam_points_rebuilds_results() -> None:
    pts = pd.concat(
        [
            _points_for("2019-wimbledon-1101", [(6, 4), (3, 6), (7, 6), (6, 2)]),  # men, P1 3-1
            _points_for("2019-wimbledon-2101", [(4, 6), (2, 6)]),  # women, P2 2-0
            _points_for("2019-wimbledon-1102", [(6, 4), (6, 3), (2, 1)]),  # men, retirement
        ]
    )
    s = summarise_slam_points(pts)
    assert s.loc["2019-wimbledon-1101", ["p1_sets", "p2_sets", "winner"]].tolist() == [3, 1, 1]
    assert s.loc["2019-wimbledon-2101", ["p1_sets", "p2_sets", "winner"]].tolist() == [0, 2, 2]
    assert not s.loc["2019-wimbledon-1102", "complete"]
    assert s.loc["2019-wimbledon-1102", "winner"] == 0


# ---------------------------------------------------------------- processed tables (if built)


@pytest.mark.skipif(not (PROCESSED_DIR / "matches.parquet").exists(), reason="run `python -m src.data` first")
def test_processed_matches_invariants() -> None:
    m = pd.read_parquet(PROCESSED_DIR / "matches.parquet")
    assert m["match_id"].is_unique
    for _, g in m.groupby("tour"):
        assert g["match_order"].is_monotonic_increasing
        assert g["tourney_date"].is_monotonic_increasing
    assert not m["tourney_level"].isin(["D", "CC", "35+H", "50+H"]).any()
    assert (m["outcome"] != "walkover").all()
    ok = m["stats_available"]
    assert (m.loc[ok, "w_1stWon"] <= m.loc[ok, "w_1stIn"]).all()
    assert set(STAT_FIELDS) <= {c[2:] for c in m.columns if c.startswith("w_")}
