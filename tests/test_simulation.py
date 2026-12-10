"""Scoring-rule tests for the structural model: game, tiebreak, set, match."""

from __future__ import annotations

import numpy as np
import pytest

from src.simulation import (
    MatchFormat,
    _set_outcomes,
    _tb_server_is_first,
    format_for,
    match_win_prob,
    match_win_prob_beta,
    p_game,
    p_tiebreak,
    serve_probs,
    simulate_match,
    slam_final_set_rule,
)

FORMATS = [MatchFormat(3, "tb7"), MatchFormat(5, "adv"), MatchFormat(5, "tb10"), MatchFormat(5, "tb7_at_12")]


# ---------------------------------------------------------------- game


def _p_game_brute(p: float) -> float:
    """Sum over every way the server can win, enumerating scores explicitly."""
    q = 1 - p
    total = 0.0
    # win to 0, 15, 30: 4 points won, k lost (k <= 2), last point won
    for k in range(3):
        n_orders = {0: 1, 1: 4, 2: 10}[k]
        total += n_orders * p**4 * q**k
    # via deuce: C(6,3)=20 ways to reach 3-3, then win 2 in a row before losing 2
    total += 20 * p**3 * q**3 * p**2 / (1 - 2 * p * q)
    return total


@pytest.mark.parametrize("p", [0.3, 0.5, 0.62, 0.75, 0.9])
def test_p_game_matches_enumeration(p: float) -> None:
    assert float(p_game(p)) == pytest.approx(_p_game_brute(p))


def test_p_game_edges_and_scores() -> None:
    assert float(p_game(0.5)) == pytest.approx(0.5)
    assert float(p_game(1.0 - 1e-12)) == pytest.approx(1.0)
    assert float(p_game(0.6, 3, 0)) > float(p_game(0.6, 0, 0)) > float(p_game(0.6, 0, 3))  # 40-0 vs 0-40
    assert float(p_game(0.6, 3, 3)) == pytest.approx(0.36 / (0.36 + 0.16))  # deuce
    assert float(p_game(0.6, 4, 3)) == pytest.approx(0.6 + 0.4 * 0.36 / 0.52)  # advantage server
    assert float(p_game(0.6, 4, 2)) == 1.0  # game already won


# ---------------------------------------------------------------- tiebreak


def test_tiebreak_serve_order() -> None:
    # Point 1 by the first server, then two each: A B B A A B B ...
    assert [_tb_server_is_first(n) for n in range(8)] == [True, False, False, True, True, False, False, True]


def test_tiebreak_symmetry_and_equal_players() -> None:
    assert float(p_tiebreak(0.6, 0.6)) == pytest.approx(0.5)
    a = float(p_tiebreak(0.7, 0.6, 7, True))
    b = float(p_tiebreak(0.6, 0.7, 7, True))
    assert a + float(p_tiebreak(0.6, 0.7, 7, False)) == pytest.approx(1.0)  # relabel players
    assert a > 0.5 > b


def test_tiebreak_first_server_does_not_matter() -> None:
    # Known property of the iid model: serving first gives no advantage in a tiebreak.
    for target in (7, 10):
        assert float(p_tiebreak(0.68, 0.61, target, True)) == pytest.approx(float(p_tiebreak(0.68, 0.61, target, False)))


def test_longer_tiebreak_favours_the_better_player() -> None:
    assert float(p_tiebreak(0.68, 0.61, 10)) > float(p_tiebreak(0.68, 0.61, 7)) > 0.5


# ---------------------------------------------------------------- set


@pytest.mark.parametrize("rule", ["tb7", "tb10", "adv", "tb7_at_12"])
def test_set_outcomes_sum_to_one(rule: str) -> None:
    out = _set_outcomes(np.array([0.64]), np.array([0.6]), True, rule)
    assert sum(v[0] for v in out.values()) == pytest.approx(1.0)


def test_next_set_server_follows_game_count() -> None:
    # Server who never loses serve and never breaks: every set goes to a 6-6 tiebreak,
    # which is game 13, served first by the set's first server -> the other player
    # starts the next set.
    out = _set_outcomes(np.array([1 - 1e-12]), np.array([1 - 1e-12]), True, "tb7")
    assert out[(True, True)][0] + out[(False, True)][0] == pytest.approx(0.0, abs=1e-9)


def test_advantage_set_closed_form_matches_simulation() -> None:
    fmt = MatchFormat(5, "adv")
    ex = float(match_win_prob(0.66, 0.64, fmt))
    mc = simulate_match(0.66, 0.64, fmt, n_sims=60_000, seed=3).p_a
    assert mc == pytest.approx(ex, abs=0.008)


# ---------------------------------------------------------------- match


@pytest.mark.parametrize("fmt", FORMATS, ids=lambda f: f"bo{f.best_of}-{f.final_set}")
def test_exact_equals_monte_carlo(fmt: MatchFormat) -> None:
    ex = float(match_win_prob(0.65, 0.62, fmt))
    mc = simulate_match(0.65, 0.62, fmt, n_sims=80_000, seed=11).p_a
    assert mc == pytest.approx(ex, abs=0.006)  # about 3.5 standard errors


@pytest.mark.parametrize("fmt", FORMATS, ids=lambda f: f"bo{f.best_of}-{f.final_set}")
def test_match_symmetry(fmt: MatchFormat) -> None:
    assert float(match_win_prob(0.6, 0.6, fmt)) == pytest.approx(0.5)
    assert float(match_win_prob(0.66, 0.61, fmt)) + float(match_win_prob(0.61, 0.66, fmt)) == pytest.approx(1.0)


def test_first_server_does_not_change_match_probability() -> None:
    for fmt in FORMATS:
        a = float(match_win_prob(0.67, 0.6, fmt, True))
        assert a == pytest.approx(float(match_win_prob(0.67, 0.6, fmt, False)))


def test_best_of_five_favours_the_better_player() -> None:
    assert float(match_win_prob(0.65, 0.62, MatchFormat(5, "tb7"))) > float(match_win_prob(0.65, 0.62, MatchFormat(3, "tb7")))


def test_simulated_scores_are_legal() -> None:
    for fmt in FORMATS:
        r = simulate_match(0.62, 0.6, fmt, n_sims=5_000, seed=5)
        need = fmt.sets_to_win
        assert ((r.sets_a == need) ^ (r.sets_b == need)).all()
        assert (np.minimum(r.sets_a, r.sets_b) < need).all()
        assert (r.points >= need * 24).all()  # at least `need` sets of 6 love-games


def test_vectorised_inputs() -> None:
    pa = np.array([0.6, 0.7, 0.55])
    pb = np.array([0.6, 0.6, 0.65])
    out = match_win_prob(pa, pb, MatchFormat(3, "tb7"))
    assert out.shape == (3,)
    assert out[0] == pytest.approx(0.5) and out[1] > 0.5 > out[2]


# ---------------------------------------------------------------- Beta "momentum"


def test_beta_updating_equals_beta_mixture() -> None:
    fmt = MatchFormat(3, "tb7")
    ex = float(match_win_prob_beta(np.array([0.66]), np.array([0.62]), fmt, n0=60, n_draws=256)[0])
    mc = simulate_match(0.66, 0.62, fmt, n_sims=100_000, seed=8, n0=60).p_a
    assert mc == pytest.approx(ex, abs=0.006)


def test_beta_uncertainty_pulls_towards_even() -> None:
    fmt = MatchFormat(3, "tb7")
    iid = float(match_win_prob(0.68, 0.6, fmt))
    assert 0.5 < float(match_win_prob_beta(np.array([0.68]), np.array([0.6]), fmt, n0=50)[0]) < iid
    assert float(match_win_prob_beta(np.array([0.68]), np.array([0.6]), fmt, n0=1e6)[0]) == pytest.approx(iid, abs=2e-3)


# ---------------------------------------------------------------- formats and inputs


@pytest.mark.parametrize(
    "name, season, rule",
    [("Wimbledon", 2018, "adv"), ("Wimbledon", 2019, "tb7_at_12"), ("Wimbledon", 2022, "tb10"),
     ("Us Open", 2015, "tb7"), ("Australian Open", 2018, "adv"), ("Australian Open", 2019, "tb10"),
     ("Roland Garros", 2021, "adv"), ("Roland Garros", 2022, "tb10")],
)
def test_slam_rules(name: str, season: int, rule: str) -> None:
    assert slam_final_set_rule(name, season) == rule


def test_format_for_skips_non_standard_events() -> None:
    assert format_for("A", "NextGen Finals", 2022, 5) is None
    assert format_for("A", "Laver Cup", 2023, 3) is None
    assert format_for("M", "Miami Masters", 2023, 3) == MatchFormat(3, "tb7")


def test_serve_probs_combination() -> None:
    pa, pb = serve_probs(0.63, 0.03, 0.01, -0.02, 0.0)
    assert pa == pytest.approx(0.63 + 0.03 - 0.0)
    assert pb == pytest.approx(0.63 - 0.02 - 0.01)
