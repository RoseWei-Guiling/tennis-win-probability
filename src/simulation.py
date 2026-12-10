"""Structural model: point -> game -> set -> match.

Two engines share one set of scoring rules:

* **Exact** (``match_win_prob``): dynamic programming over the score, with the
  repeating states (deuce, long tiebreaks, advantage final sets) solved in
  closed form. Works on NumPy arrays, so thousands of matches (or thousands of
  parameter draws per match) are computed in one call.
* **Monte Carlo** (``simulate_match``): plays points one at a time, vectorised
  across simulations. Used to check the exact engine and for the Beta
  "momentum" variant, and it also returns score distributions.

Inputs are each player's probability of winning a point **on their own
serve**: ``pa`` for A, ``pb`` for B. Points are independent given these
(the iid assumption; the EDA found it reproduces hold rates to within about
0.4 percentage points).

Beta updating ("momentum"). Following my reading of the DraftKings
Engineering write-up: A's serve probability starts as ``Beta(n0*pa, n0*(1-pa))``
and is updated with every point A serves. This is a Polya urn, which by de
Finetti's theorem is the same as drawing ``pa`` once from that Beta and then
playing iid points. So before a match the Beta model equals the iid model
averaged over the Beta, which the exact engine computes quickly
(``match_win_prob_beta``); tests check this against the Monte Carlo urn.

Scoring rules
-------------
* Game: first to 4 points, win by 2.
* Tiebreak (to ``target`` points, win by 2): the player due to serve serves the
  first point, then serve alternates every two points.
* Set: first to 6 games, win by 2; at 6-6 a 7-point tiebreak.
* Deciding set (``final_set``): ``"tb7"`` (as other sets), ``"tb10"`` (10-point
  tiebreak at 6-6, all Slams from 2022), ``"adv"`` (no tiebreak), or
  ``"tb7_at_12"`` (7-point tiebreak at 12-12, Wimbledon 2019-21).
* Serve alternates every game. After a set, the player who did not serve the
  last game (for a tiebreak: who did not serve its first point) serves first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FINAL_SET_RULES = ("tb7", "tb10", "adv", "tb7_at_12")


@dataclass(frozen=True, order=True)
class MatchFormat:
    """Best-of and deciding-set rule."""

    best_of: int = 3
    final_set: str = "tb7"

    def __post_init__(self) -> None:
        if self.best_of not in (3, 5):
            raise ValueError("best_of must be 3 or 5")
        if self.final_set not in FINAL_SET_RULES:
            raise ValueError(f"final_set must be one of {FINAL_SET_RULES}")

    @property
    def sets_to_win(self) -> int:
        return (self.best_of + 1) // 2


def slam_final_set_rule(tourney_name: str, season: int) -> str:
    """Deciding-set rule of a Grand Slam in a given season."""
    name = tourney_name.lower()
    if season >= 2022:
        return "tb10"  # unified rule from 2022
    if "us open" in name:
        return "tb7"
    if "australian" in name:
        return "tb10" if season >= 2019 else "adv"
    if "wimbledon" in name:
        return "tb7_at_12" if season >= 2019 else "adv"
    return "adv"  # Roland Garros before 2022


def format_for(tourney_level: str, tourney_name: str, season: int, best_of: int) -> MatchFormat | None:
    """Format of a tour-level match, or None for events with non-standard scoring."""
    name = tourney_name.lower()
    if "next gen" in name or "nextgen" in name or "laver cup" in name:
        return None  # short sets / match tiebreaks: not modelled
    if tourney_level == "G":
        return MatchFormat(best_of=int(best_of), final_set=slam_final_set_rule(tourney_name, season))
    return MatchFormat(best_of=int(best_of), final_set="tb7")


# --------------------------------------------------------------------------
# Exact engine (NumPy arrays in, arrays out)
# --------------------------------------------------------------------------


def p_game(p: np.ndarray | float, pts_server: int = 0, pts_returner: int = 0) -> np.ndarray:
    """P(server wins the game) from a point score (0, 1, 2, 3 = 0/15/30/40)."""
    p = np.asarray(p, dtype=float)
    q = 1 - p
    deuce = p**2 / (p**2 + q**2)
    memo: dict[tuple[int, int], np.ndarray] = {}

    def f(a: int, b: int) -> np.ndarray:
        if a >= 4 and a - b >= 2:
            return np.ones_like(p)
        if b >= 4 and b - a >= 2:
            return np.zeros_like(p)
        if a >= 3 and b >= 3:  # deuce or advantage: repeating states
            if a == b:
                return deuce
            return p + q * deuce if a > b else p * deuce
        if (a, b) not in memo:
            memo[(a, b)] = p * f(a + 1, b) + q * f(a, b + 1)
        return memo[(a, b)]

    return f(pts_server, pts_returner)


def _tb_server_is_first(n: int) -> bool:
    """Is the tiebreak's first server serving point number n (0-based)?"""
    return ((n + 1) // 2) % 2 == 0


def p_tiebreak(pa: np.ndarray, pb: np.ndarray, target: int = 7, a_serves_first: bool = True) -> np.ndarray:
    """P(A wins a tiebreak to ``target`` points, win by 2)."""
    pa, pb = np.broadcast_arrays(np.asarray(pa, dtype=float), np.asarray(pb, dtype=float))
    # From a tie at target-1 or beyond, the next two points are one on each
    # serve, so the tie repeats until someone wins both.
    win2 = pa * (1 - pb)
    lose2 = (1 - pa) * pb
    tie = win2 / (win2 + lose2)
    memo: dict[tuple[int, int], np.ndarray] = {}

    def f(a: int, b: int) -> np.ndarray:
        if a >= target and a - b >= 2:
            return np.ones_like(pa)
        if b >= target and b - a >= 2:
            return np.zeros_like(pa)
        if a >= target - 1 and b >= target - 1 and a == b:
            return tie
        if (a, b) not in memo:
            first_serves = _tb_server_is_first(a + b)
            a_serving = first_serves == a_serves_first
            p_a_wins_point = pa if a_serving else 1 - pb
            memo[(a, b)] = p_a_wins_point * f(a + 1, b) + (1 - p_a_wins_point) * f(a, b + 1)
        return memo[(a, b)]

    return f(0, 0)


def _set_outcomes(
    pa: np.ndarray, pb: np.ndarray, a_serves_first: bool, rule: str
) -> dict[tuple[bool, bool], np.ndarray]:
    """P(A wins set, A serves first in the next set) for all four combinations."""
    ha = p_game(pa)  # A holds
    hb = p_game(pb)  # B holds
    tb_target = 10 if rule == "tb10" else 7
    tb_at = 12 if rule == "tb7_at_12" else 6
    advantage = rule == "adv"
    zeros = np.zeros_like(ha)
    memo: dict[tuple[int, int], dict] = {}

    def a_serves(ga: int, gb: int) -> bool:
        return ((ga + gb) % 2 == 0) == a_serves_first

    def finished(ga: int, gb: int, a_won: bool) -> dict:
        # Next set: whoever did not serve the last game. The last game was
        # game number ga+gb (1-based), served by the first server if odd.
        last_by_first = (ga + gb) % 2 == 1
        a_last = last_by_first == a_serves_first
        key = (a_won, not a_last)
        out = {k: zeros for k in [(True, True), (True, False), (False, True), (False, False)]}
        out[key] = np.ones_like(ha)
        return out

    def add(x: dict, y: dict, wx: np.ndarray, wy: np.ndarray) -> dict:
        return {k: wx * x[k] + wy * y[k] for k in x}

    def f(ga: int, gb: int) -> dict:
        if ga >= 6 and ga - gb >= 2:
            return finished(ga, gb, True)
        if gb >= 6 and gb - ga >= 2:
            return finished(ga, gb, False)
        # A one-game margin ends the set only right after a tiebreak.
        if not advantage and (ga, gb) == (tb_at + 1, tb_at):
            return finished(ga, gb, True)
        if not advantage and (gb, ga) == (tb_at + 1, tb_at):
            return finished(ga, gb, False)
        if not advantage and ga == gb == tb_at:
            # The tiebreak is game number 2*tb_at + 1; its first server is
            # whoever is due to serve it.
            first_is_a = a_serves(ga, gb)
            p = p_tiebreak(pa, pb, tb_target, a_serves_first=first_is_a)
            return add(f(ga + 1, gb), f(ga, gb + 1), p, 1 - p)
        if advantage and ga >= 5 and gb >= 5 and ga == gb:
            # Advantage set tied at 5-5 or later: two games (one on each
            # serve) either decide it or return to a tie with the same server.
            a_first = a_serves(ga, gb)
            hold_first = ha if a_first else hb
            hold_second = hb if a_first else ha
            # P(first server's side wins both games) etc.
            p_first_both = hold_first * (1 - hold_second)
            p_second_both = (1 - hold_first) * hold_second
            p_a_both = p_first_both if a_first else p_second_both
            p_b_both = p_second_both if a_first else p_first_both
            denom = p_a_both + p_b_both
            win, lose = finished(ga + 2, gb, True), finished(ga, gb + 2, False)
            return add(win, lose, p_a_both / denom, p_b_both / denom)
        if (ga, gb) not in memo:
            p_a_game = ha if a_serves(ga, gb) else 1 - hb
            memo[(ga, gb)] = add(f(ga + 1, gb), f(ga, gb + 1), p_a_game, 1 - p_a_game)
        return memo[(ga, gb)]

    return f(0, 0)


def match_win_prob(
    pa: np.ndarray | float, pb: np.ndarray | float, fmt: MatchFormat = MatchFormat(), a_serves_first: bool | None = None
) -> np.ndarray:
    """Exact P(A wins the match). ``a_serves_first=None`` averages over the coin toss."""
    pa, pb = np.broadcast_arrays(np.asarray(pa, dtype=float), np.asarray(pb, dtype=float))
    if a_serves_first is None:
        return 0.5 * (match_win_prob(pa, pb, fmt, True) + match_win_prob(pa, pb, fmt, False))
    regular = {s: _set_outcomes(pa, pb, s, "tb7") for s in (True, False)}
    final = {s: _set_outcomes(pa, pb, s, fmt.final_set) for s in (True, False)}
    need = fmt.sets_to_win
    memo: dict[tuple[int, int, bool], np.ndarray] = {}

    def f(sa: int, sb: int, a_first: bool) -> np.ndarray:
        if sa == need:
            return np.ones_like(pa)
        if sb == need:
            return np.zeros_like(pa)
        key = (sa, sb, a_first)
        if key not in memo:
            outcomes = final[a_first] if sa == sb == need - 1 else regular[a_first]
            memo[key] = sum(prob * f(sa + int(a_won), sb + int(not a_won), nxt)
                            for (a_won, nxt), prob in outcomes.items())
        return memo[key]

    return f(0, 0, a_serves_first)


def match_win_prob_beta(
    pa: np.ndarray, pb: np.ndarray, fmt: MatchFormat, n0: float, n_draws: int = 64, seed: int = 0
) -> np.ndarray:
    """P(A wins) when each serve probability is uncertain: p ~ Beta(n0*p, n0*(1-p)).

    Equivalent, before the match, to the Beta-updated ("momentum") simulation.
    Uses the same random draws for every match (common random numbers), mapped
    through each match's Beta quantile function, so results are smooth in the
    inputs.
    """
    from scipy.stats import beta as beta_dist

    pa, pb = np.atleast_1d(np.asarray(pa, dtype=float)), np.atleast_1d(np.asarray(pb, dtype=float))
    rng = np.random.default_rng(seed)
    u = (np.arange(n_draws) + rng.uniform(size=(2, n_draws))) / n_draws  # stratified
    rng.shuffle(u[1])
    qa = beta_dist.ppf(u[0][None, :], n0 * pa[:, None], n0 * (1 - pa[:, None]))
    qb = beta_dist.ppf(u[1][None, :], n0 * pb[:, None], n0 * (1 - pb[:, None]))
    return match_win_prob(qa, qb, fmt).mean(axis=1)


# --------------------------------------------------------------------------
# Monte Carlo engine
# --------------------------------------------------------------------------


@dataclass
class SimResult:
    """Outcome of ``n_sims`` simulated matches."""

    a_won: np.ndarray  # bool per simulation
    sets_a: np.ndarray
    sets_b: np.ndarray
    points: np.ndarray  # total points played

    @property
    def p_a(self) -> float:
        return float(self.a_won.mean())


def simulate_match(
    pa: float,
    pb: float,
    fmt: MatchFormat = MatchFormat(),
    n_sims: int = 10_000,
    seed: int | None = 0,
    a_serves_first: bool | None = None,
    n0: float | None = None,
    max_points: int = 5000,
) -> SimResult:
    """Play ``n_sims`` matches point by point (vectorised across simulations).

    With ``n0`` set, each player's serve probability follows the Beta-updating
    rule: it starts at Beta(n0*p, n0*(1-p)) and the posterior mean after every
    serve point is used for the next one.
    """
    rng = np.random.default_rng(seed)
    n = n_sims
    a_first = rng.random(n) < 0.5 if a_serves_first is None else np.full(n, a_serves_first)

    sets_a = np.zeros(n, int); sets_b = np.zeros(n, int)
    ga = np.zeros(n, int); gb = np.zeros(n, int)
    pa_pts = np.zeros(n, int); pb_pts = np.zeros(n, int)
    a_serving = a_first.copy()  # server of the current game (or tiebreak's first server)
    in_tb = np.zeros(n, bool)
    tb_first_a = np.zeros(n, bool)
    done = np.zeros(n, bool)
    points = np.zeros(n, int)
    # Beta state: alpha/beta pseudo-counts of serve points won/lost
    if n0 is not None:
        al_a, be_a = np.full(n, n0 * pa), np.full(n, n0 * (1 - pa))
        al_b, be_b = np.full(n, n0 * pb), np.full(n, n0 * (1 - pb))

    need = fmt.sets_to_win
    for _ in range(max_points):
        live = ~done
        if not live.any():
            break
        deciding = (sets_a == need - 1) & (sets_b == need - 1)
        # Who serves this point?
        tb_n = pa_pts + pb_pts
        tb_first_serving = ((tb_n + 1) // 2) % 2 == 0
        server_a = np.where(in_tb, tb_first_serving == tb_first_a, a_serving)
        if n0 is None:
            p_srv = np.where(server_a, pa, pb)
        else:
            p_srv = np.where(server_a, al_a / (al_a + be_a), al_b / (al_b + be_b))
        server_won = rng.random(n) < p_srv
        a_won_pt = server_won == server_a
        if n0 is not None:
            upd = live
            al_a += upd & server_a & server_won; be_a += upd & server_a & ~server_won
            al_b += upd & ~server_a & server_won; be_b += upd & ~server_a & ~server_won
        pa_pts += live & a_won_pt
        pb_pts += live & ~a_won_pt
        points += live

        # Game / tiebreak end
        tb_target = np.where(deciding & (fmt.final_set == "tb10"), 10, 7)
        target = np.where(in_tb, tb_target, 4)
        a_game = live & (pa_pts >= target) & (pa_pts - pb_pts >= 2)
        b_game = live & (pb_pts >= target) & (pb_pts - pa_pts >= 2)
        ended = a_game | b_game
        ga += a_game; gb += b_game
        # The next game's server: opposite of this game's server
        # (for a tiebreak, opposite of its first server).
        this_server_a = np.where(in_tb, tb_first_a, a_serving)
        a_serving = np.where(ended, ~this_server_a, a_serving)
        pa_pts[ended] = 0; pb_pts[ended] = 0
        was_tb = in_tb & ended
        in_tb = in_tb & ~ended

        # Set end
        hi, lo = np.maximum(ga, gb), np.minimum(ga, gb)
        set_over = ended & (((hi >= 6) & (hi - lo >= 2)) | was_tb)
        sets_a += set_over & (ga > gb)
        sets_b += set_over & (gb > ga)
        ga[set_over] = 0; gb[set_over] = 0
        done |= (sets_a == need) | (sets_b == need)

        # Tiebreak start?
        deciding = (sets_a == need - 1) & (sets_b == need - 1)
        if fmt.final_set == "adv":
            tb_games = np.where(deciding, -1, 6)
        elif fmt.final_set == "tb7_at_12":
            tb_games = np.where(deciding, 12, 6)
        else:
            tb_games = np.full(n, 6)
        start_tb = ended & ~set_over & ~done & (ga == gb) & (ga == tb_games)
        tb_first_a = np.where(start_tb, a_serving, tb_first_a)
        in_tb |= start_tb
    return SimResult(a_won=sets_a == need, sets_a=sets_a, sets_b=sets_b, points=points)


# --------------------------------------------------------------------------
# Serve probabilities from player strengths
# --------------------------------------------------------------------------


def serve_probs(base: np.ndarray, serve_a, return_a, serve_b, return_b, scale: float = 1.0):
    """Barnett-Clarke style combination of serve and return strengths.

    ``base`` is the tour-surface average serve-point win rate; ``serve_*`` and
    ``return_*`` are each player's serve and return points won *above average*
    (Stage 4's opponent-adjusted, shrunk estimates). A's serve probability
    against B = base + A's serve edge - B's return edge. ``scale`` multiplies
    the edges (tuned on validation).
    """
    pa = base + scale * (np.asarray(serve_a) - np.asarray(return_b))
    pb = base + scale * (np.asarray(serve_b) - np.asarray(return_a))
    return np.clip(pa, 0.3, 0.95), np.clip(pb, 0.3, 0.95)
