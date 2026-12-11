"""Turn winner/loser rows into model rows, and build pre-match features.

The raw tables are written from the winner's side, so "player 1 = winner"
would leak the label. ``orient`` assigns player 1 / player 2 by a hash of the
match id: about half the rows have the winner as player 1, the assignment is
reproducible, and it does not depend on anything about the match.

All features are **differences** (player 1 minus player 2), so swapping the
players flips every feature's sign. Models are fitted without an intercept,
which makes the predicted probability exactly symmetric:
P(1 beats 2) = 1 - P(2 beats 1).

Stage 3 features only use the rating before the match and the ranking
published before the event. Stage 4 extends this module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.elo import EloParams, run_elo
from src.evaluate import assign_split

LN10_400 = np.log(10) / 400  # converts an Elo difference to log-odds units

# An unranked player is treated as ranked just below the deepest rank seen.
UNRANKED = 2000.0

PLAYER_COLS = ("id", "name", "rank", "rank_points", "age", "ht", "hand")
ELO_COLS = ("elo", "selo", "blend", "n", "sn")


def _flip(match_ids: pd.Series) -> np.ndarray:
    """True where the loser becomes player 1 (deterministic, ~50%)."""
    h = pd.util.hash_pandas_object(match_ids, index=False).to_numpy()
    return (h % 2).astype(bool)


def orient(matches: pd.DataFrame, elo: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per match with player 1 / player 2 columns and label ``y``.

    ``y`` = 1 if player 1 won. If ``elo`` (output of ``elo.run_elo``) is given,
    pre-match ratings are attached as ``p1_elo``, ``p2_elo`` etc., and the Elo
    probability for player 1 as ``p_elo``.
    """
    m = matches
    if elo is not None:
        m = m.merge(elo, on="match_id", how="left", validate="one_to_one")
    flip = _flip(m["match_id"])
    keep = ["match_id", "tour", "match_order", "tourney_date", "season", "tourney_name", "tourney_level",
            "surface", "best_of", "round", "outcome"]
    out = m[keep].copy()
    out["split"] = assign_split(out["season"])
    out["y"] = np.where(flip, 0, 1)

    pairs = [(f"winner_{c}", f"loser_{c}", c) for c in PLAYER_COLS]
    if elo is not None:
        pairs += [(f"w_{c}", f"l_{c}", c) for c in ELO_COLS]
    for wcol, lcol, name in pairs:
        w, l = m[wcol].to_numpy(), m[lcol].to_numpy()
        out[f"p1_{name}"] = np.where(flip, l, w)
        out[f"p2_{name}"] = np.where(flip, w, l)
    if elo is not None:
        out["p_elo"] = np.where(flip, 1 - m["p_winner"].to_numpy(), m["p_winner"].to_numpy())
    return out.reset_index(drop=True)


def baseline_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stage 3 features. Positive values favour player 1.

    * ``log_rank_diff`` = log(rank 2) - log(rank 1): rank gaps matter in ratio
      terms (1 vs 2 is a bigger gap than 101 vs 102).
    * ``rank_missing_diff``: unranked flag of player 2 minus player 1, so the
      model can treat imputed ranks differently.
    * ``elo_logit``: blended Elo difference in log-odds units (coefficient 1
      reproduces raw Elo exactly).
    * ``elo_overall_logit`` / ``elo_surface_logit``: the two components, so
      the regression can learn its own blend.
    """
    r1 = pd.to_numeric(df["p1_rank"], errors="coerce")
    r2 = pd.to_numeric(df["p2_rank"], errors="coerce")
    f = pd.DataFrame(index=df.index)
    f["log_rank_diff"] = np.log(r2.fillna(UNRANKED)) - np.log(r1.fillna(UNRANKED))
    f["rank_missing_diff"] = r2.isna().astype(float) - r1.isna().astype(float)
    if "p1_blend" in df:
        f["elo_logit"] = LN10_400 * (df["p1_blend"] - df["p2_blend"])
        f["elo_overall_logit"] = LN10_400 * (df["p1_elo"] - df["p2_elo"])
        f["elo_surface_logit"] = LN10_400 * (df["p1_selo"] - df["p2_selo"])
    return f


# ==========================================================================
# Stage 4: player history features
# ==========================================================================
#
# Every feature below is computed for (match, player) from that player's
# *earlier* matches only: rows are processed in ``match_order`` and each
# row's value is read before the row itself is added. Earlier rounds of the
# same event count as earlier (they were played first). The leakage test in
# tests/test_features.py changes results and statistics from match k onward
# and checks that no feature for matches up to k moves.
#
# Constants come from the EDA (notebooks/01_eda.ipynb):
# * serve/return rates are noisy: split-half reliability about 0.5 at
#   600 serve points and about 1,000 return points, so rates are shrunk
#   towards the tour average with those pseudo-counts;
# * serve rates drift by era and differ by surface, so they are expressed
#   relative to the tour (and tour-surface) average over the previous year.

SERVE_HALFLIFE = 50  # matches; serve/return skill changes slowly
FORM_HALFLIFE = 10  # matches; recent results
N0_SERVE = 600.0  # pseudo-count (serve points) for shrinking serve rates
N0_RETURN = 1000.0  # pseudo-count (return points) for return rates
N0_SURFACE = 400.0  # pseudo-count for the surface-specific serve/return deviation
BASELINE_DAYS = 365
DEFAULT_SPW = 0.60  # used only when a tour has no earlier year of stats

PLAYER_FEATURES = [
    "days_since_last", "matches_30d", "matches_365d",
    "event_matches_before", "event_games_before",
    "form", "form_vs_elo",
    "spw_rel", "rpw_rel", "serve_adj", "return_adj", "serve_surface_rel", "return_surface_rel",
    "srv_pts_seen", "h2h_n", "h2h_rate",
]


def _decayed_prior_sums(groups: np.ndarray, values: np.ndarray, halflife: float) -> np.ndarray:
    """Exponentially decayed sums of *earlier* rows within each group.

    ``groups`` must be sorted so each group's rows are contiguous and in time
    order. For row i the result is sum_j<i decay**(i-j-1) * values[j] over the
    same group (NaN values contribute nothing). The current row is excluded.
    """
    decay = 0.5 ** (1.0 / halflife)
    vals = np.nan_to_num(values.astype(float))
    out = np.empty_like(vals)
    state = np.zeros(vals.shape[1])
    prev = None
    for i in range(len(groups)):
        if groups[i] != prev:
            state[:] = 0.0
            prev = groups[i]
        out[i] = state
        state = state * decay + vals[i]
    return out


def _trailing_rate(df: pd.DataFrame, keys: list[str], won: str, tot: str, days: int = BASELINE_DAYS) -> np.ndarray:
    """won/tot summed over all rows of the same ``keys`` dated in [date - days, date).

    Strictly earlier dates only, so a whole event (which shares one date) never
    sees its own matches. NaN where there is no earlier data.
    """
    daily = df.groupby(keys + ["tourney_date"], sort=True)[[won, tot]].sum(min_count=1).fillna(0.0)
    rates = []
    for _, g in daily.groupby(level=list(range(len(keys))), sort=False):
        dates = g.index.get_level_values("tourney_date").to_numpy()
        cw = np.concatenate([[0.0], np.cumsum(g[won].to_numpy())])
        ct = np.concatenate([[0.0], np.cumsum(g[tot].to_numpy())])
        lo = np.searchsorted(dates, dates - np.timedelta64(days, "D"), side="left")
        hi = np.arange(len(dates))  # rows before this date
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (cw[hi] - cw[lo]) / (ct[hi] - ct[lo])
        rates.append(pd.Series(np.where(ct[hi] - ct[lo] > 0, r, np.nan), index=g.index))
    rate = pd.concat(rates).rename("rate")
    return df[keys + ["tourney_date"]].merge(rate.reset_index(), on=keys + ["tourney_date"], how="left")["rate"].to_numpy()


def _count_prior_within(groups: np.ndarray, dates: np.ndarray, days: int) -> np.ndarray:
    """Number of earlier rows in the same group dated within the last ``days``."""
    out = np.zeros(len(groups), dtype=int)
    start = 0
    for end in np.flatnonzero(np.r_[groups[1:] != groups[:-1], True]) + 1:
        d = dates[start:end]
        lo = np.searchsorted(d, d - np.timedelta64(days, "D"), side="left")
        out[start:end] = np.arange(end - start) - lo
        start = end
    return out


def player_history_features(matches: pd.DataFrame, elo: pd.DataFrame) -> pd.DataFrame:
    """Pre-match features for every (match, player), from earlier matches only.

    ``matches``: one tour's clean match table (``data.load_matches``).
    ``elo``: that tour's ``elo.run_elo`` output (pre-match ratings).
    Returns one row per (match_id, player_id) with ``PLAYER_FEATURES``.
    """
    from src.data import to_player_matches  # local import: data.py imports nothing from here

    pm = to_player_matches(matches)
    pm = pm.merge(elo[["match_id", "p_winner"]], on="match_id", how="left")
    pm["p_pre"] = np.where(pm["won"] == 1, pm["p_winner"], 1 - pm["p_winner"])  # pre-match Elo chance
    stats_ok = pm["svpt"].notna() & pm["opp_svpt"].notna()
    pm["srv_won"] = (pm["1stWon"] + pm["2ndWon"]).where(stats_ok)
    pm["srv_pts"] = pm["svpt"].where(stats_ok)
    pm["ret_won"] = (pm["opp_svpt"] - pm["opp_1stWon"] - pm["opp_2ndWon"]).where(stats_ok)
    pm["ret_pts"] = pm["opp_svpt"].where(stats_ok)

    # Era baselines: tour (and tour-surface) average serve-point win rate over the previous year.
    b = _trailing_rate(pm, ["tour"], "srv_won", "srv_pts")
    pm["base_spw"] = np.where(np.isnan(b), DEFAULT_SPW, b)
    bs = _trailing_rate(pm, ["tour", "surface"], "srv_won", "srv_pts")
    pm["base_spw_surf"] = np.where(np.isnan(bs), pm["base_spw"], bs)

    pm = pm.sort_values(["player_id", "match_order"], kind="mergesort").reset_index(drop=True)
    gid = pm["player_id"].to_numpy()
    out = pd.DataFrame({"match_id": pm["match_id"], "player_id": pm["player_id"]})
    # Era baselines (same for both players; used by the simulator, not as model features)
    out["base_spw"] = pm["base_spw"]
    out["base_spw_surf"] = pm["base_spw_surf"]

    # --- activity and fatigue
    dates = pm["tourney_date"].to_numpy()
    prev_date = pm.groupby("player_id")["tourney_date"].shift()
    out["days_since_last"] = (pm["tourney_date"] - prev_date).dt.days
    out["matches_30d"] = _count_prior_within(gid, dates, 30)
    out["matches_365d"] = _count_prior_within(gid, dates, 365)
    ev = pm.groupby(["player_id", "tourney_id"])
    out["event_matches_before"] = ev.cumcount()
    games = pm["games_played"].fillna(0)
    out["event_games_before"] = games.groupby([pm["player_id"], pm["tourney_id"]]).cumsum() - games

    # --- recent results, raw and relative to what Elo expected
    form = _decayed_prior_sums(gid, np.c_[pm["won"], np.ones(len(pm)), pm["won"] - pm["p_pre"]], FORM_HALFLIFE)
    out["form"] = (form[:, 0] + 1.5) / (form[:, 1] + 3.0)  # shrunk towards 50%
    out["form_vs_elo"] = form[:, 2] / (form[:, 1] + 3.0)

    # --- serve and return, pass 1: shrunk rates relative to the era baseline
    base = pm["base_spw"].to_numpy()
    srv = _decayed_prior_sums(
        gid, pm[["srv_won", "srv_pts", "ret_won", "ret_pts"]].to_numpy(), SERVE_HALFLIFE
    )
    # Each earlier match is compared with the baseline of *its* date, so old
    # matches from a different era are judged against their own era.
    exc_srv = pm["srv_won"] - pm["srv_pts"] * base
    exc_ret = pm["ret_won"] - pm["ret_pts"] * (1 - base)
    exc = _decayed_prior_sums(gid, np.c_[exc_srv, exc_ret], SERVE_HALFLIFE)
    out["spw_rel"] = exc[:, 0] / (srv[:, 1] + N0_SERVE)
    out["rpw_rel"] = exc[:, 1] / (srv[:, 3] + N0_RETURN)
    out["srv_pts_seen"] = srv[:, 1]

    # --- pass 2: opponent-adjusted. Expected serve rate against this opponent
    # = baseline - opponent's pre-match return strength (and vice versa).
    opp_pre = out.rename(columns={"player_id": "opp_id", "spw_rel": "opp_spw_rel", "rpw_rel": "opp_rpw_rel"})[
        ["match_id", "opp_id", "opp_spw_rel", "opp_rpw_rel"]
    ]
    pm = pm.merge(opp_pre, on=["match_id", "opp_id"], how="left", validate="one_to_one")
    adj_srv = pm["srv_won"] - pm["srv_pts"] * (base - pm["opp_rpw_rel"])
    adj_ret = pm["ret_won"] - pm["ret_pts"] * ((1 - base) - pm["opp_spw_rel"])
    adj = _decayed_prior_sums(gid, np.c_[adj_srv, adj_ret], SERVE_HALFLIFE)
    out["serve_adj"] = adj[:, 0] / (srv[:, 1] + N0_SERVE)
    out["return_adj"] = adj[:, 1] / (srv[:, 3] + N0_RETURN)

    # --- surface-specific deviation from the player's own overall level
    # (shrunk towards 0 = "plays like everywhere else").
    bsurf = pm["base_spw_surf"].to_numpy()
    sgid = (pm["player_id"].astype(str) + "|" + pm["surface"]).to_numpy()
    order = np.lexsort((pm["match_order"].to_numpy(), sgid))
    s_vals = np.c_[
        pm["srv_won"] - pm["srv_pts"] * bsurf, pm["srv_pts"],
        pm["ret_won"] - pm["ret_pts"] * (1 - bsurf), pm["ret_pts"],
    ][order]
    s_sums = np.empty_like(s_vals)
    s_sums[order] = _decayed_prior_sums(sgid[order], s_vals, SERVE_HALFLIFE)
    out["serve_surface_rel"] = s_sums[:, 0] / (s_sums[:, 1] + N0_SURFACE) - out["spw_rel"] * s_sums[:, 1] / (s_sums[:, 1] + N0_SURFACE)
    out["return_surface_rel"] = s_sums[:, 2] / (s_sums[:, 3] + N0_SURFACE) - out["rpw_rel"] * s_sums[:, 3] / (s_sums[:, 3] + N0_SURFACE)

    # --- head to head (earlier meetings only)
    h = pm.groupby(["player_id", "opp_id"])
    out["h2h_n"] = h.cumcount()
    h2h_wins = h["won"].cumsum() - pm["won"]  # earlier meetings only
    out["h2h_rate"] = (h2h_wins + 1) / (out["h2h_n"] + 2)

    return out


# Context features shared by both players (unchanged when the players are swapped)
CONTEXT_FEATURES = ["surface_hard", "surface_clay", "surface_grass", "best_of_5", "event_tier", "round_rank", "draw_size_log"]
# Per-player static features from the match row.
# Height is deliberately NOT used: the dataset records height far more often
# for players who went on to long careers (WTA: 17% of players with <= 5 tour
# matches vs 90% with 100+), so "height is known" leaks future success.
# Found in Stage 4 when height ranked third in WTA feature importance.
STATIC_FEATURES = ["elo", "selo", "blend", "n", "sn", "log_rank", "unranked", "log_rank_points", "age", "lefty"]

_TIER = {"G": 4, "F": 3, "M": 2, "PM": 2, "W": 2, "T1": 2, "P": 1.5, "T2": 1.5, "O": 1.5}  # everything else 1


def build_features(matches: pd.DataFrame, elo: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Oriented match table and its model features for one tour.

    Returns ``(df, X)``: ``df`` is ``orient(matches, elo)`` (labels, ids,
    split); ``X`` holds ``p1_*`` and ``p2_*`` player features, ``d_*``
    differences (player 1 minus player 2), and context columns.
    """
    df = orient(matches, elo)
    hist = player_history_features(matches, elo)
    X = pd.DataFrame(index=df.index)

    def player_block(prefix: str) -> pd.DataFrame:
        blk = df[["match_id", f"{prefix}_id"]].rename(columns={f"{prefix}_id": "player_id"})
        blk = blk.merge(hist, on=["match_id", "player_id"], how="left", validate="one_to_one")
        rank = pd.to_numeric(df[f"{prefix}_rank"], errors="coerce")
        blk["log_rank"] = np.log(rank.fillna(UNRANKED)).to_numpy()
        blk["unranked"] = rank.isna().astype(float).to_numpy()
        blk["log_rank_points"] = np.log1p(pd.to_numeric(df[f"{prefix}_rank_points"], errors="coerce")).to_numpy()
        blk["age"] = pd.to_numeric(df[f"{prefix}_age"], errors="coerce").to_numpy()
        blk["lefty"] = (df[f"{prefix}_hand"] == "L").astype(float).to_numpy()
        for c in ("elo", "selo", "blend", "n", "sn"):
            blk[c] = df[f"{prefix}_{c}"].to_numpy()
        return blk

    b1, b2 = player_block("p1"), player_block("p2")
    df["base_spw"] = b1["base_spw"].to_numpy()
    df["base_spw_surf"] = b1["base_spw_surf"].to_numpy()
    for c in PLAYER_FEATURES + STATIC_FEATURES:
        X[f"p1_{c}"] = b1[c].to_numpy()
        X[f"p2_{c}"] = b2[c].to_numpy()
        X[f"d_{c}"] = X[f"p1_{c}"] - X[f"p2_{c}"]
    X["d_elo_logit"] = LN10_400 * X["d_blend"]

    X["surface_hard"] = (df["surface"] == "Hard").astype(float)
    X["surface_clay"] = (df["surface"] == "Clay").astype(float)
    X["surface_grass"] = (df["surface"] == "Grass").astype(float)
    X["best_of_5"] = (df["best_of"] == 5).astype(float)
    X["event_tier"] = df["tourney_level"].astype(str).map(_TIER).fillna(1.0)
    X["round_rank"] = matches.set_index("match_id").loc[df["match_id"], "round_rank"].to_numpy()
    X["draw_size_log"] = np.log2(pd.to_numeric(
        matches.set_index("match_id").loc[df["match_id"], "draw_size"], errors="coerce").to_numpy())
    return df, X


def swap_players(X: pd.DataFrame) -> pd.DataFrame:
    """The same matches with player 1 and player 2 exchanged."""
    Y = X.copy()
    for c in X.columns:
        if c.startswith("p1_"):
            Y[c], Y["p2_" + c[3:]] = X["p2_" + c[3:]], X[c]
        elif c.startswith("d_"):
            Y[c] = -X[c]
    return Y


def build_all_features(matches: pd.DataFrame, params: dict[str, EloParams]) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """``build_features`` for each tour, after running that tour's tuned Elo.

    Returns ``{tour: (df, X)}``. Used by the XGBoost and simulation notebooks so
    both build exactly the same inputs.
    """
    out = {}
    for tour, p in params.items():
        t = matches[matches["tour"] == tour]
        out[tour] = build_features(t, run_elo(t, p))
    return out
