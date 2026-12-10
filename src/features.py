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
