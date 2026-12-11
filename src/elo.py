"""Surface-adjusted Elo ratings.

Each player has an **overall** rating and one rating **per surface**, all
starting at ``initial``. Before every match the prediction uses a blend:

    rating = w * overall + (1 - w) * surface
    P(A beats B) = 1 / (1 + 10 ** ((rating_B - rating_A) / 400))

After the match both the overall and the surface ratings update by
``K * (result - expected)``, each with its own expected score.

Design choices (each is a parameter so it can be tuned on the validation
seasons, never on the test seasons):

* **Decaying K-factor** ``K = k_a / (n + k_b) ** k_c`` (FiveThirtyEight's
  tennis form): new players' ratings move fast, established players' slowly.
  ``n`` counts the player's previous rated matches (overall or on that
  surface).
* **Blend weight** ``w``: surface-only ratings are noisy (few grass matches a
  year); overall-only ignores surface specialists. 538 and Tennis Abstract use
  0.5.
* **Which results update ratings**: walkovers are already gone; retirements
  are included by default because most happen well into the match, but this is
  switchable.

Strict ordering: ratings are updated in ``match_order``; the prediction for a
match uses only ratings from strictly earlier matches (tested in
``tests/test_elo.py``).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EloParams:
    """Tunable Elo settings."""

    k_a: float = 250.0
    k_b: float = 5.0
    k_c: float = 0.4
    surface_weight: float = 0.5  # w: weight on the overall rating in the blend
    initial: float = 1500.0
    update_outcomes: frozenset[str] = field(
        default_factory=lambda: frozenset({"completed", "retirement", "score_inconsistent"})
    )

    def k(self, n: int) -> float:
        """K-factor for a player with ``n`` previous rated matches."""
        return self.k_a / (n + self.k_b) ** self.k_c


def expected(r_a: float | np.ndarray, r_b: float | np.ndarray) -> float | np.ndarray:
    """Elo expected score of A against B."""
    return 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))


def run_elo(matches: pd.DataFrame, params: EloParams = EloParams()) -> pd.DataFrame:
    """Walk through ``matches`` in order and record pre-match ratings.

    ``matches`` must be one tour's rows from ``data.load_matches`` (sorted by
    ``match_order``). Returns one row per match with the winner's and loser's
    pre-match overall rating, surface rating, blended rating, match counts and
    the blended win probability for the winner ``p_winner``.
    """
    if not matches["match_order"].is_monotonic_increasing:
        raise ValueError("matches must be sorted by match_order")

    overall: dict[int, float] = defaultdict(lambda: params.initial)
    surf: dict[tuple[int, str], float] = defaultdict(lambda: params.initial)
    n_all: dict[int, int] = defaultdict(int)
    n_surf: dict[tuple[int, str], int] = defaultdict(int)
    w = params.surface_weight

    wid = matches["winner_id"].to_numpy()
    lid = matches["loser_id"].to_numpy()
    surface = matches["surface"].to_numpy()
    upd = matches["outcome"].isin(params.update_outcomes).to_numpy()

    n = len(matches)
    out = {k: np.empty(n) for k in ("w_elo", "l_elo", "w_selo", "l_selo")}
    cnt = {k: np.empty(n, dtype=int) for k in ("w_n", "l_n", "w_sn", "l_sn")}

    for i in range(n):
        a, b, s = wid[i], lid[i], surface[i]
        ra, rb = overall[a], overall[b]
        sa, sb = surf[(a, s)], surf[(b, s)]
        out["w_elo"][i], out["l_elo"][i], out["w_selo"][i], out["l_selo"][i] = ra, rb, sa, sb
        cnt["w_n"][i], cnt["l_n"][i] = n_all[a], n_all[b]
        cnt["w_sn"][i], cnt["l_sn"][i] = n_surf[(a, s)], n_surf[(b, s)]
        if not upd[i]:
            continue
        e_all = expected(ra, rb)
        e_surf = expected(sa, sb)
        # Winner scored 1, loser 0. Each player's change uses their own K.
        overall[a] = ra + params.k(n_all[a]) * (1 - e_all)
        overall[b] = rb - params.k(n_all[b]) * (1 - e_all)
        surf[(a, s)] = sa + params.k(n_surf[(a, s)]) * (1 - e_surf)
        surf[(b, s)] = sb - params.k(n_surf[(b, s)]) * (1 - e_surf)
        n_all[a] += 1
        n_all[b] += 1
        n_surf[(a, s)] += 1
        n_surf[(b, s)] += 1

    res = pd.DataFrame({"match_id": matches["match_id"].to_numpy(), **out, **cnt})
    res["w_blend"] = w * res["w_elo"] + (1 - w) * res["w_selo"]
    res["l_blend"] = w * res["l_elo"] + (1 - w) * res["l_selo"]
    res["p_winner"] = expected(res["w_blend"], res["l_blend"])
    return res


def load_params(path: str | Path) -> dict[str, EloParams]:
    """Tuned Elo settings per tour, as saved by ``notebooks/02_baselines.ipynb``."""
    cfg = json.loads(Path(path).read_text())
    return {
        tour: EloParams(k_a=c["k_a"], k_b=c["k_b"], k_c=c["k_c"], surface_weight=c["surface_weight"],
                        initial=c["initial"], update_outcomes=frozenset(c["update_outcomes"]))
        for tour, c in cfg.items()
    }
