"""Load and clean the raw tennis data.

Three tables come out of this module (written to ``data/processed/`` by
``python -m src.data``):

* ``matches.parquet`` - one row per tour-level singles match, ATP and WTA,
  in chronological order, with the raw winner/loser columns plus cleaning flags.
* ``player_matches.parquet`` - the same matches in "long" form: two rows per
  match, one from each player's side, with serve/return point-win rates.
  This is the shape used for EDA; it is *not* a model input (one row per
  player still carries the result, so splitting must be by match).
* ``slam_points.parquet`` / ``slam_matches.parquet`` - Grand Slam
  point-by-point logs and one summary row per match, for the simulator.

Every column that is only known after a match is played is listed in
``POST_MATCH_COLUMNS``. Stage 4's leakage test checks that no model feature is
built from them except through strictly earlier matches.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TOURS = ("atp", "wta")

# Tour-level events only. Dropped on purpose:
# * 'D' Davis Cup / Billie Jean King Cup: team format, dead rubbers, home-tie
#   effects, and many low-level ties between players with no other tour data.
# * 'CC', '35+H', '50+H' (WTA): ITF circuit events that leak into the WTA files.
# Kept: Grand Slams, Masters/WTA 1000 tiers, regular tour events, the
# season-ending Finals and the Olympics (all best-of-3/5 tour-level play).
TOUR_LEVELS: dict[str, frozenset[str]] = {
    "atp": frozenset({"G", "M", "A", "F", "O"}),
    "wta": frozenset({"G", "PM", "P", "I", "W", "T1", "T2", "T3", "T4", "T5", "F", "O"}),
}

# Order of rounds inside one tournament. ``tourney_date`` is the event's start
# date and is shared by every match in it, so round order is what stops a
# final from being treated as earlier than the first round (a leakage risk for
# any rating that updates match by match). RR is placed before QF/SF because
# round-robin stages (Tour Finals, ATP/United Cup groups) precede knockouts.
ROUND_ORDER: dict[str, int] = {
    "ER": 0,  # "early round" (a few 1990s events)
    "R128": 1,
    "R64": 2,
    "R32": 3,
    "R16": 4,
    "RR": 4,
    "QF": 5,
    "SF": 6,
    "BR": 7,  # Olympic bronze-medal match, played alongside the final
    "F": 8,
}

STAT_FIELDS = ("ace", "df", "svpt", "1stIn", "1stWon", "2ndWon", "SvGms", "bpSaved", "bpFaced")

# Known only once the match is over. Never use as a feature for that match.
POST_MATCH_COLUMNS: tuple[str, ...] = (
    "score",
    "minutes",
    "outcome",
    "sets_w",
    "sets_l",
    "games_w",
    "games_l",
    "stats_available",
    *(f"{side}_{s}" for side in ("w", "l") for s in STAT_FIELDS),
)

_SET_RE = re.compile(r"(\d+)-(\d+)(?:\(\d+\))?")
_MATCH_TB_RE = re.compile(r"\[(\d+)-(\d+)\]")


# --------------------------------------------------------------------------
# Tour match files
# --------------------------------------------------------------------------


def load_raw_matches(tour: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Concatenate every yearly ``{tour}_matches_YYYY.csv`` file as downloaded."""
    files = sorted((raw_dir / tour).glob(f"{tour}_matches_[0-9][0-9][0-9][0-9].csv"))
    if not files:
        raise FileNotFoundError(f"No {tour} match files in {raw_dir / tour}; run `python -m src.download_data`.")
    frames = [pd.read_csv(f, low_memory=False) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "tour", tour)
    return df


def classify_outcome(score: object) -> str:
    """Label how a match ended, from the raw ``score`` string.

    Returns one of ``completed``, ``retirement``, ``walkover``, ``default``,
    ``unfinished`` or ``unknown``.
    """
    if not isinstance(score, str) or not score.strip() or score.strip() == "&nbsp;":
        return "unknown"
    s = score.strip()
    if re.search(r"W/O|walkover", s, re.IGNORECASE):
        return "walkover"
    if "RET" in s:
        return "retirement"
    if re.search(r"\bDEF\b|Default", s):
        return "default"
    if "unfinished" in s.lower():
        return "unfinished"
    if _SET_RE.search(s):
        return "completed"
    return "unknown"


def parse_score(score: object) -> tuple[int, int, int, int]:
    """Return ``(sets_w, sets_l, games_w, games_l)`` from a winner-first score.

    Tiebreak points in brackets are ignored; a deciding match tiebreak written
    as ``[10-8]`` counts as one set and one game. Unfinished final sets (e.g.
    before a retirement) count their games but not as a set won.
    """
    if not isinstance(score, str):
        return (0, 0, 0, 0)
    sets_w = sets_l = games_w = games_l = 0
    for a_str, b_str in _SET_RE.findall(_MATCH_TB_RE.sub("", score)):
        a, b = int(a_str), int(b_str)
        games_w += a
        games_l += b
        # A set is complete at 6+ games with a 2-game lead, or 7-6.
        if (a >= 6 and a - b >= 2) or (a == 7 and b == 6):
            sets_w += 1
        elif (b >= 6 and b - a >= 2) or (b == 7 and a == 6):
            sets_l += 1
    for a_str, b_str in _MATCH_TB_RE.findall(score):
        if int(a_str) > int(b_str):
            sets_w += 1
            games_w += 1
        else:
            sets_l += 1
            games_l += 1
    return sets_w, sets_l, games_w, games_l


def _valid_serve_stats(df: pd.DataFrame, side: str) -> pd.Series:
    """Rows whose serve stats for ``side`` ('w' or 'l') are present and consistent."""
    c = {s: df[f"{side}_{s}"] for s in STAT_FIELDS}
    second_pts = c["svpt"] - c["1stIn"]
    ok = pd.concat(c.values(), axis=1).notna().all(axis=1)
    ok &= pd.concat(c.values(), axis=1).ge(0).all(axis=1)
    ok &= c["svpt"] > 0
    ok &= c["SvGms"] > 0
    ok &= c["1stIn"] <= c["svpt"]
    ok &= c["1stWon"] <= c["1stIn"]
    ok &= c["2ndWon"] <= second_pts
    ok &= c["df"] <= second_pts
    ok &= c["bpSaved"] <= c["bpFaced"]
    return ok


def clean_matches(raw: pd.DataFrame) -> pd.DataFrame:
    """Filter to tour-level singles and add cleaning flags and ordering keys.

    Steps (each one is counted in ``cleaning_report``):

    1. keep tour-level events (``TOUR_LEVELS``);
    2. drop walkovers and matches with no usable score: no tennis was played,
       so they say nothing about relative strength;
    3. keep retirements, defaults, unfinished matches and scores that do not
       add up for the format but flag them (``outcome``) so each model can
       choose whether to train on them;
    4. normalise surface labels; the 0.1% with no surface are dropped;
    5. null out serve stats that fail consistency checks and flag
       ``stats_available`` when both players' stats are usable;
    6. sort chronologically (date, event, round, match number) and number the
       rows ``match_order``: the only order any rating may be updated in.
    """
    df = raw.copy()
    tour = df["tour"].iloc[0]

    df = df[df["tourney_level"].astype(str).isin(TOUR_LEVELS[tour])]

    df["outcome"] = df["score"].map(classify_outcome)
    df = df[~df["outcome"].isin(["walkover", "unknown"])]

    df["surface"] = df["surface"].str.strip().str.title()
    df = df[df["surface"].isin(["Hard", "Clay", "Grass", "Carpet"])]

    for side in ("w", "l"):
        bad = ~_valid_serve_stats(df, side)
        df.loc[bad, [f"{side}_{s}" for s in STAT_FIELDS]] = np.nan
    df["stats_available"] = df["w_svpt"].notna() & df["l_svpt"].notna()

    # Seeds are mostly numbers but a few files store them as text; entry codes
    # ('WC', 'Q', ...) and ids stay as text.
    for side in ("winner", "loser"):
        df[f"{side}_seed"] = pd.to_numeric(df[f"{side}_seed"], errors="coerce")
        df[f"{side}_entry"] = df[f"{side}_entry"].astype("string")
        df[f"{side}_ioc"] = df[f"{side}_ioc"].astype("string")

    parsed = df["score"].map(parse_score)
    df[["sets_w", "sets_l", "games_w", "games_l"]] = pd.DataFrame(parsed.tolist(), index=df.index)
    # A "completed" score where the winner did not reach the sets needed for
    # the format is an unmarked retirement or a data error (~0.1% of rows).
    needed = (df["best_of"] + 1) // 2
    bad_score = (df["outcome"] == "completed") & ((df["sets_w"] != needed) | (df["sets_l"] >= needed))
    df.loc[bad_score, "outcome"] = "score_inconsistent"

    df["tourney_date"] = pd.to_datetime(df["tourney_date"].astype(int).astype(str), format="%Y%m%d")
    df["season"] = df["tourney_id"].astype(str).str[:4].astype(int)
    df["round_rank"] = df["round"].map(ROUND_ORDER)
    if df["round_rank"].isna().any():
        raise ValueError(f"Unknown round codes: {sorted(df.loc[df['round_rank'].isna(), 'round'].unique())}")

    df["match_id"] = tour + "-" + df["tourney_id"].astype(str) + "-" + df["match_num"].astype(str)
    df = df.drop_duplicates("match_id", keep="first")

    df = df.sort_values(["tourney_date", "tourney_id", "round_rank", "match_num"], kind="mergesort")
    df = df.reset_index(drop=True)
    return df


def cleaning_report(raw: pd.DataFrame) -> pd.DataFrame:
    """Row counts after each cleaning step, for the EDA notebook and README."""
    tour = raw["tour"].iloc[0]
    steps: list[tuple[str, int]] = [("raw rows", len(raw))]
    df = raw[raw["tourney_level"].astype(str).isin(TOUR_LEVELS[tour])]
    steps.append(("tour-level events", len(df)))
    outcome = df["score"].map(classify_outcome)
    df = df[~outcome.isin(["walkover", "unknown"])]
    steps.append(("minus walkovers / no score", len(df)))
    surf = df["surface"].str.strip().str.title()
    df = df[surf.isin(["Hard", "Clay", "Grass", "Carpet"])]
    steps.append(("minus missing surface", len(df)))
    final = clean_matches(raw)
    steps.append(("minus duplicate match ids", len(final)))
    steps.append(("  of which with serve stats", int(final["stats_available"].sum())))
    steps.append(("  of which flagged (retirement, default, bad score)", int((final["outcome"] != "completed").sum())))
    return pd.DataFrame(steps, columns=["step", "rows"]).assign(tour=tour)


def load_matches(tours: tuple[str, ...] = TOURS, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Clean match table for the given tours, ATP rows first then WTA."""
    frames = [clean_matches(load_raw_matches(t, raw_dir)) for t in tours]
    df = pd.concat(frames, ignore_index=True)
    df["match_order"] = df.groupby("tour").cumcount()
    return df


def to_player_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """Reshape to two rows per match, one from each player's point of view.

    Adds serve point-win rate ``spw`` = (1stWon + 2ndWon) / svpt and return
    point-win rate ``rpw`` = 1 - opponent's spw. Rates are NaN when stats are
    missing.
    """
    keep = ["tour", "match_id", "match_order", "tourney_id", "tourney_date", "season", "tourney_name",
            "tourney_level", "surface", "best_of", "round", "round_rank", "outcome", "minutes"]
    sides = []
    for me, opp, won in (("winner", "loser", 1), ("loser", "winner", 0)):
        m, o = me[0], opp[0]  # 'w' / 'l' stat prefixes
        part = matches[keep].copy()
        part["won"] = won
        part["games_played"] = (matches["games_w"] + matches["games_l"]).to_numpy()
        for col in ("id", "name", "hand", "ht", "age", "rank", "rank_points"):
            part[f"player_{col}"] = matches[f"{me}_{col}"].to_numpy()
            part[f"opp_{col}"] = matches[f"{opp}_{col}"].to_numpy()
        for s in STAT_FIELDS:
            part[s] = matches[f"{m}_{s}"].to_numpy()
            part[f"opp_{s}"] = matches[f"{o}_{s}"].to_numpy()
        sides.append(part)
    pm = pd.concat(sides, ignore_index=True)
    pm["spw"] = (pm["1stWon"] + pm["2ndWon"]) / pm["svpt"]
    pm["opp_spw"] = (pm["opp_1stWon"] + pm["opp_2ndWon"]) / pm["opp_svpt"]
    pm["rpw"] = 1 - pm["opp_spw"]
    pm["first_in"] = pm["1stIn"] / pm["svpt"]
    pm["first_won"] = pm["1stWon"] / pm["1stIn"]
    pm["second_won"] = pm["2ndWon"] / (pm["svpt"] - pm["1stIn"])
    pm["hold"] = 1 - (pm["bpFaced"] - pm["bpSaved"]) / pm["SvGms"]
    pm["opp_hold"] = 1 - (pm["opp_bpFaced"] - pm["opp_bpSaved"]) / pm["opp_SvGms"]
    pm["brk"] = 1 - pm["opp_hold"]
    return pm.sort_values(["tour", "match_order", "won"], ascending=[True, True, False]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Grand Slam point-by-point
# --------------------------------------------------------------------------

POINT_COLUMNS = (
    "match_id", "SetNo", "GameNo", "P1GamesWon", "P2GamesWon", "SetWinner", "GameWinner",
    "PointNumber", "PointWinner", "PointServer", "P1Score", "P2Score", "ServeIndicator",
)


def _slam_files(raw_dir: Path, kind: str) -> list[Path]:
    """Singles ``-matches``/``-points`` files (doubles/mixed have a suffix and are skipped)."""
    pat = re.compile(rf"^\d{{4}}-[a-z]+-{kind}\.csv$")
    return sorted(p for p in (raw_dir / "slam_pointbypoint").glob(f"*-{kind}.csv") if pat.match(p.name))


def load_slam_points(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """All singles points, one row per played point, in match order.

    Drops the placeholder rows some events log before the first point
    (``PointWinner``/``PointServer`` of 0) and any row where either is missing.
    """
    frames = []
    for f in _slam_files(raw_dir, "points"):
        cols = pd.read_csv(f, nrows=0).columns
        p = pd.read_csv(f, usecols=[c for c in POINT_COLUMNS if c in cols], dtype=str)
        frames.append(p)
    pts = pd.concat(frames, ignore_index=True)
    for c in POINT_COLUMNS[1:]:
        if c in ("P1Score", "P2Score"):
            continue  # "AD" etc. stay as text
        pts[c] = pd.to_numeric(pts[c], errors="coerce")
    pts = pts[pts["PointWinner"].isin([1, 2]) & pts["PointServer"].isin([1, 2])].copy()
    pts[["SetNo", "GameNo", "PointWinner", "PointServer"]] = pts[["SetNo", "GameNo", "PointWinner", "PointServer"]].astype(int)
    pts["point_idx"] = pts.groupby("match_id").cumcount()
    pts["server_won"] = (pts["PointWinner"] == pts["PointServer"]).astype(int)
    return pts.reset_index(drop=True)


def _slam_tour(match_num: str) -> str:
    """'atp' for men's singles, 'wta' for women's, from a Slam match number.

    Usual format is numeric (1xxx men, 2xxx women); the 2021 Australian Open
    uses 'MS101' / 'WS101' instead.
    """
    s = str(match_num).strip().upper()
    if s.startswith("MS") or (s.isdigit() and s.startswith("1")):
        return "atp"
    if s.startswith("WS") or (s.isdigit() and s.startswith("2")):
        return "wta"
    raise ValueError(f"Unrecognised Slam match number: {match_num!r}")


def set_is_complete(a: int, b: int) -> bool:
    """True if a set that ended a-b (games) is a finished set.

    Covers 6-x with a two-game lead, 7-6, and long deciding sets that end in a
    tiebreak at 12-12 (Wimbledon 2019-21) or are played out with advantage.
    """
    hi, lo = max(a, b), min(a, b)
    # A one-game margin only happens through a tiebreak: at 6-6, or at 12-12
    # in Wimbledon deciding sets 2019-21. 8-7, 12-11 etc. are sets in progress.
    return (hi >= 6 and hi - lo >= 2) or (hi, lo) in {(7, 6), (13, 12)}


def summarise_slam_points(points: pd.DataFrame) -> pd.DataFrame:
    """Per-match result rebuilt from the point sequence alone.

    ``SetWinner``/``GamesWon`` columns are missing for the 2018-21 Australian
    and French Opens, so they are not used. Instead: the player who wins the
    last point of a game wins that game; games are tallied per set; a set
    counts only if its game score is a finished set. A match is ``complete``
    when someone reaches 3 sets (men) or 2 sets (women); otherwise it most
    likely ended in a retirement or the log is truncated, and ``winner`` is 0.
    """
    game_winner = points.groupby(["match_id", "SetNo", "GameNo"], sort=False)["PointWinner"].last()
    g = game_winner.groupby(["match_id", "SetNo"]).value_counts().unstack(fill_value=0)
    g = g.reindex(columns=[1, 2], fill_value=0)
    done = np.array([set_is_complete(a, b) for a, b in zip(g[1], g[2])], dtype=bool)
    sets = pd.DataFrame(
        {
            "p1_set": (g[1] > g[2]) & done,
            "p2_set": (g[2] > g[1]) & done,
        },
        index=g.index,
    ).groupby("match_id").sum()
    sets.columns = ["p1_sets", "p2_sets"]
    agg = points.groupby("match_id").agg(
        n_points=("PointWinner", "size"),
        max_set=("SetNo", "max"),
        p1_points=("PointWinner", lambda s: int((s == 1).sum())),
    )
    out = agg.join(sets)
    men = out.index.str.extract(r"-(\w+)$", expand=False).map(_slam_tour).to_numpy() == "atp"
    need = np.where(men, 3, 2)
    out["complete"] = (out[["p1_sets", "p2_sets"]].max(axis=1) == need) & (out["p1_sets"] != out["p2_sets"])
    out["winner"] = np.where(out["complete"], np.where(out["p1_sets"] > out["p2_sets"], 1, 2), 0)
    return out


def load_slam_matches(points: pd.DataFrame, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Match metadata joined to a per-match summary derived from the points.

    The raw ``winner`` column is usually empty, so the result is rebuilt from
    the points (see ``summarise_slam_points``). Men's singles use match numbers
    1xxx and women's 2xxx; the summary confirms this (only men reach a 4th set).
    """
    meta = pd.concat([pd.read_csv(f, dtype=str) for f in _slam_files(raw_dir, "matches")], ignore_index=True)
    meta = meta[["match_id", "year", "slam", "match_num", "player1", "player2"]].drop_duplicates("match_id")
    meta["year"] = meta["year"].astype(int)
    meta["tour"] = meta["match_num"].map(_slam_tour)

    summary = summarise_slam_points(points)
    out = meta.merge(summary.reset_index(), on="match_id", how="inner")
    return out


# --------------------------------------------------------------------------
# Build everything
# --------------------------------------------------------------------------


def build_processed(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR) -> dict[str, int]:
    """Write all processed tables; return their row counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    matches = load_matches(raw_dir=raw_dir)
    matches.to_parquet(out_dir / "matches.parquet", index=False)
    pm = to_player_matches(matches)
    pm.to_parquet(out_dir / "player_matches.parquet", index=False)
    pts = load_slam_points(raw_dir)
    pts.to_parquet(out_dir / "slam_points.parquet", index=False)
    sm = load_slam_matches(pts, raw_dir)
    sm.to_parquet(out_dir / "slam_matches.parquet", index=False)
    return {"matches": len(matches), "player_matches": len(pm), "slam_points": len(pts), "slam_matches": len(sm)}


if __name__ == "__main__":
    for name, n in build_processed().items():
        print(f"{name:<15} {n:>10,} rows")
