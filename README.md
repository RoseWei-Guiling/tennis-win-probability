# Tennis Match Win Probability: From Point-Level Stats to Match Forecasts

> **Status:** work in progress. Results sections are marked `TBD` and are filled in as each stage is completed.

## 1. Problem and Motivation

Estimate the probability that Player A beats Player B, **before** a match starts and (stretch goal) **during** it, and explain *why* each modelling choice was made.

Two complementary approaches are compared:

1. **Statistical / ML models** that predict the match outcome directly from player features.
2. **A structural point-level simulation** that builds match probability up from serve and return point-win probabilities (point -> game -> set -> match).

**Questions this project answers**
- How much does a well-built ML model improve on a simple Elo baseline?
- Are the probabilities *calibrated* (does "70%" win about 70% of the time)?
- When does the structural simulation agree or disagree with the ML model, and why?

## 2. Data

| Source | Use | Notes |
|---|---|---|
| Sackmann archive `atp/` / `wta/` | Match results, surface, round, rankings, serve stats | Main modelling dataset |
| Sackmann archive `slam_pointbypoint/` | Point-by-point logs (Grand Slams 2011-2024) | Used for the simulation and in-match analysis |
| Jeff Sackmann `tennis_MatchChartingProject` (optional) | Shot-level charting | Stretch goal only |

Jeff Sackmann's original `tennis_atp`, `tennis_wta` and `tennis_slam_pointbypoint` repos are no longer public on GitHub, so the data comes from the [Jeff Sackmann Tennis Data Archive](https://github.com/Aneeshers/tennis-sackmann-archive), an archival mirror of those datasets. The Match Charting Project is still published by Sackmann directly.

**Licence:** the data is CC BY-NC-SA 4.0 (attribute Jeff Sackmann, link the source, non-commercial use, share-alike). This repo is a non-commercial portfolio project and credits both Sackmann and the archive mirror.

## 3. Repository Structure

```
tennis-win-probability/
├── README.md
├── data/
│   ├── raw/                 # downloaded Sackmann files (git-ignored)
│   └── processed/           # cleaned, feature-ready tables
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baselines.ipynb
│   ├── 03_xgboost.ipynb
│   ├── 04_simulation.ipynb
│   └── 05_evaluation.ipynb
├── src/
│   ├── download_data.py     # fetch raw CSVs from the pinned archive commit
│   ├── data.py              # loading and cleaning
│   ├── features.py          # feature engineering (leakage-safe)
│   ├── elo.py               # surface-adjusted Elo
│   ├── models.py            # logistic regression, XGBoost
│   ├── simulation.py        # Monte Carlo point -> match simulator
│   └── evaluate.py          # metrics, calibration, splits
├── tests/                   # pytest suite (download selection, leakage, simulator logic)
├── reports/figures/
├── requirements.txt
└── LICENSE
```

## 4. Methodology

### 4.1 Exploratory analysis (statistics first)
- Serve point-win % (SPW) and return point-win % (RPW) per player and surface.
- Hold and break rates, and how SPW/RPW translate into match wins.
- Opponent-adjusted serve and return strength.
- Surface, era and missing-data effects; sample-size and noise checks.
- Does point value vary by score (e.g. 0-0, 40-AD)? Test on the point-by-point data.

### 4.2 Models (simple to complex)

| Layer | Model | Why it is here |
|---|---|---|
| Baseline | Surface-adjusted Elo | Interpretable benchmark; common standard for pre-match forecasts |
| Baseline | Logistic regression (rating/rank differences) | Checks whether added complexity earns its place |
| ML | XGBoost on engineered features | Captures non-linear interactions (e.g. serve strength x surface) |
| Structural | Monte Carlo simulation (point -> game -> set -> match) | First-principles probabilities; supports live updating |

**Simulation design (adapted from the DraftKings Engineering approach)**
- Each point is a random draw against the server's point-win probability.
- Game, set, match and tiebreak logic is driven by a `match_format` object (best-of-3 / best-of-5).
- Match-win probability = share of simulated matches the player wins.
- *Momentum / live updating:* treat the serve-point probability as `p ~ Beta(alpha, beta)`, with the pre-match estimate as pseudo-counts and in-match results updating it. A prior-strength parameter (`n0`) controls how much weight the prior gets. *(This is my reading of the approach; verify and tune on data.)*

### 4.3 Validation
- **Time-based splits only** (train on earlier seasons, test on later) to avoid leakage.
- Features use only information available **before** each match.
- Metrics: **log loss, Brier score, calibration curves** (accuracy is reported but not the headline).
- Error analysis by surface, round, ranking gap and player type.

## 5. Model Selection and Justification

| Decision | Choice | Rationale | Trade-off |
|---|---|---|---|
| Baseline | Elo (surface-adjusted) | Strong, simple, interpretable | Ignores serve/return detail |
| Linear model | Logistic regression | Transparent coefficients | Misses interactions |
| Main ML model | XGBoost | Handles tabular interactions and mixed features | Overfitting and miscalibration risk, so probabilities are calibrated and compared against baselines |
| Structural model | Monte Carlo simulation | Interpretable path from point to match; supports live updates | Depends on good serve/return estimates; iid-point assumption is a simplification |
| Metric | Log loss / Brier / calibration | Probabilities matter, not just winners | Less intuitive than accuracy |

## 6. Results

Test set: completed tour-level matches from the 2022 season to June 2026 (ATP n = 11,797, WTA n = 10,868). Settings were chosen on 2019-21; the test seasons were scored once. Lower log loss, Brier score and ECE (expected calibration error) are better. Details: `notebooks/02_baselines.ipynb`.

| Model | Tour | Log loss | Brier | Accuracy | ECE | Calibration notes |
|---|---|---|---|---|---|---|
| Coin flip (reference) | ATP / WTA | 0.693 / 0.693 | 0.250 / 0.250 | 50.0% / 50.0% | - | - |
| Logistic regression, rank only | ATP | 0.627 | 0.219 | 64.2% | 0.015 | Too sure of heavy favourites: players it gives about 7% win about 14% |
| | WTA | 0.634 | 0.222 | 63.5% | 0.031 | Same pattern |
| Elo (surface-adjusted, tuned) | ATP | 0.618 | 0.215 | 65.0% | 0.023 | Overconfident about favourites on hard courts (predicts 68% on average, they win 65%) |
| | WTA | 0.617 | 0.214 | 65.5% | 0.030 | Overconfident about favourites on all surfaces |
| Logistic regression, Elo + rank | ATP | **0.614** | **0.213** | 65.5% | 0.014 | Mostly fixes Elo's overconfidence; grass still the worst-calibrated surface |
| | WTA | **0.612** | **0.213** | 65.7% | 0.014 | Same |
| XGBoost | ATP / WTA | TBD | TBD | TBD | TBD | TBD |
| Simulation | ATP / WTA | TBD | TBD | TBD | TBD | TBD |

Each step from rank to Elo to Elo + rank improves log loss by more than sampling noise (paired bootstrap, 95% intervals exclude zero), but the gains are small: 0.003-0.017 per step. Accuracy separates the models by under 2 points.

## 7. Diagnostics and Troubleshooting Notes

How problems are diagnosed, and what was found. Add real entries as they occur. Examples to look for:
- Overconfident on a surface? Check calibration by surface and re-fit or re-calibrate.
- Suspiciously high accuracy? Check for leakage (post-match stats, shuffled splits).
- Poor performance on rare player types or early-career players? Check sample-size effects.

### Log: what I tried and why it changed

**Stage 1: data source**
- *Problem:* Sackmann's `tennis_atp`, `tennis_wta` and `tennis_slam_pointbypoint` repos return 404 on GitHub.
- *Change:* download from the archive mirror instead, pinned to one commit and checked against git blob hashes (`src/download_data.py`).

**Stage 2: cleaning (`src/data.py`)**
- *Dropped:* Davis Cup / BJK Cup ties and the ITF events found in the WTA files (team format, dead rubbers, non-tour players). Also walkovers (no tennis played). That leaves 102,030 ATP and 84,986 WTA matches (1991-2026).
- *Score check:* 222 matches have a score marked as finished where the winner did not reach the sets the format needs (e.g. `6-3 2-0` in a best-of-3). These are probably unmarked retirements or data errors. They are kept but flagged `score_inconsistent`, together with 4,944 retirements and 50 defaults.
- *Bad serve stats:* rows that break basic rules (first-serve points won > first serves in, 0 serve points or 0 service games) have those stats set to missing. The 0-service-games case first showed up in the EDA as a `-inf` hold rate.
- *Match order:* every match in an event shares the event's start date, so matches are sorted by date, then event, then round, then match number. Without the round, a final could be treated as earlier than the first round, which would leak results into any match-by-match rating.
- *Slam results rebuilt from points:* the logs for the 2018-21 Australian and French Opens have no set-winner or games-won columns, and the raw `winner` field is mostly empty. Results are therefore rebuilt from the point sequence: whoever wins the last point of a game wins that game, and a set counts only if its score is a finished set. Where set winners *are* logged, the two agree on 99.7% of 8,176 matches.
- *Bug caught by a test:* the first version of the set rule accepted 12-11 as a finished set. Only 7-6 and 13-12 (the Wimbledon 2019-21 deciding-set tiebreak) can end with a one-game margin.
- *Format quirk:* the 2021 Australian Open numbers matches `MS101` / `WS101` instead of 1101 / 2101. Handled when assigning men's vs women's draws.

**Stage 2: EDA (`notebooks/01_eda.ipynb`)**
- *Biased first version:* the first point-value-by-score analysis compared each point with the server's average over the whole match. Reaching 40-0 requires three won points that are part of that average, so later points looked worse by construction. The baseline now excludes the current game, and the conclusion flipped: break points went from "no effect" (ATP) to the server winning 1.1 pp less, as part of a general pattern where servers who are ahead in a game keep winning more.
- *WTA coverage:* WTA serve stats are near-complete only from 2016 (about 11% coverage in 2010-15, none earlier). WTA serve and return features will be limited to 2016+.

**Stage 3: baselines (`src/elo.py`, `src/evaluate.py`, `notebooks/02_baselines.ipynb`)**
- *Default Elo was overconfident:* the 538-style settings (K = 250 / (n + 5)^0.4, 50/50 blend) had ATP validation ECE 0.051. Tuning on 2019-21 cut log loss by 0.005 (ATP) and 0.0025 (WTA).
- *Best setting on the grid's edge:* the first grid's best ATP setting was its smallest K. I widened the grid twice until the optimum was inside it: an almost constant K of about 35 (validation log loss is flat for K between 35 and 50). My hypothesis is that tour-level-only data makes the usual "new player" K too jumpy, because players arrive after years on the Challenger tour. Not tested; adding Challenger results to the Elo would test it.
- *Retirements:* letting retirements update ratings helped slightly on both tours, so it is on. Evaluation uses completed matches; including retirements gives the same model ordering.
- *Leakage test:* `tests/test_elo.py` reverses the result of match *k* and of every later match, then checks that every pre-match rating up to *k* is unchanged. My first version of the test failed because of a bug in the test itself (a pandas column swap that didn't take effect), not in the Elo. It was rewritten with an explicit swap and a check that the test can fail.
- *Symmetry:* player 1 / player 2 are assigned by a hash of the match id (about 50% winners as player 1). Logistic regressions use difference features with no intercept, so P(A beats B) = 1 - P(B beats A) exactly (tested).
- *Rank still adds information beyond Elo:* log rank ratio has coefficient about 0.17 alongside Elo. Rankings include results from events below tour level that this Elo never sees.

## 8. Limitations
- Point-by-point data covers only the four Grand Slams: 2011-2024 for Wimbledon and the US Open, 2011-2021 for the Australian and French Opens (none from 2022 onward), no Wimbledon 2020, and only some first-round matches in early years.
- WTA serve and return statistics are only reliable from 2016, so WTA models using them have a shorter history than ATP models.
- The iid-point assumption in the simulation ignores momentum and fatigue effects beyond the Beta update.
- Rankings and Elo lag form changes.
- Results are not betting advice.

## 9. Next Steps
- Live (in-match) win-probability evaluation on point-by-point data.
- Extend the same pipeline to another sport (e.g. cricket or rugby).

## 10. Reproducing
```bash
git clone <this-repo>
cd tennis-win-probability
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.download_data          # ATP + WTA tour-level matches 1991-2026, players, Slam point-by-point
python -m src.data                   # clean and write data/processed/*.parquet
pytest                               # run the test suite
# then run the notebooks in order
```

`python -m src.download_data --help` lists the options (year range, tours, rankings files, `--dry-run`). The script downloads from a fixed commit of the archive mirror and checks every file against the git blob hash, so a fresh clone always gets the same data. It also writes `data/raw/MANIFEST.csv` with each file's source URL, size and SHA-256.

## 11. References and Acknowledgements
- Jeff Sackmann, tennis datasets (CC BY-NC-SA 4.0), via the Jeff Sackmann Tennis Data Archive: https://github.com/Aneeshers/tennis-sackmann-archive
- Jeff Sackmann, Match Charting Project: https://github.com/JeffSackmann/tennis_MatchChartingProject
- DraftKings Engineering, *How to Build a Tennis Simulation*: https://careers.draftkings.com/life-at-draftkings/engineering/how-to-build-a-tennis-simulation/
- Tennis Abstract blog (player performance, win probability, match dynamics): https://www.tennisabstract.com/blog/
