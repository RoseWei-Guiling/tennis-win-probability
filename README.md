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
- *Momentum / live updating:* treat the serve-point probability as `p ~ Beta(alpha, beta)`, with the pre-match estimate as pseudo-counts and in-match results updating it. A prior-strength parameter (`n0`) controls how much weight the prior gets. *(This is my reading of the approach.)* Before a match, this updating rule is mathematically the same as drawing `p` once from the Beta and playing iid points (a Polya urn), so `src/simulation.py` computes it exactly and checks it against the point-by-point simulation.
- Implementation: an exact engine (dynamic programming over the score, vectorised over matches) and a Monte Carlo engine share the same rules. Each Slam's deciding-set rule is applied by year (advantage set, tiebreak at 6-6, tiebreak at 12-12, 10-point tiebreak). Pre-match serve probabilities = tour-surface average + player's serve edge - opponent's return edge, using the Stage 4 opponent-adjusted estimates.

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

Test set: completed tour-level matches from the 2022 season to June 2026 (ATP n = 11,771, WTA n = 10,868). Every model is scored on the same matches. The 26 Laver Cup matches are left out because the simulation cannot score that format; including them for the other models changes no metric by more than 0.0003. Settings were chosen on 2019-21; the test seasons were scored once. Lower log loss, Brier score and ECE (expected calibration error) are better. Bold = best log loss for that tour. All numbers come from `notebooks/05_evaluation.ipynb` (also saved as `reports/results_test.csv`); model details are in notebooks 02-04.

| Model | Tour | Log loss | Brier | Accuracy | ECE | Calibration notes |
|---|---|---|---|---|---|---|
| Coin flip (reference) | ATP / WTA | 0.693 / 0.693 | 0.250 / 0.250 | 50.0% / 50.0% | - | - |
| Logistic regression, rank only | ATP | 0.627 | 0.219 | 64.3% | 0.016 | Too sure of heavy favourites: players it gives about 7% win about 14% |
| | WTA | 0.634 | 0.222 | 63.4% | 0.031 | Same pattern |
| Elo (surface-adjusted, tuned) | ATP | 0.618 | 0.215 | 65.0% | 0.022 | Overconfident about favourites on hard courts (predicts 68% on average, they win 65%) |
| | WTA | 0.617 | 0.214 | 65.5% | 0.030 | Overconfident about favourites on all surfaces |
| Logistic regression, Elo + rank | ATP | 0.613 | 0.213 | 65.5% | 0.014 | Mostly fixes Elo's overconfidence; grass still the worst-calibrated surface |
| | WTA | 0.612 | 0.212 | 65.7% | 0.014 | Same |
| Logistic regression, all Stage 4 features | ATP | 0.601 | 0.208 | 66.6% | 0.018 | Well calibrated across the range |
| | WTA | 0.604 | 0.209 | 66.8% | 0.011 | Same |
| XGBoost (temperature-scaled) | ATP | **0.599** | 0.207 | 66.3% | 0.015 | Raw model slightly overconfident (scaling factor 0.90, ECE 0.021); scaling fixes it |
| | WTA | **0.603** | 0.209 | 66.3% | 0.013 | No scaling needed (factor 1.00); grass the worst-calibrated surface (ECE 0.035) |
| Simulation (serve/return strengths, tuned) | ATP | 0.625 | 0.218 | 63.8% | 0.012 | Best calibrated of all, but separates winners from losers less well than any model except rank only |
| | WTA | 0.625 | 0.218 | 64.2% | 0.006 | Same |

Each step from rank to Elo to Elo + rank improves log loss by more than sampling noise (paired bootstrap, 95% intervals exclude zero), but the gains are small: 0.003-0.017 per step. Accuracy separates the models by under 2 points.

The Stage 4 features improve log loss by a further 0.012 (ATP) and 0.008 (WTA) even in a linear model. XGBoost adds 0.0025 on top for the ATP (95% interval excludes zero) and 0.0011 for the WTA (within noise): **better features matter more than a more complex model**. After Elo, the largest feature effects are surface experience, age (younger players outperform their rating), opponent-adjusted serve and return strength (ATP only) and recent match load.

**The structural model is the weakest pre-match forecaster.** It is worse than XGBoost by 0.026 (ATP) and 0.022 (WTA) log loss (95% intervals exclude zero), and worse than Elo alone. It is not miscalibrated. Pre-match serve and return estimates simply miss what Elo, rank, age and recent activity capture. The gap is largest for players with little serve history (0.10-0.13 log loss when one player has under 500 serve points on record; the simulation treats them as tour average, while XGBoost knows they are usually weaker) and on clay. The engine itself is checked two ways. Exact and Monte Carlo results agree within simulation error. Given each player's *actual* in-match serve rate, it picks the winner of 93.5% (ATP) and 95.5% (WTA) of 10,152 Grand Slam matches. Its strengths are what a match-level model cannot give: in-play probabilities from any score, set and score distributions, and format what-ifs.

![Calibration curves for every model on the test seasons](reports/figures/evaluation_calibration_all.png)

**Where the models differ** (`notebooks/05_evaluation.ipynb`, section 4). Slices use only pre-match information.
- **XGBoost beats Elo everywhere**: on every surface, event level and round, and in every test season (by 0.010-0.030 log loss per season).
- **Its gain is largest where Elo knows least.** When one player has fewer than 20 tour-level matches, XGBoost beats Elo by 0.028 (ATP) and 0.036 (WTA). In big mismatches (ranking gap above 10x) the gain is 0.021-0.023. It adds almost nothing for WTA matches between two experienced players (300+ matches each) and little in WTA quarter-finals and later (0.007).
- **Best of 5 is the most predictable format.** ATP Grand Slam log loss is 0.520 against about 0.617 at other events: more points per match leaves less room for luck.
- **Close rankings stay close to a coin flip.** With rankings within a factor of 1.5, even the best model scores 0.67.

![Log loss by player experience and ranking gap](reports/figures/evaluation_slices.png)

## 7. Diagnostics and Troubleshooting Notes

Checks run on the final test predictions (`notebooks/05_evaluation.ipynb`, section 5) and what they found:
- **Leakage:** accuracy is about 66%, in line with the pre-match information available, and no single feature gives an implausible jump. Leakage tests for the Elo and every history feature are in `tests/` (one real leak, player height, was found and removed in Stage 4).
- **Calibration by surface:** grass has the highest calibration error for most models (XGBoost WTA: 0.035). Grass is also the smallest slice (about 1,200 matches per tour), and calibration error is biased upwards in small samples. Worth watching, but not proven to be a grass problem.
- **Heavy favourites:** from 50% to 90%, observed upsets match XGBoost's expected count to within about 5%. Above 90%, favourites lose less often than predicted (41 upsets against 58 expected across both tours, one-sided Poisson p ≈ 0.01). The model is slightly under-confident about the heaviest favourites, which are under 4% of matches.
- **Stability over time:** XGBoost's test log loss does not drift upwards from 2022 to 2026, although it was trained only on data through 2021.
- **The sport itself has drifted.** Elo's favourite won 69.4% of ATP matches in 2009-16 but 64.9% in 2022-26, and Elo log loss rose from 0.575 to 0.618. The WTA became less predictable earlier (log loss 0.577 in 2000-08, 0.604 in 2009-16, 0.617 in 2022-26). The test seasons are among the hardest in the data, so absolute accuracy here should not be compared with studies tested on earlier years without allowing for this.
- **Most confident misses:** the five worst predictions per tour are real, well-known upsets (for example, Van de Zandschulp beating Alcaraz at the 2024 US Open), not data errors.

![How predictable tennis has been, season by season](reports/figures/evaluation_drift.png)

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

**Stage 4: features and XGBoost (`src/features.py`, `src/models.py`, `notebooks/03_xgboost.ipynb`)**
- *Leakage test for every history feature:* `tests/test_features.py` takes real 2014-16 ATP matches, reverses the results and changes the statistics, minutes and scores of every match from position *k* onward, then checks that every feature for matches up to *k* is identical (and that later features do change).
- *Height leaked future success:* in the first run, height was the third most important WTA feature. Checking why showed that the dataset records height for 90% of WTA players who go on to play 100+ tour matches but only 17% of those with 5 or fewer (ATP: 100% vs 61%). Height *being present* therefore says "this player will have a long career", which is information from the future. Height was removed for both tours, and a test now checks that it stays out. Test log loss barely changed (WTA 0.6026 to 0.6027) because other features carried the same signal, but the importance chart had been misleading.
- *Slow features:* the first build took 50 s per tour because of per-group Python functions for head-to-head and event fatigue. Rewriting them as vectorised cumulative sums brought it to 2 s with identical values.
- *Test bug, not code bug:* one expected value in the trailing-baseline test was wrong (the window had no data, so NaN was correct). The test case was rewritten and extended.
- *Symmetry for trees:* XGBoost is trained on each match from both players' sides, and its prediction averages both orderings, so P(A beats B) = 1 - P(B beats A) exactly.
- *Calibration choice:* temperature scaling (one parameter, no intercept) keeps the symmetry and the ordering of predictions. Isotonic regression would break the symmetry. Fitted on validation predictions of the 2000-2018 model, then applied to the model refitted on 2000-2021.
- *Complexity vs features:* a logistic regression on the same difference features gets 83% (ATP) and 88% (WTA) of XGBoost's improvement over the Stage 3 benchmark.

**Stage 5: simulation (`src/simulation.py`, `notebooks/04_simulation.ipynb`)**
- *Two engines, one set of rules:* a Monte Carlo simulation alone needs about 200,000 runs per match for 0.1 pp precision, too slow for 34,000 matches and a tuning grid. An exact engine (dynamic programming, with deuce, long tiebreaks and advantage sets solved in closed form) runs a whole batch in milliseconds. The Monte Carlo engine is kept as an independent check (40 rule tests; the two agree in every format).
- *Bug found reviewing the rules:* the first draft let any 7-6 score end a set. Under the Wimbledon 2019-21 rule (tiebreak at 12-12), 7-6 in the deciding set is not over. A one-game margin now ends a set only right after a tiebreak.
- *Momentum is uncertainty:* the Beta-updating simulation and the "draw p once from the Beta" calculation agree (to about 0.002), so before the match the momentum idea is equivalent to being unsure of each player's serve strength. Tuned on 2019-21, it barely matters: the best ATP `n0` (400) beats the iid model by 0.0006, and for the WTA iid is best.
- *Oracle under-confidence is expected:* fed each player's actual in-match serve rate, the engine says 65% where the observed rate is 82%. The realised rates already contain how the match went, and replaying it adds fresh randomness. The 5.5% of Slam matches it gets wrong are ones where the winner won the important points rather than more points.
- *What the simulation misses:* its disagreement with XGBoost correlates with differences in recent match load (-0.45 to -0.48), Elo (-0.30) and age (+0.22 to +0.35). All three are information the serve/return summary does not carry.

**Stage 6: evaluation (`notebooks/05_evaluation.ipynb`)**
- *One scoring pass for every model:* notebook 02 did not save its test predictions, so the Elo and logistic baselines could not be rescored next to the later models. It now writes `predictions_stage3.parquet`; the rerun reproduced its results exactly. All models are now scored together on one shared set of matches, and the README table comes from that single pass.
- *Correction:* the Stage 5 text said the simulation left out Next Gen Finals and Laver Cup matches. In fact only the 26 Laver Cup matches are affected. Next Gen Finals matches (first to 4 games) were never in any test set: cleaning flags their short-set scores as inconsistent, and evaluation uses completed matches only.
- *Slices by pre-match information only:* error analysis groups matches by ranking gap, experience, surface, level and round, never by a model's own predicted probability, which would favour that model.
- *Small slices left out of charts:* matches with an unranked player (28 ATP, 53 WTA) are in the tables but not the ranking-gap chart, where they dominated the scale.

## 8. Limitations
- Point-by-point data covers only the four Grand Slams: 2011-2024 for Wimbledon and the US Open, 2011-2021 for the Australian and French Opens (none from 2022 onward), no Wimbledon 2020, and only some first-round matches in early years.
- WTA serve and return statistics are only reliable from 2016, so WTA models using them have a shorter history than ATP models.
- The iid-point assumption in the simulation ignores momentum and fatigue effects beyond the Beta update.
- Rankings and Elo lag form changes.
- Results are not betting advice.

## 9. Next Steps
- Feed the simulator serve probabilities implied by the ML model (solve for the point edge that reproduces its match probability), so in-play and score forecasts inherit the ML model's pre-match accuracy.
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
