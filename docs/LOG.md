# Build log: what I tried and why it changed

A stage-by-stage record of problems found, decisions changed and mistakes fixed, including failures. The README states the results; this file explains how they were reached.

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

**After Stage 7: cleanup**
- *Duplicated notebook code:* notebooks 03 and 04 each rebuilt the tuned Elo and all features with the same loop, and five notebooks drew calibration curves with slightly different copies of the same code. These now share `load_params` (`src/elo.py`), `build_all_features` (`src/features.py`) and `plot_calibration` / `set_style` (`src/plots.py`). Rerunning every notebook gave identical predictions and results.
- *Repetitive README:* the same findings appeared in up to five places. The README now states each finding once, and this log moved here from README Section 7.
