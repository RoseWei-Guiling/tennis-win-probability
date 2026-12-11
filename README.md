# Tennis Match Win Probability: From Point-Level Stats to Match Forecasts

Pre-match win probabilities for ATP and WTA singles, built three ways (ratings, machine learning, and a point-by-point model of the scoring rules) and tested on 22,639 matches from 2022 to June 2026 that no model saw during development.

**Key results**
- **Best model:** XGBoost on leakage-safe player-history features, with log loss 0.599 (ATP) and 0.603 (WTA) against 0.618 / 0.617 for a tuned surface Elo and 0.693 for a coin flip. It picks the winner in about 66% of matches.
- **Features matter more than model complexity.** A logistic regression on the same features gets 83-88% of XGBoost's improvement over the Elo + ranking baseline.
- **The structural simulation** turns serve and return strength into match probabilities exactly under every format's rules. It is well calibrated but weaker before the match (0.625), because serve and return records miss what ratings, age and recent activity capture.
- **Calibrated:** the final models' calibration error is 0.011-0.018; the best model is slightly under-confident only for favourites above 90%.
- **The gains, and the disagreements, are concentrated** where ratings know least: players with little tour history, and big mismatches.
- **The 2022-26 seasons are among the hardest to predict in the data:** the Elo favourite won 69% of ATP matches in 2009-16 but 65% in 2022-26.

## 1. Problem and Motivation

Estimate the probability that Player A beats Player B **before** a match starts, and explain *why* each modelling choice was made. In-match (live) forecasting was a stretch goal. The simulator is built to support it, but it is not evaluated here (see Next Steps).

Two complementary approaches are compared:

1. **Statistical / ML models** that predict the match outcome directly from player features.
2. **A structural point-level simulation** that builds match probability up from serve and return point-win probabilities (point -> game -> set -> match).

**Questions this project answers** (short answers in Key results, details in Section 6)
- How much does a well-built ML model improve on a simple Elo baseline?
- Are the probabilities *calibrated* (does "70%" win about 70% of the time)?
- When does the structural simulation disagree with the ML model, and why?

## 2. Data

| Source | Use | Notes |
|---|---|---|
| Sackmann archive `atp/` / `wta/` | Match results, surface, round, rankings, serve stats | Main modelling dataset |
| Sackmann archive `slam_pointbypoint/` | Point-by-point logs (Grand Slams 2011-2024) | EDA (is each point independent?) and checking the simulator against real matches |
| Jeff Sackmann `tennis_MatchChartingProject` (optional) | Shot-level charting | Stretch goal; not used in this version |

Jeff Sackmann's original `tennis_atp`, `tennis_wta` and `tennis_slam_pointbypoint` repos are no longer public on GitHub, so the data comes from the [Jeff Sackmann Tennis Data Archive](https://github.com/Aneeshers/tennis-sackmann-archive), an archival mirror of those datasets. The Match Charting Project is still published by Sackmann directly.

**Licence:** the data is CC BY-NC-SA 4.0 (attribute Jeff Sackmann, link the source, non-commercial use, share-alike). This repo is a non-commercial portfolio project and credits both Sackmann and the archive mirror.

## 3. Repository Structure

```
tennis-win-probability/
├── README.md
├── data/
│   ├── raw/                 # downloaded Sackmann files (git-ignored)
│   └── processed/           # cleaned tables and saved predictions (git-ignored)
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
│   ├── models.py            # symmetric logistic regression and XGBoost, temperature scaling
│   ├── simulation.py        # exact and Monte Carlo point -> match engines
│   ├── evaluate.py          # metrics, calibration, splits
│   └── plots.py             # shared figure style and calibration plot
├── docs/LOG.md              # build log: what I tried and why it changed
├── tests/                   # pytest suite (download selection, cleaning, leakage, simulator rules)
├── reports/
│   ├── figures/
│   ├── results_test.csv     # the Section 6 table
│   ├── elo_params.json      # tuned Elo settings
│   └── simulation_params.json
├── requirements.txt
└── LICENSE
```

## 4. Methodology

### 4.1 Exploratory analysis (statistics first)

**What the EDA found** (`notebooks/01_eda.ipynb`), and what it changed:
- The favourite by ranking wins about 65% (ATP) and 67% (WTA) of matches, so accuracy alone says little. Log loss is the headline metric.
- Treating points as independent reproduces observed hold rates to within 0.3-0.4 percentage points. That supports the point-to-game step of the simulator.
- Points are not perfectly independent: servers win about 2 points in 100 more when ahead in a game and fewer when behind, and ATP servers win 1.1 pp less on break points. The effects are small and mostly cancel out within a game.
- Serve and return rates are noisy. Split-half reliability only reaches about 0.6 at 700-1,000 serve points, so every rate feature is shrunk towards the tour average according to sample size.
- WTA serve statistics are near-complete only from 2016, and serve dominance has drifted up over the decades. So rates are compared with the same season's tour and surface average.

### 4.2 Models (simple to complex)

Each model adds one thing to the one before, so every step can be measured:
rank only -> surface-adjusted Elo -> logistic regression on Elo + rank -> logistic regression on all player-history features -> XGBoost on the same features. Alongside them, a structural simulation predicts from serve and return strength alone. Why each was chosen is in Section 5.

**Simulation design (adapted from the DraftKings Engineering approach)**
- Each point is won by the server with that player's serve-point probability, independently of other points.
- A `MatchFormat` object sets best of 3 or 5 and the deciding-set rule, applied for each Grand Slam by year (advantage set, tiebreak at 6-6, tiebreak at 12-12, 10-point tiebreak).
- Two engines share the same rules: an exact one (dynamic programming over the score, vectorised over matches) scores every match, and a Monte Carlo one plays points one by one as an independent check and for score distributions.
- Inputs: each player's serve probability = tour-surface average + the player's serve edge - the opponent's return edge, using the opponent-adjusted, shrunk estimates from the feature pipeline.
- *Momentum:* the serve probability can follow `p ~ Beta(alpha, beta)`, starting from the pre-match estimate with prior strength `n0` and updating on every point that player serves *(my reading of the DraftKings approach)*. Before a match this is mathematically the same as drawing `p` once from the Beta (a Polya urn), so it is computed exactly and checked against the point-by-point simulation. Tuned on 2019-21, it barely changes anything.
- Checks: the two engines agree within simulation error in every format (40 rule tests). Given each player's *actual* in-match serve rate, the engine picks the winner of 93.5% (ATP) and 95.5% (WTA) of 10,152 Grand Slam matches.

## 5. Model Selection and Justification

| Decision | Choice | Rationale | Trade-off |
|---|---|---|---|
| Baseline | Elo (surface-adjusted) | Strong, simple, interpretable | Ignores serve/return detail |
| Linear model | Logistic regression | Transparent coefficients | Misses interactions |
| Main ML model | XGBoost | Handles tabular interactions and mixed features | Overfitting and miscalibration risk, so probabilities are calibrated and compared against baselines |
| Structural model | Exact engine, with Monte Carlo as a check | Interpretable path from point to match; exact and fast enough to score every match | Depends on good serve/return estimates; iid-point assumption is a simplification |
| Metric | Log loss / Brier / calibration; accuracy reported but not the headline | Probabilities matter, not just winners | Less intuitive than accuracy |
| Leakage control | Every feature built only from earlier matches, in a round-aware match order; tests reverse later results and check nothing earlier changes | Leakage is the easiest way to get impressive, useless results | Order within an event relies on round and match number (all matches share the event start date) |
| Splits | Train to 2018, tune on 2019-21, test 2022-26 once | Mimics forecasting the future; no shuffled splits | Older training data reflects an era that was easier to predict |
| Player order | Player 1 / 2 by a hash of the match id; models symmetric | P(A beats B) = 1 - P(B beats A) exactly; no "winner listed first" leak | Slightly more complex training (XGBoost sees both orderings) |
| Elo settings | K, K decay and surface blend tuned on 2019-21 | Default settings were overconfident (ATP validation ECE 0.051) | Tuned on only three seasons |
| Feature noise | Serve/return rates shrunk to the tour average by sample size, opponent-adjusted | EDA showed raw rates are mostly noise below about 1,000 points | Shrinkage strength is a choice (fixed pseudo-counts) |
| Calibration | Temperature scaling (one parameter) on validation predictions | Keeps symmetry and the ordering of predictions | Cannot fix calibration errors that differ by surface or probability range |
| Excluded input | Player height | Whether height is recorded at all depends on later career length (a leak) | Loses any real height effect |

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

Each step from rank to Elo to Elo + rank improves log loss by more than sampling noise (paired bootstrap in `notebooks/02_baselines.ipynb`, 95% intervals exclude zero), but the gains are small: 0.005-0.017 per step. Accuracy separates these three models by under 2 points.

The Stage 4 features improve log loss by a further 0.012 (ATP) and 0.008 (WTA) even in a linear model. XGBoost adds 0.0025 on top for the ATP (95% interval excludes zero) and 0.0011 for the WTA (within noise): **better features matter more than a more complex model**. After Elo, the largest feature effects are surface experience, age (younger players outperform their rating), opponent-adjusted serve and return strength (ATP only) and recent match load.

**The structural model is the weakest pre-match forecaster.** It is worse than XGBoost by 0.026 (ATP) and 0.022 (WTA) log loss (95% intervals exclude zero), and worse than Elo alone. It is not miscalibrated. Pre-match serve and return estimates simply miss what Elo, rank, age and recent activity capture. The gap is largest for players with little serve history (0.10-0.13 log loss when one player has under 500 serve points on record; the simulation treats them as tour average, while XGBoost knows they are usually weaker) and on clay. Its strengths are things a match-level model cannot give: set-score distributions, "what if this were best of 5?" comparisons, and a recursion over every score state that in-play forecasting can build on.

![Calibration curves for every model on the test seasons](reports/figures/evaluation_calibration_all.png)

**Where the models differ** (`notebooks/05_evaluation.ipynb`, section 4). Slices use only pre-match information.
- **XGBoost beats Elo everywhere**: on every surface, event level and round, and in every test season (by 0.010-0.030 log loss per season).
- **Its gain is largest where Elo knows least.** When one player has fewer than 20 tour-level matches, XGBoost beats Elo by 0.028 (ATP) and 0.036 (WTA). In big mismatches (ranking gap above 10x) the gain is 0.021-0.023. It adds almost nothing for WTA matches between two experienced players (300+ matches each) and little in WTA quarter-finals and later (0.007).
- **Best of 5 is the most predictable format.** ATP Grand Slam log loss is 0.520 against about 0.617 at other events: more points per match leaves less room for luck.
- **Close rankings stay close to a coin flip.** With rankings within a factor of 1.5, even the best model scores 0.67.

![Log loss by player experience and ranking gap](reports/figures/evaluation_slices.png)

## 7. Diagnostics and Troubleshooting Notes

Checks run on the final test predictions (`notebooks/05_evaluation.ipynb`, section 5) and what they found:
- **Leakage:** accuracy is about 66%, and no single feature gives an implausible jump. The leakage tests (Section 5) pass; one real leak, through player height, was found and removed.
- **Calibration by surface:** grass has the highest calibration error for most models (XGBoost WTA: 0.035). Grass is also the smallest slice (about 1,200 matches per tour), and calibration error is biased upwards in small samples. Worth watching, but not proven to be a grass problem.
- **Heavy favourites:** from 50% to 90%, observed upsets match XGBoost's expected count to within about 5%. Above 90%, favourites lose less often than predicted (41 upsets against 58 expected across both tours, one-sided Poisson p ≈ 0.01). The model is slightly under-confident about the heaviest favourites, which are under 4% of matches.
- **Stability over time:** XGBoost's test log loss does not drift upwards from 2022 to 2026, although it was trained only on data through 2021.
- **The sport itself has drifted.** Elo's favourite won 69.4% of ATP matches in 2009-16 but 64.9% in 2022-26, and Elo log loss rose from 0.575 to 0.618. The WTA became less predictable earlier (log loss 0.577 in 2000-08, 0.604 in 2009-16, 0.617 in 2022-26). The test seasons are among the hardest in the data, so absolute accuracy here should not be compared with studies tested on earlier years without allowing for this.
- **Most confident misses:** the five worst predictions per tour are real, well-known upsets (for example, Van de Zandschulp beating Alcaraz at the 2024 US Open), not data errors.

![How predictable tennis has been, season by season](reports/figures/evaluation_drift.png)

### Build log
How each result was reached, including the mistakes found and fixed along the way (a leak through player height, a biased first EDA analysis, test bugs, a wrong set-ending rule), is recorded stage by stage in [docs/LOG.md](docs/LOG.md).

## 8. Limitations
- Point-by-point data covers only the four Grand Slams: 2011-2024 for Wimbledon and the US Open, 2011-2021 for the Australian and French Opens (none from 2022 onward), no Wimbledon 2020, and only some first-round matches in early years.
- WTA serve and return statistics are only reliable from 2016, so WTA models using them have a shorter history than ATP models.
- The iid-point assumption in the simulation ignores momentum and fatigue effects beyond the Beta update.
- Rankings and Elo lag form changes.
- Only tour-level matches feed the Elo and features. Challenger and qualifying results are not used, so players arriving on tour start with little history.
- There is no bookmaker-odds benchmark. Betting markets are the strongest public forecasts, and the data source here has no odds.
- In-match forecasting is not evaluated, and the Match Charting Project data is not used.
- The test seasons (2022-26) are less predictable than earlier eras (Section 7), so absolute accuracy should not be compared directly with studies tested on earlier years.
- Results are not betting advice.

## 9. Next Steps
- Let the engines start from any score, then evaluate live (in-match) win probabilities on the Slam point-by-point data.
- Feed the simulator serve probabilities implied by the ML model (solve for the point edge that reproduces its match probability), so in-play and score forecasts inherit the ML model's pre-match accuracy.
- Add Challenger results to the Elo, which would also test the Stage 3 hypothesis about the near-constant K.
- Compare against bookmaker odds (needs a new data source).
- Extend the same pipeline to another sport (e.g. cricket or rugby).

## 10. Reproducing
```bash
git clone https://github.com/RoseWei-Guiling/tennis-win-probability.git
cd tennis-win-probability
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.download_data          # ATP + WTA tour-level matches 1991-2026, players, Slam point-by-point
python -m src.data                   # clean and write data/processed/*.parquet
pytest                               # run the test suite
cd notebooks
for nb in 01_eda 02_baselines 03_xgboost 04_simulation 05_evaluation; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 $nb.ipynb
done
```

The notebooks must run in order: each saves the tables or predictions the next one reads. Tested with Python 3.12 on macOS.

`python -m src.download_data --help` lists the options (year range, tours, rankings files, `--dry-run`). The script downloads from a fixed commit of the archive mirror and checks every file against the git blob hash, so a fresh clone always gets the same data. It also writes `data/raw/MANIFEST.csv` with each file's source URL, size and SHA-256.

## 11. References and Acknowledgements
- Jeff Sackmann, tennis datasets (CC BY-NC-SA 4.0), via the Jeff Sackmann Tennis Data Archive: https://github.com/Aneeshers/tennis-sackmann-archive
- Jeff Sackmann, Match Charting Project: https://github.com/JeffSackmann/tennis_MatchChartingProject
- DraftKings Engineering, *How to Build a Tennis Simulation*: https://careers.draftkings.com/life-at-draftkings/engineering/how-to-build-a-tennis-simulation/
- Tennis Abstract blog (player performance, win probability, match dynamics): https://www.tennisabstract.com/blog/
- Barnett, T. and Clarke, S. R. (2005), *Combining player statistics to predict outcomes of tennis matches*, IMA Journal of Management Mathematics 16(2). The serve-versus-return combination used for the simulator's inputs.
