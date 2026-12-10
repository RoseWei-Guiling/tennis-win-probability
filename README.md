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

`TBD` Fill in after evaluation.

| Model | Log loss | Brier | Accuracy | Calibration notes |
|---|---|---|---|---|
| Elo | TBD | TBD | TBD | TBD |
| Logistic regression | TBD | TBD | TBD | TBD |
| XGBoost | TBD | TBD | TBD | TBD |
| Simulation | TBD | TBD | TBD | TBD |

## 7. Diagnostics and Troubleshooting Notes

How problems are diagnosed, and what was found. Add real entries as they occur. Examples to look for:
- Overconfident on a surface? Check calibration by surface and re-fit or re-calibrate.
- Suspiciously high accuracy? Check for leakage (post-match stats, shuffled splits).
- Poor performance on rare player types or early-career players? Check sample-size effects.

## 8. Limitations
- Point-by-point data covers only the four Grand Slams (2011-2024).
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
pytest                               # run the test suite
# then run the notebooks in order
```

`python -m src.download_data --help` lists the options (year range, tours, rankings files, `--dry-run`). The script downloads from a fixed commit of the archive mirror and checks every file against the git blob hash, so a fresh clone always gets the same data. It also writes `data/raw/MANIFEST.csv` with each file's source URL, size and SHA-256.

## 11. References and Acknowledgements
- Jeff Sackmann, tennis datasets (CC BY-NC-SA 4.0), via the Jeff Sackmann Tennis Data Archive: https://github.com/Aneeshers/tennis-sackmann-archive
- Jeff Sackmann, Match Charting Project: https://github.com/JeffSackmann/tennis_MatchChartingProject
- DraftKings Engineering, *How to Build a Tennis Simulation*: https://careers.draftkings.com/life-at-draftkings/engineering/how-to-build-a-tennis-simulation/
- Tennis Abstract blog (player performance, win probability, match dynamics): https://www.tennisabstract.com/blog/
