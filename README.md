# NFL Closing Lines: can a model beat the line?

Code and data to reproduce the report *Can a Model Beat the Line? Forecasting NFL games against the opening and closing point spread* (`reports/department_report.pdf`, Department of Finance and Risk Engineering, NYU Tandon, December 2026).

The report asks whether a statistical model built from public data can forecast NFL games better than the sportsbook point spread. Against the closing line it cannot; against the opening line there is a small, qualified advantage. Every table and figure in the report is produced by a script in `scripts/`, and the script behind each table is named in a comment above it in `reports/department_report.tex`.

## Layout

```
src/pmrisk/            Python package: data loaders, feature construction, score distribution, line utilities
scripts/               one script per analysis step (see the table below)
data/raw/              inputs: nflverse schedules, nfelo game files, Kalshi markets and events
data/raw/external/     nfelo_games.csv (20 Oct 2026) and nfelo_games_2026-12-21.csv, FiveThirtyEight Elo
data/processed/        feature table, per-season play-by-play aggregates, and every result file the report quotes
reports/               department_report.tex, riskpredictor.bib, figures/, department_report.pdf
run_all.sh             runs the whole pipeline in order
environment.yml        conda environment (Python 3.12, pandas, pyarrow, scikit-learn, matplotlib, nflreadpy)
```

The repository is about 75 MB. The one input that is not in git is the Kalshi trade tape (61 million trades, 2.4 GB), which is attached to a GitHub release as two per-season parquet files; see *The Kalshi tape* below. It is needed only for Section 3.3 of the report.

## Setup

```bash
conda env create -f environment.yml
conda activate nfl
```

No API key is needed. The Kalshi endpoints used here are public, and nflverse data are downloaded without authentication.

## Reproducing the report

```bash
bash run_all.sh                      # everything that runs offline from the shipped data, about 45 minutes
bash run_all.sh --with-tape          # also the Kalshi steps (needs the tape, see below)
bash run_all.sh --with-network       # also rebuild the feature table and the injury-timestamp audit from nflverse
```

Each step prints what it writes. Results go to `data/processed/`, figures to `reports/figures/`. Steps run one at a time; the two forest steps (`model_rf.py`, `ensemble_line.py`) take 10 to 20 minutes each on a laptop, and the Kalshi step needs about 4 GB of memory. `bash run_all.sh --from forecast_checks.py` resumes from a given step.

**As-of dates.** Some results in the report were computed on an earlier snapshot of the schedule than the one shipped here (the schedule now runs to week 13 of 2026). Rather than ship several copies of the data, the scripts that depend on the snapshot take an `--asof` date, and `run_all.sh` passes the date each result was produced with: `eda_nfl.py` and `toy_score_model.py` use games played by 2026-09-29 (3,076 games from 2015), `analyze_features.py` counts games played by 2026-10-30 (7,384), and `eda_kalshi.py` uses trades to 2026-09-30 and the 2026 season only. The model, ensemble and line scripts test seasons up to 2025, so they are unaffected by the snapshot. To check that a run reproduces the shipped numbers, save a copy of `data/processed/` first and compare afterwards:

```bash
cp -r data/processed /tmp/baseline
bash run_all.sh
python scripts/compare_results.py /tmp/baseline
```

Then compile the report:

```bash
cd reports && pdflatex department_report && bibtex department_report && pdflatex department_report && pdflatex department_report
```

## What each script does

| Report section | Script | Inputs | Main outputs |
|---|---|---|---|
| 3.1 Data | `pull_nfl.py` | nflverse (network) | `data/raw/nflverse_schedules.parquet` |
| 3.1 nfelo vintages | `compare_nfelo_vintages.py` | the two nfelo files | `nfelo_vintage_comparison.json` |
| 3.2 Feature table, Table 1 | `build_features.py` | play-by-play aggregates in `data/processed/features/`, nflverse injuries and snap counts (network) | `features/games_features.parquet`, `feature_dictionary.csv` |
| 3.2 Perturbation test | `test_leakage.py` | feature caches | printed PASS/FAIL |
| 3.2 Injury timestamps | `leakage_audit_lines.py` | nflverse injuries (network), nfelo | `leakage_audit_lines.json` |
| 3.3 Kalshi | `eda_kalshi.py --asof 2026-09-30 --season 2026` | markets, events, trade tape, schedules | `kalshi_eda_summary.json`, `kalshi_eda_calibration.csv`, `kalshi_eda_winner_vs_book.csv` |
| 3.3 Tape totals | `tape_totals.py` | markets, trade tape | `kalshi_tape_totals.csv` |
| 4.2 Key numbers, Figure 1 | `eda_nfl.py` | schedules | `nfl_eda_summary.json`, `nfl_abs_margin.png` |
| 4.3 Table 2 | `toy_score_model.py` | schedules, `toy_live_quotes_PITCLE.csv` | `toy_summary_PITCLE.json` |
| 5.2 Table 3, Figures 2, 3 | `model_rf.py` | feature table | `model_rf_summary.json`, `model_rf_predictions.csv`, `rf_mae_by_season.png`, `rf_importance.png` |
| 3.2 Weather refit | `model_rf_noweather.py` | feature table | `model_rf_noweather_predictions.csv` |
| 5.2, 5.5 Paired errors, calibration | `forecast_checks.py` | predictions, schedules | `forecast_checks.json`, `forecast_checks_fixed_thresholds.csv` |
| 5.2 Feature correlations | `analyze_features.py` | feature table | `features_analysis_summary.json` |
| 5.5 Residual structure, Brier | `rf_bivariate.py` | predictions | `model_rf_bivariate.json` |
| 5.5 Live check | `model_rf_2026.py` | feature table, Kalshi pre-game prices | `model_rf_2026_summary.json` |
| 5.3 Table 4 | `ensemble_external.py` | predictions, nfelo, FiveThirtyEight | `ensemble_results.json` |
| 5.4 Table 5 | `ensemble_line.py` | feature table, nfelo, predictions | `ensemble_line_summary.json`, `ensemble_line/` |
| 6.2 Signals at the open | `ensemble_line_open.py` | feature table, nfelo | `ensemble_line_open_summary.json`, `ensemble_line/open_line_predictions.csv` |
| 6.1 Table 7, Figure 4 | `line_var.py --no-backtest` | nfelo, schedules | `line_var_summary.json`, `line_var_moves_by_season.csv`, `line_var_moves.png` |
| 6.2 Table 8, Figure 5 | `line_move_partial_adjustment.py` | `open_line_predictions.csv` | `line_move_partial_adjustment.json`, `line_move_partial_adjustment.png` |
| 6.3 2026 record | `open_line_record_2026.py data/raw/external/nfelo_games_2026-12-21.csv` | feature table, December nfelo file | `open_line_record_2026_summary.json` |
| 6.3 Table 9, Figure 6 | `open_line_strategy_tests.py` | `open_line_predictions.csv`, 2026 record | `open_line_strategy_tests.json`, `open_line_strategy_thresholds.png` |

`line_var.py` without `--no-backtest` also runs a line-move risk backtest on Kalshi hourly quotes (`data/raw/kalshi_candles.parquet`); the report does not use it.

## Data

**nflverse** (`data/raw/nflverse_schedules.parquet`, and the play-by-play behind `data/processed/features/`). Results, closing lines, play-by-play, rosters, injury reports and snap counts come from the nflverse project through the `nflreadpy` package. Pulling play-by-play for 1999--2026 takes a long time and several gigabytes, so the per-season aggregates the feature builder needs (`team_game_<year>.parquet`, `qb_game_<year>.parquet`, about 5 MB in total) are shipped; `build_features.py` uses them when present and downloads only injuries and snap counts.

**nfelo** (`data/raw/external/`). `nfelo_games.csv` was downloaded on 20 October 2026 from github.com/greerreNFL/nfelo (`output_data/nfelo_games.csv`) and is the file behind every historical result. `nfelo_games_2026-12-21.csv` is a later download used only for the 2026 record; the two differ in every historical rating, as Section 3.1 of the report describes. `fte_nfl_games.csv` is FiveThirtyEight's Elo game file.

**Kalshi** (`data/raw/kalshi_markets.parquet`, `kalshi_events.parquet`, `kalshi_candles.parquet`, and the trade tape). Pulled with `scripts/pull_kalshi.py` from Kalshi's public API, whose free `/historical/` endpoints hold every settled market and trade. The report's Section 3.3 numbers were computed on 30 September 2026 from a pull of the live endpoints; `eda_kalshi.py --asof 2026-09-30 --season 2026` reproduces them from the full tape by keeping only 2026 markets, games played by that date and trades created by then. The historical tier serves about a quarter fewer trade records for that window than the live endpoints did in September, but the contract volumes agree within 3% and every pre-kickoff number quoted in the report (96 team-markets, correlation 0.998, 1.1 percentage points, Brier scores, calibration buckets, in-play share) reproduces.

### The Kalshi tape

The full trade tape is 2.4 GB, above GitHub's file limits, so it is attached to the release `v1.0` of this repository as two parts, `kalshi_trades_2025.parquet` and `kalshi_trades_2026.parquet`. To fetch them:

```bash
python scripts/tape_parts.py download --repo Psaikishore/NFL-Closing-Lines --tag v1.0
```

Every script reads the parts directly. Alternatively, rebuild the tape yourself (several hours, no key needed):

```bash
python scripts/pull_kalshi.py
```

## Shipped results

`data/processed/` holds the result files exactly as used in the report, so the numbers can be checked without rerunning anything. `scripts/compare_results.py` compares a fresh run against them, number by number. A full rerun on 21 December 2026 (`run_all.sh --with-tape`) reproduced every number quoted in the report. The differences it did show were outside the report: the row order of games within a week in the prediction files; one key-number ratio at 2.88 instead of 2.87, because the simulated normal benchmark is drawn from the closing lines and a few 2026 lines were revised in nflverse after the first survey; the fourth decimal of Newey-West standard errors; the 2026 live block of `ensemble_line_summary.json`, which now covers 193 games instead of 108; and the Kalshi volume files, as described above. The forests and the permutation test are seeded, so they reproduce exactly on the same library versions and may differ in the last digit on others.

## Publishing the tape as a release

The two tape parts, `data/raw/kalshi_trades_2025.parquet` (0.4 GB) and `data/raw/kalshi_trades_2026.parquet` (1.0 GB), are produced by `python scripts/tape_parts.py split` from a full `data/raw/kalshi_trades.parquet`; they are ignored by git. To attach them to the repository on GitHub: create a release with tag `v1.0` on the repository page, drag the two files into the assets box (the limit is 2 GB per file), and publish. `tape_parts.py download --repo Psaikishore/NFL-Closing-Lines --tag v1.0` then fetches them.
