#!/usr/bin/env bash
# Reproduce every table and figure in reports/department_report.tex from the data in data/raw.
#
#   bash run_all.sh [--with-network] [--with-tape] [--from SCRIPT]
#     --with-network   also rebuild the feature table and the injury-timestamp audit (downloads from nflverse)
#     --with-tape      also run the Kalshi steps, which need the trade tape (README: "The Kalshi tape")
#     --from SCRIPT    skip the steps before SCRIPT (e.g. --from forecast_checks.py)
#
# Steps run one after another; the two forest steps take 10 to 20 minutes each on a laptop. Where a result in the
# report was computed on an earlier snapshot of the schedule, the step is run with the matching --asof date so the
# shipped numbers are reproduced from the current data. Results go to data/processed, figures to reports/figures.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
NET=0; TAPE=0; FROM=""
while [ $# -gt 0 ]; do
  case "$1" in
    --with-network) NET=1 ;;
    --with-tape) TAPE=1 ;;
    --from) FROM="$2"; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
STARTED=0
run() {   # run SCRIPT "what it produces" [args...]
  local script="$1" what="$2"; shift 2
  if [ -n "$FROM" ] && [ $STARTED = 0 ]; then
    if [ "$script" = "$FROM" ]; then STARTED=1; else echo "skip $script"; return; fi
  fi
  echo; echo "=== $(date +%H:%M:%S)  $script $*   [$what]"
  "$PY" "scripts/$script" "$@"
}

if [ $NET = 1 ]; then
  run pull_nfl.py            "schedules and closing lines from nflverse"
  run build_features.py      "feature table; uses the cached per-season play-by-play aggregates, downloads injuries and snap counts"
  run leakage_audit_lines.py "injury-report timestamps, Section 3.2; downloads injury reports"
fi
run test_leakage.py          "perturbation test, Section 3.2"
run analyze_features.py      "feature correlations, Section 5.2"                   --asof 2026-10-30
run eda_nfl.py               "margin distribution, Figure 1, Section 4.2"          --asof 2026-09-29
run toy_score_model.py       "Pittsburgh at Cleveland, Table 2"                    --asof 2026-09-29
if [ $TAPE = 1 ]; then
  run eda_kalshi.py          "pre-kickoff prices and calibration, Section 3.3"     --asof 2026-09-30 --season 2026
  run tape_totals.py         "markets, trades and contracts by kind, Section 3.3"
fi
run model_rf.py              "forest and ridge, walk-forward; Table 3, Figures 2 and 3"
run model_rf_noweather.py    "refit without the weather columns, Section 3.2"
run rf_bivariate.py          "residual structure, Section 5.5"
run forecast_checks.py       "paired errors, calibration and Brier scores, Sections 5.2 and 5.5"
run model_rf_2026.py         "48-game live check, Section 5.5"
run ensemble_external.py     "stacking with nfelo and the lines, Table 4"
run ensemble_line.py         "models given the closing line, Table 5"
run ensemble_line_open.py    "signals against the opening line, Section 6.2"
run line_var.py              "open-to-close moves, Table 7 and Figure 4"           --no-backtest
run line_move_partial_adjustment.py "partial adjustment, Table 8 and Figure 5"
run open_line_record_2026.py "2026 record with the December nfelo file, Section 6.3" data/raw/external/nfelo_games_2026-12-21.csv
run open_line_strategy_tests.py "thresholds, Table 9 and Figure 6"
run compare_nfelo_vintages.py "October versus December nfelo files, Section 3.1"
echo; echo "=== $(date +%H:%M:%S)  done"
