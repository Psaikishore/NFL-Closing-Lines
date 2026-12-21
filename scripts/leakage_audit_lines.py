"""Leakage audit for the line work (25 November report).

Three checks that the perturbation test (test_leakage.py) does not cover:
1. Injury reports: the feature table matches reports to games by (season, week, team). Was every report row filed
   before the game's kickoff? Uses nflreadpy injuries' date_modified against the schedule kickoff.
2. Line inputs: which market columns each model sees and when that information exists (open vs close). Reported from
   the model definitions, with the open-to-close move checked against the models that use it.
3. nfelo hindsight: nfelo's historical ratings come from its current model. How much closer is nfelo to the closing
   line than Elo is, by era? If nfelo tracked the close much better in old seasons than in recent ones, that is the
   signature of back-fitting.
Output: data/processed/leakage_audit_lines.json and a printed summary.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmrisk import DATA_PROCESSED, DATA_RAW
import nflreadpy as nfl
from pmrisk.features import franchise
from pmrisk.nfl import nfelo_game_id

out = {}
g = pd.read_parquet(DATA_PROCESSED / "features" / "games_features.parquet")
g = g[g.season >= 2009]
g["kickoff"] = pd.to_datetime(g.kickoff, utc=True)

# ---- 1. injury report timing -----------------------------------------------------------------------------------------
inj = nfl.load_injuries(list(range(2009, 2026))).to_pandas()
print("injuries columns:", list(inj.columns))
inj["team"] = inj.team.map(franchise)
tg = pd.concat([g[["game_id", "season", "week", "home_team", "kickoff"]].rename(columns={"home_team": "team"}),
                g[["game_id", "season", "week", "away_team", "kickoff"]].rename(columns={"away_team": "team"})])
m = inj.merge(tg, on=["season", "week", "team"], how="inner")
m["modified"] = pd.to_datetime(m.date_modified, utc=True, errors="coerce")
m["hours_before_kickoff"] = (m.kickoff - m.modified).dt.total_seconds() / 3600
m["after_kickoff"] = m.hours_before_kickoff < 0
by_season = m.groupby("season").agg(rows=("after_kickoff", "size"), after_kickoff=("after_kickoff", "sum"),
                                    share_after_pct=("after_kickoff", lambda s: round(100 * s.mean(), 2)),
                                    median_hours_before=("hours_before_kickoff", "median"),
                                    no_timestamp=("modified", lambda s: int(s.isna().sum()))).reset_index()
print("\nInjury report rows matched to games, by season:\n", by_season.to_string(index=False))
late = m[m.after_kickoff]
print(f"\nrows modified after kickoff: {len(late)} of {len(m)} ({100 * len(late) / len(m):.2f}%); "
      f"games touched: {late.game_id.nunique()} of {m.game_id.nunique()}")
if len(late):
    print("hours after kickoff, quantiles:", late.hours_before_kickoff.mul(-1).quantile([0.5, 0.9, 0.99]).round(1).to_dict())
    print("status of late rows:", late.report_status.value_counts().to_dict())
    # does the late modification change the status that the feature used? Compare Out/Doubtful share late vs on time
late_games = late.groupby("game_id").size()
out["injuries"] = {"rows": int(len(m)), "after_kickoff_rows": int(len(late)), "after_kickoff_pct": round(100 * len(late) / len(m), 3),
                   "games_with_any_late_row": int(late.game_id.nunique()), "games": int(m.game_id.nunique()),
                   "by_season": by_season.to_dict("records"),
                   "note": "features use the week's report by (season, week, team); rows modified after kickoff are the leak candidates"}

# ---- 2. line inputs per model ------------------------------------------------------------------------------------------
n = pd.read_csv(DATA_RAW / "external" / "nfelo_games.csv", index_col=0)
n["game_id"] = n.game_id.map(nfelo_game_id)
gg = g.merge(n[["game_id", "home_line_open", "home_line_close", "nfelo_dif_base"]], on="game_id", how="inner")
gg["open"] = -gg.home_line_open; gg["close_nfelo"] = -gg.home_line_close
moved = (gg.spread_line - gg.open).abs() > 0
out["line_inputs"] = {
    "closing-line models (week_1111 table 1)": "all see spread_line (close); residual ridge 3-input also sees line_move = close - open; both exist only at the close, and the scoring is against the close",
    "opening-line models (week_1111 table 2)": "see open_line, elo_spread, nfelo (and features); never spread_line or line_move; trained on margin - open",
    "nflverse close vs nfelo close agree within 0.5 pts (%)": round(100 * ((gg.spread_line - gg.close_nfelo).abs() <= 0.5).mean(), 1),
    "games where the line moved (%)": round(100 * moved.mean(), 1),
}
print("\nline inputs:", json.dumps(out["line_inputs"], indent=1))

# ---- 3. nfelo hindsight by era ----------------------------------------------------------------------------------------
ratio = (-n.nfelo_home_line_open / n.nfelo_dif_open).replace([np.inf, -np.inf], np.nan).median()
gg["nfelo"] = gg.nfelo_dif_base * ratio
rows = []
for lo, hi in [(2009, 2012), (2013, 2016), (2017, 2020), (2021, 2025)]:
    d = gg[gg.season.between(lo, hi)].dropna(subset=["nfelo", "elo_spread", "spread_line", "margin"])
    rows.append({"era": f"{lo}-{hi}", "games": len(d),
                 "mae_nfelo_vs_close": round((d.nfelo - d.spread_line).abs().mean(), 2),
                 "mae_elo_vs_close": round((d.elo_spread - d.spread_line).abs().mean(), 2),
                 "mae_nfelo_vs_margin": round((d.nfelo - d.margin).abs().mean(), 2),
                 "mae_elo_vs_margin": round((d.elo_spread - d.margin).abs().mean(), 2),
                 "mae_close_vs_margin": round((d.spread_line - d.margin).abs().mean(), 2)})
era = pd.DataFrame(rows)
print("\nnfelo vs Elo by era (hindsight check):\n", era.to_string(index=False))
out["nfelo_by_era"] = era.to_dict("records")
json.dump(out, open(DATA_PROCESSED / "leakage_audit_lines.json", "w"), indent=1, default=str)
print("\nwrote data/processed/leakage_audit_lines.json")
