"""Weekly 2026 record of the two things the 11 November report said to track.

Rule A, at the OPENING line: a ridge on (Elo - open, nfelo - open) fitted on 2009-2025 predicts margin - open; bet the
model's side of the opening spread, flat $1 at -110. Scored on cover rate at the open, return per dollar, and
closing-line value (how far the close moved toward the pick, in points and in probability points with a normal of
sd 13.5 around the line).
Rule B, at the CLOSING line: the least-squares stack of (closing line, nfelo, opening line) fitted on 2009-2025; bet its
side of the closing spread only when it disagrees with the close by more than 2 points (the one cell above break-even
in the 2013-2025 test, 56.5% on 437 bets).

Re-run after each week's nfelo file update (data/raw/external/nfelo_games.csv carries the open and close) and feature
rebuild. An optional first argument points at a newer nfelo file, e.g. data/raw/external/nfelo_games_2026-12-21.csv,
so the October file the historical results were built from can stay in place. Games with an opening line but no score are printed as the pending picks.
Outputs: data/processed/open_line_record_2026.csv (one row per game), open_line_record_2026_weekly.csv,
open_line_record_2026_summary.json, reports/figures/open_line_record_2026.png.
"""

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmrisk import DATA_PROCESSED, DATA_RAW, FIGURES
from pmrisk.nfl import nfelo_game_id

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
WIN, SD, THR_B = 100 / 110, 13.5, 2.0

# ---- data ----------------------------------------------------------------------------------------------------------
g = pd.read_parquet(DATA_PROCESSED / "features" / "games_features.parquet")
g = g[g.season >= 2000].reset_index(drop=True)
NFELO = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_RAW / "external" / "nfelo_games.csv"   # optional path to a newer nfelo file
print(f"nfelo file: {NFELO}")
n = pd.read_csv(NFELO, index_col=0)
n["game_id"] = n.game_id.map(nfelo_game_id)
ratio = (-n.nfelo_home_line_open / n.nfelo_dif_open).replace([np.inf, -np.inf], np.nan).median()
n["nfelo"] = n.nfelo_dif_base * ratio
n["open_line"] = -n.home_line_open
n["close_nfelo"] = -n.home_line_close
g = g.merge(n[["game_id", "nfelo", "open_line", "close_nfelo"]], on="game_id", how="left")
g["close"] = g.spread_line.fillna(g.close_nfelo)              # nflverse closing spread; nfelo's close where nflverse has none yet
g["elo_minus_open"] = g.elo_spread - g.open_line
g["nfelo_minus_open"] = g.nfelo - g.open_line
g["week_id"] = g.season.astype(str) + "_" + g.week.astype(str).str.zfill(2)

hist = g[g.season.between(2009, 2025) & g.open_line.notna() & g.margin.notna()]
live = g[(g.season == 2026) & g.open_line.notna()].copy()
print(f"history: {len(hist)} games 2009-2025 with an opening line; 2026: {len(live)} games with an opening line, "
      f"{live.margin.notna().sum()} completed (weeks {int(live.week.min())}-{int(live[live.margin.notna()].week.max())})")

# ---- rule A: residual to the open from Elo and nfelo ----------------------------------------------------------------
A_COLS = ["elo_minus_open", "nfelo_minus_open"]
tr = hist.dropna(subset=A_COLS)
ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(1, 6, 26))).fit(tr[A_COLS], tr.margin - tr.open_line)
live["A_forecast"] = live.open_line + ridge.predict(live[A_COLS])
live["A_disagree"] = live.A_forecast - live.open_line         # + = model likes the home side at the open
live["A_side"] = np.sign(live.A_disagree)
res = live.margin - live.open_line
live["A_covered"] = np.where(live.margin.isna() | (res == 0) | (live.A_side == 0), np.nan, (np.sign(res) == live.A_side).astype(float))
live["A_pnl"] = live.A_covered.map({1.0: WIN, 0.0: -1.0})
live["A_clv_pts"] = (live.close - live.open_line) * live.A_side
live["A_clv_prob_pts"] = 100 * (norm.cdf(live.A_clv_pts / SD) - 0.5)

# ---- rule B: the nfelo + open stack against the close, large disagreements only -------------------------------------
B_COLS = ["close", "nfelo", "open_line"]
trb = hist.dropna(subset=B_COLS)
stack = make_pipeline(SimpleImputer(strategy="median"), LinearRegression()).fit(trb[B_COLS], trb.margin)
okb = live[B_COLS].notna().all(axis=1)
live["B_forecast"] = np.nan; live.loc[okb, "B_forecast"] = stack.predict(live.loc[okb, B_COLS])
live["B_disagree"] = live.B_forecast - live.close
live["B_side"] = np.where(live.B_disagree.abs() > THR_B, np.sign(live.B_disagree), 0)
resb = live.margin - live.close
live["B_covered"] = np.where(live.margin.isna() | (resb == 0) | (live.B_side == 0), np.nan, (np.sign(resb) == live.B_side).astype(float))
live["B_pnl"] = live.B_covered.map({1.0: WIN, 0.0: -1.0})
print(f"rule A ridge weights (standardised): {dict(zip(A_COLS, ridge[-1].coef_.round(3)))}, alpha {ridge[-1].alpha_:.0f}; "
      f"rule B stack weights: {dict(zip(B_COLS, stack[-1].coef_.round(3)))}")

cols = ["game_id", "week", "home_team", "away_team", "margin", "open_line", "close", "elo_spread", "nfelo",
        "A_forecast", "A_disagree", "A_side", "A_covered", "A_pnl", "A_clv_pts", "A_clv_prob_pts",
        "B_forecast", "B_disagree", "B_side", "B_covered", "B_pnl"]
live = live.sort_values(["week", "game_id"])
live[cols].round(3).to_csv(DATA_PROCESSED / "open_line_record_2026.csv", index=False)


# ---- weekly table -----------------------------------------------------------------------------------------------------
def summarise(d, label):
    done = d[d.margin.notna()]
    a = done[done.A_covered.notna()]; a2 = a[a.A_disagree.abs() > 2]; b = done[done.B_covered.notna()]
    def pct(s): return round(100 * float(s.mean()), 1) if len(s) else np.nan
    def roi(s): return round(100 * float(s.mean()), 1) if len(s) else np.nan
    return {"week": label, "games": int(len(done)),
            "A_picks": int(len(a)), "A_cover_pct": pct(a.A_covered), "A_return_pct": roi(a.A_pnl),
            "A_clv_pts": round(float(a.A_clv_pts.mean()), 2) if len(a) else np.nan,
            "A_clv_prob_pts": round(float(a.A_clv_prob_pts.mean()), 2) if len(a) else np.nan,
            "A_close_toward_pick_pct": pct(a.A_clv_pts > 0), "A_close_against_pct": pct(a.A_clv_pts < 0),
            "A_picks_gt2": int(len(a2)), "A_cover_gt2_pct": pct(a2.A_covered), "A_return_gt2_pct": roi(a2.A_pnl),
            "B_picks": int(len(b)), "B_cover_pct": pct(b.B_covered), "B_return_pct": roi(b.B_pnl)}


weeks = sorted(live[live.margin.notna()].week.unique())
weekly = pd.DataFrame([summarise(live[live.week == w], int(w)) for w in weeks] + [summarise(live, "season")])
weekly.to_csv(DATA_PROCESSED / "open_line_record_2026_weekly.csv", index=False)
print("\nRule A at the opening line (cover %, return per $ in %, CLV in points and probability points) and rule B at the close:\n",
      weekly.to_string(index=False))
season = weekly.iloc[-1]
done = live[live.margin.notna() & live.A_covered.notna()]
se_cover = 100 * done.A_covered.std() / np.sqrt(len(done)) if len(done) > 1 else np.nan
se_clv = done.A_clv_pts.std() / np.sqrt(len(done)) if len(done) > 1 else np.nan
print(f"\nSeason so far, rule A: {season.A_picks} picks cover {season.A_cover_pct}% (se {se_cover:.1f}), return {season.A_return_pct}%, "
      f"CLV {season.A_clv_pts:+.2f} pts (se {se_clv:.2f}) = {season.A_clv_prob_pts:+.2f} probability points. "
      f"Rule B: {season.B_picks} picks cover {season.B_cover_pct}%.")

pending = live[live.margin.isna()]
if len(pending):
    print(f"\nPending picks ({len(pending)} games with an opening line and no result):")
    p = pending.assign(A_pick=np.where(pending.A_side > 0, pending.home_team, pending.away_team),
                       B_pick=np.where(pending.B_side > 0, pending.home_team, np.where(pending.B_side < 0, pending.away_team, "")))
    print(p[["game_id", "week", "open_line", "close", "A_forecast", "A_disagree", "A_pick", "B_disagree", "B_pick"]].round(2).to_string(index=False))
else:
    print("\nNo pending picks: the nfelo file has no opening lines beyond the completed games. Re-run after it updates.")

summary = {"games_2026": int(len(live)), "completed": int(live.margin.notna().sum()), "weeks": [int(w) for w in weeks],
           "weekly": weekly.to_dict("records"), "A_cover_se_pct": round(float(se_cover), 2), "A_clv_se_pts": round(float(se_clv), 3),
           "history_2013_2025": {"A_cover_pct": 53.3, "A_cover_gt2_pct": 58.7, "A_clv_pts": 0.46, "B_cover_pct": 56.5}}
json.dump(summary, open(DATA_PROCESSED / "open_line_record_2026_summary.json", "w"), indent=1, default=str)

# ---- figure ----------------------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
ax = axes[0]
d = done.sort_values(["week", "game_id"])
for lab, m, col in [("rule A: all picks at the open", d.A_pnl, "#55A868"), ("rule A: disagreement > 2 pts", d.A_pnl.where(d.A_disagree.abs() > 2, 0), "#4C72B0"),
                    ("rule B: stack vs close, > 2 pts", d.B_pnl.fillna(0), "#8172B2")]:
    ax.plot(np.arange(1, len(d) + 1), m.cumsum().values, lw=1.3, label=lab, color=col)
ax.axhline(0, color="k", lw=0.8)
for w in weeks[1:]:
    ax.axvline((d.week < w).sum() + 0.5, color="#ddd", lw=0.6)
ax.set(xlabel="2026 games in order (week boundaries in grey)", ylabel="cumulative profit, $1 flat bets at -110", title="2026 record")
ax.legend(fontsize=7, frameon=False)
ax = axes[1]
wk = weekly[weekly.week != "season"]
ax.bar(wk.week.astype(int), wk.A_clv_pts, color="#55A868", alpha=0.8, label="weekly mean CLV of rule A picks (points)")
ax.axhline(0.46, color="#55A868", lw=1, ls="--", label="2013-2025 average, 0.46")
ax.axhline(0, color="k", lw=0.8)
ax.set(xlabel="week", ylabel="close minus open, toward the pick (points)", title="Closing-line value by week")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(FIGURES / "open_line_record_2026.png"); plt.close(fig)
print("\nwrote data/processed/open_line_record_2026*.csv/json and reports/figures/open_line_record_2026.png")
