"""Follow-ups to ensemble_line.py for the 11 November report.

Three questions the first run left open:
  1. "Beating the line" as money: the realised return per dollar staked, flat bets at -110 on the model's side, for
     every closing-line model in data/processed/ensemble_line/margin_predictions.csv, overall and by disagreement.
  2. Opening lines: the closing line is the market's last word, so a bettor who wants an edge has to act before it.
     Models are given the OPENING line and asked to improve on it; scored against the open (what a bettor at open
     gets) and against the close (did the model see where the market was going?). The closing line itself is one of
     the "models": betting at open on the side the close later favoured is the closing-line-value benchmark.
  3. Feature cleaning: does dropping correlated features, or keeping only the 30 most relevant per training window,
     change the residual models? (Ridge already shrinks correlated inputs; this checks it.)
Walk-forward as before. Outputs: data/processed/ensemble_line/{roi_by_threshold, open_line_scores,
open_line_by_threshold, pruned_scores}.csv, ensemble_line_open_summary.json, reports/figures/ensemble_line_open.png.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmrisk import DATA_PROCESSED, DATA_RAW, FIGURES
from pmrisk.nfl import nfelo_game_id

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
OUT = DATA_PROCESSED / "ensemble_line"
t0 = time.time()
WIN = 100 / 110                                              # profit per dollar risked on a winning bet at -110
BREAK_EVEN = 110 / 210                                       # 52.38% cover rate

# ---- data (as in ensemble_line.py) ----------------------------------------------------------------------------------
g = pd.read_parquet(DATA_PROCESSED / "features" / "games_features.parquet")
g = g[g.home_score.notna() & (g.season >= 2000)].reset_index(drop=True)
n = pd.read_csv(DATA_RAW / "external" / "nfelo_games.csv", index_col=0)
n["game_id"] = n.game_id.map(nfelo_game_id)
ratio = (-n.nfelo_home_line_open / n.nfelo_dif_open).replace([np.inf, -np.inf], np.nan).median()
n["nfelo"] = n.nfelo_dif_base * ratio
n["open_line"] = -n.home_line_open
g = g.merge(n[["game_id", "nfelo", "open_line"]], on="game_id", how="left")
EXCLUDE = {"home_score", "away_score", "margin", "total_pts", "home_win", "season", "week", "home_elo", "away_elo"}
MARKET = {"spread_line", "total_line", "home_moneyline", "away_moneyline", "home_spread_odds", "away_spread_odds", "over_odds",
          "under_odds", "market_p_home", "market_overround", "open_line", "nfelo"}
FEATS = [c for c in g.columns if pd.api.types.is_numeric_dtype(g[c]) and c not in EXCLUDE and c not in MARKET]
g["elo_minus_line"] = g.elo_spread - g.spread_line
g["elo_minus_open"] = g.elo_spread - g.open_line
g["nfelo_minus_open"] = g.nfelo - g.open_line
g["week_id"] = g.season.astype(str) + "_" + g.week.astype(str).str.zfill(2)
TEST = list(range(2010, 2026))


def ridge():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), RidgeCV(alphas=np.logspace(1, 6, 26)))


def gbm():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=60, l2_regularization=2.0, early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, random_state=0))


def cluster_se(d, groups):
    m = pd.DataFrame({"d": d, "g": groups}).groupby("g").d.agg(["sum", "size"])
    if len(m) < 2:
        return float("nan")
    u = m["sum"] - d.mean() * m["size"]
    return float(np.sqrt((u ** 2).sum()) / len(d) * np.sqrt(len(m) / (len(m) - 1)))


def bets(d, model, line):
    """Flat $1 bets at -110 on the model's side of `line`; pushes and ties skipped. Returns per-bet profit and week ids."""
    d = d[(d.margin != d[line]) & (d[model] != d[line])]
    won = np.sign(d[model] - d[line]) == np.sign(d.margin - d[line])
    return pd.Series(np.where(won, WIN, -1.0), index=d.index), d.week_id, won.astype(float)


def roi_rows(d, model, line, thresholds=(0, 0.5, 1, 2, 3), label=None):
    rows = []
    for thr in thresholds:
        sub = d[(d[model] - d[line]).abs() > thr]
        if len(sub) < 30:
            continue
        pnl, wk, won = bets(sub, model, line)
        if len(pnl) < 30:
            continue
        rows.append({"model": label or model, "against": line, "threshold": thr, "bets": int(len(pnl)), "share_of_games": round(len(pnl) / len(d), 3),
                     "cover_pct": round(100 * float(won.mean()), 2), "cover_se_pct": round(100 * cluster_se(won, wk), 2),
                     "roi_pct": round(100 * float(pnl.mean()), 2), "roi_se_pct": round(100 * cluster_se(pnl, wk), 2),
                     "profit_per_100_bets": round(100 * float(pnl.mean()), 1)})
    return rows


# ---- 1. money: the closing-line models of the main run ---------------------------------------------------------------
pred = pd.read_csv(OUT / "margin_predictions.csv")
pred["week_id"] = pred.season.astype(str) + "_" + pred.week.astype(str).str.zfill(2)
close_models = [c for c in pred.columns if c.startswith("residual") or c.startswith("line +") or c == "elo"]
roi = []
for m in close_models:
    roi += roi_rows(pred.dropna(subset=[m]), m, "spread_line")
roi_tab = pd.DataFrame(roi)
roi_tab.to_csv(OUT / "roi_by_threshold.csv", index=False)
print("Flat bets at -110 on the model's side of the CLOSING line, 2010/2013-2025:\n",
      roi_tab[["model", "threshold", "bets", "cover_pct", "cover_se_pct", "roi_pct", "roi_se_pct"]].to_string(index=False))


# ---- 2. opening line ------------------------------------------------------------------------------------------------
def fit_residual(cols, learner, tr, te, line, topk=None):
    need = [c for c in cols if c not in FEATS]
    tr = tr.dropna(subset=need + ["margin", line])
    if topk:                                                 # keep the k features most correlated with the residual IN THE TRAINING WINDOW
        r = tr.margin - tr[line]
        corr = tr[cols].corrwith(r).abs().fillna(0).sort_values(ascending=False)
        cols = list(corr.index[:topk])
    m = learner().fit(tr[cols], tr.margin - tr[line])
    return te[line].to_numpy() + m.predict(te[cols]), cols


OPEN_MODELS = {                                               # every one is given the OPENING line; nothing from after the open
    "closing line":                           dict(kind="column", col="spread_line"),
    "residual to open: ridge, Elo + nfelo":   dict(cols=["elo_minus_open", "nfelo_minus_open"], learner=ridge),
    "residual to open: ridge, all features":  dict(cols=FEATS + ["elo_minus_open"], learner=ridge),
    "residual to open: boosting, all features": dict(cols=FEATS + ["elo_minus_open"], learner=gbm),
}
op = g[g.season.between(2013, 2025) & g.open_line.notna()][["game_id", "season", "week", "week_id", "margin", "spread_line", "open_line", "elo_spread", "nfelo"]].copy()
for name, spec in OPEN_MODELS.items():
    col = np.full(len(op), np.nan)
    for t in range(2013, 2026):
        tr, te = g[(g.season < t) & g.open_line.notna()], op[op.season == t]
        if spec.get("kind") == "column":
            yhat = te[spec["col"]].to_numpy()
        else:
            yhat, _ = fit_residual(spec["cols"], spec["learner"], tr, g.loc[te.index], "open_line")
        col[(op.season == t).to_numpy()] = yhat
    op[name] = col
    print(f"{name:<44} done ({time.time()-t0:.0f}s)")
op.to_csv(OUT / "open_line_predictions.csv", index=False)

open_rows, open_thr = [], []
e_open, e_close = (op.open_line - op.margin).abs(), (op.spread_line - op.margin).abs()
open_rows.append({"model": "opening line", "mae": round(float(e_open.mean()), 3), "minus_open": 0.0, "se": 0.0, "minus_close": round(float((e_open - e_close).mean()), 3)})
for name in OPEN_MODELS:
    e = (op[name] - op.margin).abs()
    pnl, wk, won = bets(op, name, "open_line")
    # does the model's disagreement with the open point where the market then moved? slope of (close - open) on (model - open)
    x, y = op[name] - op.open_line, op.spread_line - op.open_line
    slope = float(np.polyfit(x, y, 1)[0]) if x.std() > 1e-9 else np.nan
    open_rows.append({"model": name, "mae": round(float(e.mean()), 3), "minus_open": round(float((e - e_open).mean()), 3), "se": round(cluster_se(e - e_open, op.week_id), 3),
                      "minus_close": round(float((e - e_close).mean()), 3), "cover_at_open_pct": round(100 * float(won.mean()), 2), "cover_se_pct": round(100 * cluster_se(won, wk), 2),
                      "roi_at_open_pct": round(100 * float(pnl.mean()), 2), "roi_se_pct": round(100 * cluster_se(pnl, wk), 2), "bets": int(len(pnl)),
                      "slope_of_market_move_on_disagreement": round(slope, 3), "mean_abs_disagreement": round(float(x.abs().mean()), 3)})
    open_thr += roi_rows(op, name, "open_line")
open_tab, open_thr_tab = pd.DataFrame(open_rows), pd.DataFrame(open_thr)
open_tab.to_csv(OUT / "open_line_scores.csv", index=False); open_thr_tab.to_csv(OUT / "open_line_by_threshold.csv", index=False)
print(f"\nGiven the OPENING line, {len(op)} games 2013-2025 (open from nfelo; mean |close - open| = {(op.spread_line - op.open_line).abs().mean():.2f} pts, moved in {(op.spread_line != op.open_line).mean()*100:.0f}% of games):\n",
      open_tab.to_string(index=False))
print("\nFlat bets at -110 on the model's side of the OPENING line, by disagreement:\n",
      open_thr_tab[["model", "threshold", "bets", "cover_pct", "cover_se_pct", "roi_pct", "roi_se_pct"]].to_string(index=False))

# ---- 3. feature cleaning --------------------------------------------------------------------------------------------
# (a) drop features correlated above 0.9 with one already kept, ordered by relevance on 2000-2009 (before any test season);
# (b) keep the 30 most relevant features per training window; both with ridge and boosting on the residual to the close.
base = g[g.season.between(2000, 2009)]
rel = base[FEATS].corrwith(base.margin - base.spread_line).abs().fillna(0).sort_values(ascending=False)
corr = base[list(rel.index)].corr().abs()
keep = []
for c in rel.index:
    if base[c].std() == 0 or not np.isfinite(base[c].std()):
        continue
    if all(corr.loc[c, k] < 0.9 for k in keep):
        keep.append(c)
print(f"\nDecorrelated set: {len(keep)} of {len(FEATS)} features survive |corr| < 0.9 ({time.time()-t0:.0f}s)")
PRUNED = {
    "residual: ridge, all features":            dict(cols=FEATS + ["elo_minus_line"], learner=ridge),
    "residual: ridge, decorrelated features":   dict(cols=keep + ["elo_minus_line"], learner=ridge),
    "residual: ridge, top-30 per window":       dict(cols=FEATS + ["elo_minus_line"], learner=ridge, topk=30),
    "residual: boosting, all features":         dict(cols=FEATS + ["elo_minus_line"], learner=gbm),
    "residual: boosting, decorrelated features": dict(cols=keep + ["elo_minus_line"], learner=gbm),
    "residual: boosting, top-30 per window":    dict(cols=FEATS + ["elo_minus_line"], learner=gbm, topk=30),
}
pp = g[g.season.between(2010, 2025)][["game_id", "season", "week", "week_id", "margin", "spread_line"]].copy()
chosen = {}
for name, spec in PRUNED.items():
    col = np.full(len(pp), np.nan)
    for t in TEST:
        tr, te = g[g.season < t], g[g.season == t]
        yhat, cols = fit_residual(spec["cols"], spec["learner"], tr, te, "spread_line", topk=spec.get("topk"))
        col[(pp.season == t).to_numpy()] = yhat
        if spec.get("topk") and t == 2025:
            chosen[name] = cols
    pp[name] = col
    print(f"{name:<44} MAE {np.abs(pp[name] - pp.margin).mean():.3f}  ({time.time()-t0:.0f}s)")
e_line = (pp.spread_line - pp.margin).abs()
pr_rows = [{"model": "closing line", "n_features": 0, "mae": round(float(e_line.mean()), 3), "minus_line": 0.0, "se": 0.0}]
for name, spec in PRUNED.items():
    e = (pp[name] - pp.margin).abs(); pnl, wk, won = bets(pp, name, "spread_line")
    nf = spec.get("topk") or len(spec["cols"])
    pr_rows.append({"model": name, "n_features": nf, "mae": round(float(e.mean()), 3), "minus_line": round(float((e - e_line).mean()), 3), "se": round(cluster_se(e - e_line, pp.week_id), 3),
                    "cover_pct": round(100 * float(won.mean()), 2), "roi_pct": round(100 * float(pnl.mean()), 2)})
pr_tab = pd.DataFrame(pr_rows)
pr_tab.to_csv(OUT / "pruned_scores.csv", index=False)
print(f"\nFeature cleaning, residual to the closing line, {len(pp)} games 2010-2025:\n", pr_tab.to_string(index=False))
print("\nTop-30 features chosen for the 2025 window (ridge):", chosen.get("residual: ridge, top-30 per window"))

# ---- summary + figure -------------------------------------------------------------------------------------------------
summary = {"break_even_cover_pct": round(100 * BREAK_EVEN, 2), "roi_by_threshold": roi_tab.to_dict("records"), "open_line": open_tab.to_dict("records"),
           "open_line_by_threshold": open_thr_tab.to_dict("records"), "pruned": pr_tab.to_dict("records"), "n_decorrelated": len(keep),
           "open_games": int(len(op)), "mean_abs_line_move": round(float((op.spread_line - op.open_line).abs().mean()), 3),
           "share_lines_moved": round(float((op.spread_line != op.open_line).mean()), 3), "top30_2025": chosen.get("residual: ridge, top-30 per window")}
json.dump(summary, open(DATA_PROCESSED / "ensemble_line_open_summary.json", "w"), indent=1, default=str)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
ax = axes[0]
show = {"residual: ridge, 3 inputs": "#55A868", "line + nfelo + open line": "#8172B2", "residual: boosting, all features": "#4C72B0", "residual: forest, all features": "#DD8452"}
for name, col in show.items():
    a = roi_tab[roi_tab.model == name]
    if len(a):
        ax.errorbar(a.threshold, a.roi_pct, yerr=1.96 * a.roi_se_pct, marker="o", ms=4, capsize=2, lw=1.2, label=name, color=col)
ax.axhline(0, color="k", lw=0.8); ax.axhline(-4.55, color="#999", lw=0.8, ls="--")
ax.text(0.02, -4.3, "coin flip at -110: -4.5%", fontsize=7, color="#666")
ax.set(xlabel="only bets where the model disagrees with the closing line by more than (points)", ylabel="return per $ staked (%)", title="Betting the model's side at the closing line, 2010-2025", ylim=(-25, 25))
ax.legend(fontsize=7, frameon=False)
ax = axes[1]
show_open = {"closing line": "#DD8452", "residual to open: ridge, Elo + nfelo": "#55A868", "residual to open: ridge, all features": "#8172B2", "residual to open: boosting, all features": "#4C72B0"}
for name, col in show_open.items():
    a = open_thr_tab[open_thr_tab.model == name]
    if len(a):
        ax.errorbar(a.threshold, a.roi_pct, yerr=1.96 * a.roi_se_pct, marker="o", ms=4, capsize=2, lw=1.2, label=name, color=col)
ax.axhline(0, color="k", lw=0.8); ax.axhline(-4.55, color="#999", lw=0.8, ls="--")
ax.set(xlabel="only bets where the model disagrees with the opening line by more than (points)", ylabel="return per $ staked (%)", title="Betting the model's side at the opening line, 2013-2025", ylim=(-25, 30))
ax.legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(FIGURES / "ensemble_line_open.png"); plt.close(fig)
print(f"\ndone in {time.time()-t0:.0f}s")
