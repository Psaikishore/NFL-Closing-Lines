"""Can a model that USES the closing line beat the closing line?

Professor Shasha's question for the 11 November report: combine the line, Elo and the feature table in an ensemble
and see whether it does better than the line. Every model here is given the closing spread as an input and is asked
to improve on it; the honest form of that is a model of the residual (margin minus spread) on the features, so that a
model with nothing to add predicts a residual of zero and returns the line unchanged.

Walk-forward by season: train on 2000..t-1, test on t, t = 2010..2025 (2013..2025 where nfelo or our own out-of-
sample forecasts are inputs, since those start in 2009/2010). Scored on
  - margin: MAE against the line, paired differences with week- and season-clustered standard errors;
  - against the spread: the share of games where the model's side of the line covered, by size of disagreement;
  - "how real is the disagreement": realised residual regressed on predicted residual (slope 1 = fully real, 0 = noise);
  - win probability: Brier / log loss of the de-vigged moneyline against the model, and the favourites bucket;
  - totals: the same residual models on total_pts minus total_line;
  - 2026: the models trained on 2000-2025 applied to the completed 2026 games.
Outputs: data/processed/ensemble_line_*.{csv,json}, reports/figures/ensemble_line_*.png.
Flags: --quick skips the random forest.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmrisk import DATA_PROCESSED, DATA_RAW, FIGURES
from pmrisk.nfl import nfelo_game_id

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
QUICK = "--quick" in sys.argv
OUT = DATA_PROCESSED / "ensemble_line"
OUT.mkdir(exist_ok=True)
t0 = time.time()

# ---- data ----------------------------------------------------------------------------------------------------------
g = pd.read_parquet(DATA_PROCESSED / "features" / "games_features.parquet")
g = g[g.home_score.notna() & (g.season >= 2000)].reset_index(drop=True)
n = pd.read_csv(DATA_RAW / "external" / "nfelo_games.csv", index_col=0)
n["game_id"] = n.game_id.map(nfelo_game_id)
ratio = (-n.nfelo_home_line_open / n.nfelo_dif_open).replace([np.inf, -np.inf], np.nan).median()
n["nfelo"] = n.nfelo_dif_base * ratio                      # nfelo's own rating difference, in points, before market regression
n["open_line"] = -n.home_line_open                         # sportsbook opening spread, home-margin convention
n["open_total"] = n.total_line_open
g = g.merge(n[["game_id", "nfelo", "open_line", "open_total", "home_538_qb_adj", "away_538_qb_adj"]], on="game_id", how="left")
P0 = pd.read_csv(DATA_PROCESSED / "model_rf_predictions.csv")[["game_id", "rf_margin", "ridge_margin", "rf_total", "ridge_total"]]
g = g.merge(P0, on="game_id", how="left")                  # our own walk-forward out-of-sample forecasts, 2010+

EXCLUDE = {"home_score", "away_score", "margin", "total_pts", "home_win", "season", "week", "home_elo", "away_elo"}
MARKET = {"spread_line", "total_line", "home_moneyline", "away_moneyline", "home_spread_odds", "away_spread_odds", "over_odds",
          "under_odds", "market_p_home", "market_overround", "open_line", "open_total", "nfelo", "rf_margin", "ridge_margin",
          "rf_total", "ridge_total", "home_538_qb_adj", "away_538_qb_adj"}
FEATS = [c for c in g.columns if pd.api.types.is_numeric_dtype(g[c]) and c not in EXCLUDE and c not in MARKET]
g["elo_minus_line"] = g.elo_spread - g.spread_line
g["nfelo_minus_line"] = g.nfelo - g.spread_line
g["line_move"] = g.spread_line - g.open_line                # how the market moved from open to close
g["rf_minus_line"] = g.rf_margin - g.spread_line
g["total_move"] = g.total_line - g.open_total
g["rf_total_minus_line"] = g.rf_total - g.total_line
g["week_id"] = g.season.astype(str) + "_" + g.week.astype(str).str.zfill(2)
print(f"{len(g)} games 2000-2026, {len(FEATS)} non-market features; nfelo on {g.nfelo.notna().sum()}, open line on {g.open_line.notna().sum()}")


# ---- learners -------------------------------------------------------------------------------------------------------
def ridge():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), RidgeCV(alphas=np.logspace(1, 6, 26)))


def gbm():  # imputed first: the histogram binner fails on a column that is all-NaN in a training window
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=60, l2_regularization=2.0, early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, random_state=0))


def forest():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         RandomForestRegressor(n_estimators=300, min_samples_leaf=40, max_features=0.3, n_jobs=-1, random_state=0))


def ols():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), LinearRegression())


# Each model: name, how it predicts the margin, first test season.
#   "residual" models learn margin - line from the columns and add the line back; "level" models regress the margin on
#   the forecasts directly (a stack).
SMALL = ["elo_minus_line", "line_move", "nfelo_minus_line"]
MODELS = {
    "line":                     dict(kind="line"),
    "elo":                      dict(kind="column", col="elo_spread"),
    "line + Elo":               dict(kind="level", cols=["spread_line", "elo_spread"], learner=ols, start=2010),
    "line + nfelo + open line": dict(kind="level", cols=["spread_line", "nfelo", "open_line"], learner=ols, start=2013),
    "line + our forest":        dict(kind="level", cols=["spread_line", "rf_margin"], learner=ols, start=2013),
    "residual: ridge, 3 inputs": dict(kind="residual", cols=SMALL, learner=ridge, start=2013),
    "residual: ridge, all features": dict(kind="residual", cols=FEATS + ["elo_minus_line"], learner=ridge, start=2010),
    "residual: boosting, all features": dict(kind="residual", cols=FEATS + ["elo_minus_line"], learner=gbm, start=2010),
    "residual: forest, all features": dict(kind="residual", cols=FEATS + ["elo_minus_line"], learner=forest, start=2010),
    "residual: boosting, everything": dict(kind="residual", cols=FEATS + SMALL + ["rf_minus_line"], learner=gbm, start=2013),
}
if QUICK:
    MODELS.pop("residual: forest, all features")
TEST = list(range(2010, 2026))


def fit_predict(spec, tr, te, target="margin", line="spread_line"):
    if spec["kind"] == "line":
        return te[line].to_numpy(), None
    if spec["kind"] == "column":
        return te[spec["col"]].to_numpy(), None
    cols = spec["cols"]
    if spec["kind"] == "level":
        tr = tr.dropna(subset=cols + [target]); mask = te[cols].notna().all(axis=1)
        m = spec["learner"]().fit(tr[cols], tr[target])
        out = np.full(len(te), np.nan); out[mask.to_numpy()] = m.predict(te.loc[mask, cols]); return out, m
    need = [c for c in cols if c not in FEATS]          # feature-table columns are imputed; derived inputs must exist
    tr = tr.dropna(subset=need + [target, line])
    m = spec["learner"]().fit(tr[cols], tr[target] - tr[line])
    return te[line].to_numpy() + m.predict(te[cols]), m


# ---- margin: walk-forward -------------------------------------------------------------------------------------------
pred = g[g.season.between(2010, 2025)][["game_id", "season", "week", "week_id", "home_team", "away_team", "margin", "total_pts", "home_win",
                                         "spread_line", "total_line", "market_p_home", "elo_spread", "nfelo", "open_line", "rf_margin"]].copy()
models_fitted = {}
for name, spec in MODELS.items():
    col = np.full(len(pred), np.nan)
    for t in TEST:
        if t < spec.get("start", 2010):
            continue
        tr, te = g[g.season < t], g[g.season == t]
        if any(c.startswith("rf_") for c in spec.get("cols", [])):
            tr = tr[tr.season >= 2010]               # our forecasts are out-of-sample only from 2010
        yhat, m = fit_predict(spec, tr, te)
        col[pred.season.to_numpy() == t] = yhat
        models_fitted[(name, t)] = m
    pred[name] = col
    done = pred[name].notna()
    print(f"{name:<36} MAE {np.abs(pred.loc[done, name] - pred.loc[done, 'margin']).mean():.3f} on {done.sum()} games  ({time.time()-t0:.0f}s)")
pred.to_csv(OUT / "margin_predictions.csv", index=False)


# ---- scoring helpers ------------------------------------------------------------------------------------------------
def cluster_se(d, groups):
    m = pd.DataFrame({"d": d, "g": groups}).groupby("g").d.agg(["sum", "size"])
    u = m["sum"] - d.mean() * m["size"]
    if len(m) < 2:
        return float("nan")
    return float(np.sqrt((u ** 2).sum()) / len(d) * np.sqrt(len(m) / (len(m) - 1)))


def score_margin(d, name, line="line"):
    e, el = (d[name] - d.margin).abs(), (d[line] - d.margin).abs()
    diff = e - el
    per = diff.groupby(d.season).mean()
    nopush = d[d.margin != d[line]]
    side = np.sign(nopush[name] - nopush[line])
    covered = np.sign(nopush.margin - nopush[line])
    pick = side != 0
    ats = (side[pick] == covered[pick]).astype(float)
    return {"model": name, "n": int(len(d)), "seasons": f"{d.season.min()}-{d.season.max()}", "mae": round(float(e.mean()), 3),
            "mae_line": round(float(el.mean()), 3), "diff": round(float(diff.mean()), 3),
            "se_week": round(cluster_se(diff, d.week_id), 3), "se_season": round(cluster_se(diff, d.season), 3),
            "seasons_better": int((per < 0).sum()), "n_seasons": int(len(per)),
            "ats_picks": int(pick.sum()), "ats_cover_pct": round(100 * float(ats.mean()), 2) if pick.sum() else np.nan,
            "ats_se_pct": round(100 * cluster_se(ats, nopush.loc[pick, "week_id"]), 2) if pick.sum() > 50 else np.nan,
            "mean_abs_disagreement": round(float((d[name] - d[line]).abs().mean()), 3)}


rows = []
for name in MODELS:
    d = pred.dropna(subset=[name, "line"])
    rows.append(score_margin(d, name))
margin_tab = pd.DataFrame(rows)
# the same models on the common 2013-2025 sample where every input exists
common = pred.dropna(subset=[c for c in MODELS])
common_tab = pd.DataFrame([score_margin(common, name) for name in MODELS])
margin_tab.to_csv(OUT / "margin_scores.csv", index=False); common_tab.to_csv(OUT / "margin_scores_common.csv", index=False)
print("\nMargin, each model on every season it covers:\n", margin_tab[["model", "n", "seasons", "mae", "mae_line", "diff", "se_week", "seasons_better", "n_seasons", "ats_cover_pct", "ats_se_pct", "mean_abs_disagreement"]].to_string(index=False))
print("\nMargin, common sample:\n", common_tab[["model", "n", "mae", "diff", "se_week", "ats_cover_pct", "ats_se_pct"]].to_string(index=False))

# ---- how real is the disagreement? ---------------------------------------------------------------------------------
# realised residual (margin - line) on predicted residual (model - line): slope 1 means the model's deviations from the
# line are fully real, 0 means they are noise. Also the ATS cover rate when the disagreement exceeds a threshold.
real_rows, ats_rows = [], []
for name in MODELS:
    if name in ("line",):
        continue
    d = pred.dropna(subset=[name]).copy()
    x, y = d[name] - d.spread_line, d.margin - d.spread_line
    if x.abs().max() < 1e-9:
        continue
    slope = float(np.polyfit(x, y, 1)[0]); r = float(np.corrcoef(x, y)[0, 1])
    real_rows.append({"model": name, "slope": round(slope, 3), "corr": round(r, 4), "sd_pred_residual": round(float(x.std()), 3), "n": len(d)})
    nopush = d[d.margin != d.spread_line]
    for thr in [0, 0.5, 1, 2, 3]:
        sub = nopush[(nopush[name] - nopush.spread_line).abs() > thr]
        if len(sub) < 30:
            continue
        hit = (np.sign(sub[name] - sub.spread_line) == np.sign(sub.margin - sub.spread_line)).astype(float)
        ats_rows.append({"model": name, "threshold": thr, "n": len(sub), "share_of_games": round(len(sub) / len(nopush), 3),
                         "cover_pct": round(100 * float(hit.mean()), 2), "se_pct": round(100 * cluster_se(hit, sub.week_id), 2)})
real_tab, ats_tab = pd.DataFrame(real_rows), pd.DataFrame(ats_rows)
real_tab.to_csv(OUT / "disagreement_slope.csv", index=False); ats_tab.to_csv(OUT / "ats_by_threshold.csv", index=False)
print("\nSlope of realised on predicted residual:\n", real_tab.to_string(index=False))
print("\nATS by disagreement threshold:\n", ats_tab.to_string(index=False))

# ---- win probability -------------------------------------------------------------------------------------------------
# Normal approximation on each margin forecast, sigma fitted on the training residuals; the de-vigged moneyline as the
# market benchmark; and a logistic blend fitted walk-forward on earlier seasons' out-of-sample forecasts.
def brier(p, y): return float(((p - y) ** 2).mean())
def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6); return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


wp = pred.dropna(subset=["market_p_home"]).copy()
best = "residual: ridge, 3 inputs"            # the best margin model above; the blend uses its disagreement with the line
boost = "residual: boosting, all features"
for name in ["line", best, boost, "residual: ridge, all features"]:
    p = np.full(len(wp), np.nan)
    for t in TEST:
        tr = pred[(pred.season < t) & pred[name].notna()]
        if len(tr) < 200:
            continue
        s = float((tr.margin - tr[name]).std())
        m = wp.season == t
        p[m.to_numpy()] = norm.cdf(wp.loc[m, name] / s)
    wp[f"p_{name}"] = p
# logistic blend: logit(p) ~ logit(market) + (model - line), fitted on earlier out-of-sample seasons
p = np.full(len(wp), np.nan)
BLEND_START = 2016                                 # the ridge model's out-of-sample forecasts start in 2013
for t in range(BLEND_START, 2026):
    tr = wp[(wp.season < t) & wp[best].notna()]
    te_m = (wp.season == t) & wp[best].notna()
    X = lambda d: np.column_stack([np.log(d.market_p_home / (1 - d.market_p_home)), d[best] - d.spread_line])
    lr = LogisticRegression(C=10.0).fit(X(tr), tr.home_win.astype(int))
    p[te_m.to_numpy()] = lr.predict_proba(X(wp[te_m]))[:, 1]
wp["p_blend"] = p
wp.to_csv(OUT / "win_probabilities.csv", index=False)
wp13 = wp[wp.season >= BLEND_START].dropna(subset=[f"p_{best}", "p_blend"])
y = wp13.home_win.astype(float).to_numpy()
wp_tab = pd.DataFrame([{"source": lab, "brier": round(brier(wp13[c].to_numpy(), y), 4), "logloss": round(logloss(wp13[c].to_numpy(), y), 4),
                        "winner_pct": round(100 * float(((wp13[c] > 0.5) == (y > 0.5)).mean()), 2)}
                       for lab, c in [("de-vigged moneyline", "market_p_home"), ("normal on the line", "p_line"),
                                      (f"normal on {best}", f"p_{best}"), (f"normal on {boost}", f"p_{boost}"),
                                      ("normal on residual ridge, all features", "p_residual: ridge, all features"),
                                      (f"logistic blend: moneyline + {best}", "p_blend")]])
wp_tab["n"] = len(wp13)
# paired Brier differences vs the moneyline, week-clustered
for i, c in enumerate(["market_p_home", "p_line", f"p_{best}", f"p_{boost}", "p_residual: ridge, all features", "p_blend"]):
    dd = (wp13[c] - y) ** 2 - (wp13.market_p_home - y) ** 2
    wp_tab.loc[i, "brier_diff_vs_moneyline"] = round(float(dd.mean()), 5); wp_tab.loc[i, "se_week"] = round(cluster_se(dd, wp13.week_id), 5)
wp_tab.to_csv(OUT / "win_probability_scores.csv", index=False)
print(f"\nWin probability {BLEND_START}-2025:\n", wp_tab.to_string(index=False))
# favourites: priced vs won, by bucket, market vs blend
fav = wp13.copy()
fav["p_fav_mkt"] = np.where(fav.market_p_home >= 0.5, fav.market_p_home, 1 - fav.market_p_home)
fav["p_fav_blend"] = np.where(fav.market_p_home >= 0.5, fav.p_blend, 1 - fav.p_blend)
fav["fav_won"] = np.where(fav.market_p_home >= 0.5, fav.home_win, 1 - fav.home_win)
fav["bucket"] = pd.cut(fav.p_fav_mkt, [0.5, 0.6, 0.7, 0.8, 1.0], right=False)
fav_tab = fav.groupby("bucket", observed=True).agg(n=("fav_won", "size"), priced=("p_fav_mkt", "mean"), blend=("p_fav_blend", "mean"), won=("fav_won", "mean")).round(3).reset_index()
fav_tab["bucket"] = fav_tab.bucket.astype(str)
fav_tab.to_csv(OUT / "favourites_by_bucket.csv", index=False)
print("\nFavourites by market bucket:\n", fav_tab.to_string(index=False))

# ---- totals --------------------------------------------------------------------------------------------------------
TOT_MODELS = {
    "total line": dict(kind="line"),
    "residual: ridge, all features": dict(kind="residual", cols=FEATS, learner=ridge, start=2010),
    "residual: boosting, all features": dict(kind="residual", cols=FEATS, learner=gbm, start=2010),
    "residual: boosting + our forest": dict(kind="residual", cols=FEATS + ["rf_total_minus_line"], learner=gbm, start=2013),
}
tp = pred[["game_id", "season", "week", "week_id", "total_pts", "total_line"]].copy()
for name, spec in TOT_MODELS.items():
    col = np.full(len(tp), np.nan)
    for t in TEST:
        if t < spec.get("start", 2010):
            continue
        tr, te = g[g.season < t], g[g.season == t]
        if any(c.startswith("rf_") for c in spec.get("cols", [])):
            tr = tr[tr.season >= 2010]
        yhat, _ = fit_predict(spec, tr, te, target="total_pts", line="total_line")
        col[tp.season.to_numpy() == t] = yhat
    tp[name] = col
tp["line"] = tp.total_line; tp["margin"] = tp.total_pts          # reuse the scorer with renamed columns
tot_tab = pd.DataFrame([score_margin(tp.dropna(subset=[name]), name) for name in TOT_MODELS])
tot_tab.to_csv(OUT / "total_scores.csv", index=False); tp.drop(columns=["line", "margin"]).to_csv(OUT / "total_predictions.csv", index=False)
print("\nTotals:\n", tot_tab[["model", "n", "seasons", "mae", "mae_line", "diff", "se_week", "seasons_better", "n_seasons", "ats_cover_pct", "ats_se_pct"]].to_string(index=False))

# ---- 2026 ------------------------------------------------------------------------------------------------------------
tr, te = g[g.season <= 2025], g[g.season == 2026]
live = te[["game_id", "week", "margin", "spread_line", "total_pts", "total_line", "market_p_home", "home_win"]].copy()
live_rows = []
for name in ["line + nfelo + open line", "residual: ridge, 3 inputs", "residual: ridge, all features", "residual: boosting, all features"] + ([] if QUICK else ["residual: forest, all features"]):
    yhat, _ = fit_predict(MODELS[name], tr[tr.season >= 2010] if "rf_" in str(MODELS[name].get("cols", "")) else tr, te)
    live[name] = yhat
    d = live.rename(columns={"spread_line": "line"}).assign(season=2026, week_id="2026_" + live.week.astype(str))
    live_rows.append(score_margin(d, name))
live_tab = pd.DataFrame(live_rows)
live.to_csv(OUT / "predictions_2026.csv", index=False); live_tab.to_csv(OUT / "scores_2026.csv", index=False)
print(f"\n2026, {len(live)} completed games (to week {int(live.week.max())}):\n", live_tab[["model", "n", "mae", "mae_line", "diff", "ats_cover_pct", "ats_picks"]].to_string(index=False))

# ---- summary json ----------------------------------------------------------------------------------------------------
summary = {"n_features": len(FEATS), "nfelo_points_per_rating_point": round(float(ratio), 4),
           "margin": margin_tab.to_dict("records"), "margin_common": common_tab.to_dict("records"),
           "disagreement_slope": real_tab.to_dict("records"), "ats_by_threshold": ats_tab.to_dict("records"),
           "win_probability": wp_tab.to_dict("records"), "favourites": fav_tab.to_dict("records"),
           "totals": tot_tab.to_dict("records"), "live_2026": live_tab.to_dict("records"), "live_2026_games": int(len(live))}
json.dump(summary, open(DATA_PROCESSED / "ensemble_line_summary.json", "w"), indent=1, default=str)

# ---- figures ---------------------------------------------------------------------------------------------------------
# 1. MAE minus the line's MAE by season for the main models
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
show = ["line + Elo", "residual: ridge, all features", "residual: boosting, all features"] + ([] if QUICK else ["residual: forest, all features"])
colors = {"line + Elo": "#8172B2", "residual: ridge, all features": "#55A868", "residual: boosting, all features": "#4C72B0", "residual: forest, all features": "#DD8452"}
for name in show:
    d = pred.dropna(subset=[name])
    per = ((d[name] - d.margin).abs() - (d.line - d.margin).abs()).groupby(d.season).mean()
    ax.plot(per.index, per.values, marker="o", ms=3, lw=1.2, label=name, color=colors[name])
ax.axhline(0, color="k", lw=0.8); ax.set(xlabel="test season", ylabel="MAE minus the line's MAE (points)", title="Margin error relative to the closing line, by season")
ax.legend(fontsize=7, frameon=False)
# 2. binned realised residual against predicted residual for the boosting model
ax = axes[1]
lim = 0
for name, col, lab in [(boost, "#4C72B0", "boosting, all features"), (best, "#55A868", "ridge on Elo, nfelo, line move")]:
    d = pred.dropna(subset=[name]); x, y_ = d[name] - d.spread_line, d.margin - d.spread_line
    bins = np.quantile(x, np.linspace(0, 1, 11)); b = pd.cut(x, bins, include_lowest=True, duplicates="drop")
    grp = pd.DataFrame({"x": x, "y": y_}).groupby(b, observed=True).agg(x=("x", "mean"), y=("y", "mean"), se=("y", lambda v: v.std() / np.sqrt(len(v))))
    sl = real_tab.set_index("model").loc[name, "slope"]
    ax.errorbar(grp.x, grp.y, yerr=1.96 * grp.se, fmt="o", color=col, ms=4, capsize=2, label=f"{lab}: slope {sl:.2f}")
    lim = max(lim, abs(x.min()), abs(x.max()))
    ax.plot([-lim, lim], [-lim * sl, lim * sl], color=col, lw=1, alpha=0.7)
ax.plot([-lim, lim], [-lim, lim], color="#999", lw=0.8, ls="--", label="slope 1: disagreement fully real")
ax.axhline(0, color="k", lw=0.6)
ax.set(xlabel="model minus line (points)", ylabel="actual margin minus line (points), decile means", title="When a model disagrees with the line, is it right?")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(FIGURES / "ensemble_line.png"); plt.close(fig)

# 3. ATS cover rate by disagreement threshold + win-probability reliability
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
show_ats = ["line + nfelo + open line", "residual: ridge, 3 inputs", "residual: boosting, all features"] + ([] if QUICK else ["residual: forest, all features"])
colors.update({"line + nfelo + open line": "#8172B2", "residual: ridge, 3 inputs": "#55A868"})
for name in show_ats:
    a = ats_tab[ats_tab.model == name]
    if len(a):
        ax.errorbar(a.threshold, a.cover_pct, yerr=1.96 * a.se_pct, marker="o", ms=4, capsize=2, lw=1.2, label=name, color=colors[name])
ax.axhline(50, color="k", lw=0.8); ax.axhline(52.4, color="#999", lw=0.8, ls="--")
ax.text(0.02, 52.6, "break-even at -110", fontsize=7, color="#666")
ax.set(xlabel="only games where the model disagrees with the line by more than (points)", ylabel="share of picks that covered (%)", title="Against the spread, 2010-2025", ylim=(40, 65))
ax.legend(fontsize=7, frameon=False)
ax = axes[1]
for lab, c, col in [("de-vigged moneyline", "market_p_home", "#DD8452"), ("logistic blend", "p_blend", "#4C72B0"), ("normal on boosting", f"p_{boost}", "#55A868")]:
    bb = pd.cut(wp13[c], np.linspace(0, 1, 11), include_lowest=True)
    r = wp13.groupby(bb, observed=True).agg(p=(c, "mean"), y=("home_win", "mean"), n=("home_win", "size"))
    r = r[r.n >= 20]
    ax.plot(r.p, r.y, marker="o", ms=3, lw=1, label=lab, color=col)
ax.plot([0, 1], [0, 1], color="#999", lw=0.8); ax.set(xlabel="stated home win probability", ylabel="share of home wins", title=f"Win-probability reliability, {BLEND_START}-2025")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(FIGURES / "ensemble_line_ats.png"); plt.close(fig)
print(f"\ndone in {time.time()-t0:.0f}s")
