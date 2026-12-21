"""How much of the open-to-close move can be predicted at the open, and by what: the identified version of
"model the informed bettors and the market maker".

A Glosten-Milgrom / Kyle market maker who sees informed flow ends the week at a weighted average of the informed
traders' signals. The reduced form is partial adjustment:   close - open = lambda * (signal - open) + noise.
We estimate lambda with our signals (Elo, nfelo, and the ridge forecast that combines them), walk-forward by season,
and ask: (1) how well is the close predicted, against the opener as the naive forecast; (2) does lambda differ by
era, by size of disagreement, and when a key number (3 or 7) lies between the opener and the signal;
(3) what weights does the market put on Elo vs nfelo. Everything from data/processed/ensemble_line/open_line_predictions.csv.
Outputs: data/processed/line_move_partial_adjustment.json, reports/figures/line_move_partial_adjustment.png.
"""

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmrisk import DATA_PROCESSED, FIGURES

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
MODEL = "residual to open: ridge, Elo + nfelo"
p = pd.read_csv(DATA_PROCESSED / "ensemble_line" / "open_line_predictions.csv").dropna(subset=[MODEL, "open_line", "spread_line", "elo_spread", "nfelo"]).copy()
p["move"] = p.spread_line - p.open_line
p["sig"] = p[MODEL] - p.open_line
p["elo_d"] = p.elo_spread - p.open_line
p["nfelo_d"] = p.nfelo - p.open_line
out = {"games": int(len(p)), "moved_pct": round(100 * (p.move != 0).mean(), 1), "mean_abs_move": round(p.move.abs().mean(), 2)}


def crosses_key(a, b):
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    return ((lo < 3) & (hi > 3)) | ((lo < -3) & (hi > -3)) | ((lo < 7) & (hi > 7)) | ((lo < -7) & (hi > -7))


# ---- 1. walk-forward prediction of the close ------------------------------------------------------------------------
rows = []
for s in sorted(p.season.unique()):
    tr, te = p[p.season < s], p[p.season == s]
    if len(tr) < 500:
        continue
    lam = LinearRegression().fit(tr[["sig"]], tr.move)
    lam2 = LinearRegression().fit(tr[["elo_d", "nfelo_d"]], tr.move)
    te = te.assign(pred_lam=te.open_line + lam.predict(te[["sig"]]), pred_lam2=te.open_line + lam2.predict(te[["elo_d", "nfelo_d"]]))
    rows.append(te)
wf = pd.concat(rows)
mae = {"opener (no change)": (wf.open_line - wf.spread_line).abs().mean(),
       "ridge forecast as the close": (wf[MODEL] - wf.spread_line).abs().mean(),
       "open + lambda * (ridge - open)": (wf.pred_lam - wf.spread_line).abs().mean(),
       "open + w_elo*(Elo-open) + w_nfelo*(nfelo-open)": (wf.pred_lam2 - wf.spread_line).abs().mean()}
rmse = {"opener (no change)": np.sqrt(((wf.open_line - wf.spread_line) ** 2).mean()),
        "open + lambda * (ridge - open)": np.sqrt(((wf.pred_lam - wf.spread_line) ** 2).mean()),
        "open + w_elo*(Elo-open) + w_nfelo*(nfelo-open)": np.sqrt(((wf.pred_lam2 - wf.spread_line) ** 2).mean())}
dir_ok = (np.sign(wf.pred_lam - wf.open_line) == np.sign(wf.move))[wf.move != 0].mean()
big = wf[wf.sig.abs() > 2]
out["close_prediction_walk_forward_2014_2025"] = {"games": int(len(wf)), "mae_vs_close": {k: round(v, 3) for k, v in mae.items()},
                                                  "rmse_vs_close": {k: round(v, 3) for k, v in rmse.items()},
                                                  "direction_of_move_correct_pct": round(100 * dir_ok, 1),
                                                  "when_|signal|>2": {"games": int(len(big)), "mae_opener": round((big.open_line - big.spread_line).abs().mean(), 3),
                                                                      "mae_partial_adjustment": round((big.pred_lam - big.spread_line).abs().mean(), 3),
                                                                      "direction_correct_pct": round(100 * (np.sign(big.pred_lam - big.open_line) == np.sign(big.move))[big.move != 0].mean(), 1)}}
print("MAE against the closing line, walk-forward:", json.dumps(out["close_prediction_walk_forward_2014_2025"], indent=1))

# ---- 2. lambda by era, by size of disagreement, by key number ---------------------------------------------------------
def lam_of(d):
    if len(d) < 30:
        return np.nan, np.nan, len(d)
    f = LinearRegression().fit(d[["sig"]], d.move)
    resid = d.move - f.predict(d[["sig"]])
    se = np.sqrt(resid.var(ddof=2) / ((d.sig - d.sig.mean()) ** 2).sum())
    return round(float(f.coef_[0]), 3), round(float(se), 3), int(len(d))


era = {f"{lo}-{hi}": lam_of(p[p.season.between(lo, hi)]) for lo, hi in [(2013, 2016), (2017, 2020), (2021, 2025)]}
size = {}
for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 99)]:
    d = p[(p.sig.abs() > lo) & (p.sig.abs() <= hi)]
    size[f"|signal| in ({lo},{hi}]"] = (*lam_of(d)[:2], int(len(d)), round(float((d.move * np.sign(d.sig)).mean()), 2))
key = p.assign(k=crosses_key(p.open_line, p[MODEL]))
keyr = {"signal crosses 3 or 7": lam_of(key[key.k]), "does not": lam_of(key[~key.k])}
w = LinearRegression().fit(p[["elo_d", "nfelo_d"]], p.move)
out.update({"lambda_by_era": era, "lambda_by_size_of_disagreement": size, "lambda_by_key_number": keyr,
            "market_weights_full_sample": {"w_elo": round(float(w.coef_[0]), 3), "w_nfelo": round(float(w.coef_[1]), 3), "r2": round(float(w.score(p[["elo_d", "nfelo_d"]], p.move)), 3)},
            "r2_move_on_signal": round(float(LinearRegression().fit(p[["sig"]], p.move).score(p[["sig"]], p.move)), 3)})
print("lambda by era:", era); print("by size:", size); print("key numbers:", keyr); print("weights:", out["market_weights_full_sample"], "R2 on signal:", out["r2_move_on_signal"])
json.dump(out, open(DATA_PROCESSED / "line_move_partial_adjustment.json", "w"), indent=1, default=str)

# ---- figure ----------------------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
ax = axes[0]
b = pd.cut(p.sig, np.arange(-6.5, 7, 1))
g = p.groupby(b, observed=True).agg(x=("sig", "mean"), y=("move", "mean"), n=("move", "size"), se=("move", lambda s: s.std() / np.sqrt(len(s))))
ax.errorbar(g.x, g.y, yerr=g.se, fmt="o", ms=3, color="#4C72B0", label="mean move, 1-pt bins (± 1 se)")
xx = np.linspace(-6.5, 6.5, 50); lam_all = LinearRegression().fit(p[["sig"]].values, p.move)
ax.plot(xx, lam_all.predict(xx.reshape(-1, 1)), color="#C44E52", lw=1.2, label=f"slope {lam_all.coef_[0]:.2f}")
ax.plot(xx, xx, color="#999", lw=0.8, ls="--", label="full adjustment (slope 1)")
ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
ax.set(xlabel="model forecast minus opening line (points)", ylabel="closing minus opening line (points)", title="Partial adjustment of the line to the signal")
ax.legend(fontsize=7, frameon=False)
ax = axes[1]
labels = list(size); vals = [size[k][0] for k in labels]; ses = [size[k][1] for k in labels]
ax.bar(range(len(labels)), vals, yerr=ses, capsize=3, color="#55A868")
ax.set_xticks(range(len(labels))); ax.set_xticklabels(["0-1", "1-2", "2-3", "> 3"], fontsize=8)
ax.axhline(1, color="#999", lw=0.8, ls="--")
ax.set(xlabel="|model minus open| (points)", ylabel="slope of move on signal", title="Share of the signal the market absorbs by close")
fig.tight_layout(); fig.savefig(FIGURES / "line_move_partial_adjustment.png"); plt.close(fig)
print("wrote data/processed/line_move_partial_adjustment.json, reports/figures/line_move_partial_adjustment.png")
