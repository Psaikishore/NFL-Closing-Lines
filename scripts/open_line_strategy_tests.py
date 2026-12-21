"""The opening-line strategy by disagreement threshold: profit per bet, total profit, Sharpe ratio, and a p-value
against random bets on the same games (Shasha's feedback of 25 November).

Strategy (rule A): walk-forward ridge on (Elo - open, nfelo - open) predicts margin - open; bet the model's side of the
OPENING spread whenever |model - open| > threshold, flat one unit. Thresholds 0, 1, 2, 3, 6 points.
Costs: -110 (win +0.909, lose -1). No-cost version: even money (win +1, lose -1).
Sharpe (annualised, risk-free rate 0): mean / sd of the per-bet P&L times sqrt(bets per season), bets per season = bets / 13.
Cross-check: mean / sd of the 13 season profits, which assumes nothing about independence but has se ~0.3.
p-values: (1) paired permutation test vs random bets. On exactly the games the strategy bet, assign each side by a coin flip, score at the
same price, repeat 20,000 times; p = share of random bettors whose total profit >= the strategy's. Non-parametric,
paired by game, and the random bettor pays the same costs. (2) Exact binomial test of the cover rate against break-even
(52.38% at -110, 50% with no costs): does the rule make money, not just beat a coin flip. A sign test vs 50% is also kept.
Inputs: data/processed/ensemble_line/open_line_predictions.csv (2013-2025); 2026 from open_line_record_2026.csv.
Outputs: data/processed/open_line_strategy_thresholds.csv, open_line_strategy_tests.json,
reports/figures/open_line_strategy_thresholds.png.
"""

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmrisk import DATA_PROCESSED, FIGURES

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
MODEL = "residual to open: ridge, Elo + nfelo"
THRESHOLDS = [0, 1, 2, 3, 6]
N_SEASONS = 13                                                          # 2013-2025
N_PERM, SEED = 20_000, 0
PRICES = {"at -110": (100 / 110, -1.0), "no costs": (1.0, -1.0)}

p = pd.read_csv(DATA_PROCESSED / "ensemble_line" / "open_line_predictions.csv")
p = p.dropna(subset=[MODEL, "open_line", "margin"]).copy()
p["disagree"] = p[MODEL] - p.open_line
p["side"] = np.sign(p.disagree)
res = p.margin - p.open_line
p["covered"] = np.where((res == 0) | (p.side == 0), np.nan, (np.sign(res) == p.side).astype(float))
p = p[p.covered.notna()].copy()
print(f"2013-2025: {len(p)} decided bets (pushes and zero-disagreement games dropped)")

rng = np.random.default_rng(SEED)


def evaluate(d, win, lose, label):
    """Record for one threshold at one price. d: bets with 'covered', 'season', 'week_id'."""
    pnl = np.where(d.covered == 1, win, lose)
    n = len(pnl)
    season_pnl = pd.Series(pnl, index=d.season.values).groupby(level=0).sum()
    # paired permutation: coin-flip sides on the same games; a random side covers with prob 1/2 per game (ignoring pushes)
    flips = rng.random((N_PERM, n)) < 0.5
    rand_total = np.where(flips, win, lose).sum(axis=1)
    p_perm = float((rand_total >= pnl.sum()).mean())
    k = int(d.covered.sum())
    p_sign = binomtest(k, n, 0.5, alternative="greater").pvalue
    be = -lose / (win - lose)                                   # break-even cover rate: 52.38% at -110, 50% with no costs
    p_be = binomtest(k, n, be, alternative="greater").pvalue    # does it beat break-even, i.e. make money?
    return {"price": label, "bets": n, "cover_pct": round(100 * k / n, 1),
            "profit_per_bet": round(100 * pnl.mean(), 2), "profit_per_bet_se": round(100 * pnl.std(ddof=1) / np.sqrt(n), 2),
            "total_profit": round(pnl.sum(), 1),
            "sharpe_per_bet": round(pnl.mean() / pnl.std(ddof=1), 3),
            "sharpe_annual": round(pnl.mean() / pnl.std(ddof=1) * np.sqrt(n / N_SEASONS), 2),
            "sharpe_per_season": round(season_pnl.mean() / season_pnl.std(ddof=1), 2) if len(season_pnl) > 1 else np.nan,
            "seasons_profitable": int((season_pnl > 0).sum()), "seasons": int(len(season_pnl)),
            "random_mean_total": round(float(rand_total.mean()), 1), "random_sd_total": round(float(rand_total.std()), 1),
            "p_perm_vs_random": p_perm, "p_sign_vs_50pct": round(float(p_sign), 4), "p_vs_breakeven": round(float(p_be), 4)}


rows = []
for t in THRESHOLDS:
    d = p[p.disagree.abs() > t]
    for label, (win, lose) in PRICES.items():
        r = evaluate(d, win, lose, label); r["threshold"] = t; rows.append(r)
tab = pd.DataFrame(rows)[["threshold", "price", "bets", "cover_pct", "profit_per_bet", "profit_per_bet_se", "total_profit",
                          "sharpe_per_bet", "sharpe_annual", "sharpe_per_season", "seasons_profitable", "seasons", "random_mean_total",
                          "random_sd_total", "p_perm_vs_random", "p_sign_vs_50pct", "p_vs_breakeven"]]
tab.to_csv(DATA_PROCESSED / "open_line_strategy_thresholds.csv", index=False)
print("\n", tab.to_string(index=False))

# 2026 so far, same thresholds, at -110
r26 = pd.read_csv(DATA_PROCESSED / "open_line_record_2026.csv")
r26 = r26[r26.A_covered.notna()]
rows26 = []
for t in THRESHOLDS:
    d = r26[r26.A_disagree.abs() > t]
    if len(d):
        pnl = np.where(d.A_covered == 1, 100 / 110, -1.0)
        rows26.append({"threshold": t, "bets": len(d), "cover_pct": round(100 * d.A_covered.mean(), 1), "profit_per_bet": round(100 * pnl.mean(), 1), "total_profit": round(pnl.sum(), 1)})
tab26 = pd.DataFrame(rows26)
print("\n2026 so far at -110:\n", tab26.to_string(index=False))

json.dump({"thresholds": tab.to_dict("records"), "season_2026": tab26.to_dict("records"), "n_perm": N_PERM,
           "note": "p_perm: share of 20,000 coin-flip bettors on the same games, same price, with total profit >= strategy's"},
          open(DATA_PROCESSED / "open_line_strategy_tests.json", "w"), indent=1, default=str)

# ---- figure ----------------------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
x = np.arange(len(THRESHOLDS)); w = 0.38
for i, (label, col) in enumerate([("at -110", "#55A868"), ("no costs", "#4C72B0")]):
    s = tab[tab.price == label]
    axes[0].bar(x + (i - 0.5) * w, s.profit_per_bet, w, yerr=s.profit_per_bet_se, capsize=2, color=col, label=label)
    axes[1].bar(x + (i - 0.5) * w, s.total_profit, w, color=col, label=label)
axes[0].axhline(0, color="k", lw=0.8); axes[0].axhline(-4.55, color="k", lw=0.6, ls=":", label="coin flip at -110")
axes[0].set(xticks=x, xticklabels=[f"> {t}" for t in THRESHOLDS], xlabel="model minus open, points", ylabel="cents per $ staked (± 1 se)", title="Profit per bet")
axes[0].legend(fontsize=7, frameon=False)
axes[1].axhline(0, color="k", lw=0.8)
for xi, t in zip(x, THRESHOLDS):
    n = int(tab[(tab.threshold == t) & (tab.price == "at -110")].bets.iloc[0])
    axes[1].text(xi, 2, f"{n} bets", ha="center", fontsize=6.5, color="#444")
axes[1].set(xticks=x, xticklabels=[f"> {t}" for t in THRESHOLDS], xlabel="model minus open, points", ylabel="units, 2013-2025", title="Total profit")
axes[1].legend(fontsize=7, frameon=False)
ax = axes[2]
p = p.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
pnl110 = np.where(p.covered == 1, 100 / 110, -1.0)
for t, col in zip(THRESHOLDS, ["#55A868", "#8172B2", "#4C72B0", "#DD8452", "#C44E52"]):
    m = (p.disagree.abs() > t).values
    ax.plot(np.arange(1, len(p) + 1), np.where(m, pnl110, 0).cumsum(), lw=1.1, color=col, label=f"> {t} pts ({m.sum()} bets)")
ax.axhline(0, color="k", lw=0.8)
first = p.groupby("season").head(1)
for i in first.index[1:]:
    ax.axvline(i + 0.5, color="#e5e5e5", lw=0.5)
ax.set(xlabel="games in order, 2013-2025", ylabel="cumulative units at -110", title="Profit curves by threshold")
ax.legend(fontsize=6.5, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(FIGURES / "open_line_strategy_thresholds.png"); plt.close(fig)
print("\nwrote data/processed/open_line_strategy_thresholds.csv, open_line_strategy_tests.json, reports/figures/open_line_strategy_thresholds.png")
