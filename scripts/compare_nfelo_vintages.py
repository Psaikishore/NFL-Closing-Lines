"""How much nfelo's back-computed history changed between two downloads of its game file (Section 3.1).

Compares data/raw/external/nfelo_games.csv (20 Oct 2026) with nfelo_games_2026-12-21.csv on the games both
hold, converting rating differences to points of spread with the file's own open-line ratio.
Writes data/processed/nfelo_vintage_comparison.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmrisk import DATA_PROCESSED, DATA_RAW

EXT = DATA_RAW / "external"
old = pd.read_csv(EXT / "nfelo_games.csv", index_col=0)
new = pd.read_csv(EXT / "nfelo_games_2026-12-21.csv", index_col=0)
m = old.merge(new, on="game_id", suffixes=("_o", "_n"))
m["season"] = m.game_id.str[:4].astype(int)
hist = m[m.season <= 2025]
ratio = (-new.nfelo_home_line_open / new.nfelo_dif_open).replace([np.inf, -np.inf], np.nan).median()
d = (hist.nfelo_dif_base_n - hist.nfelo_dif_base_o) * ratio
out = {
    "old_rows": int(len(old)), "new_rows": int(len(new)), "historical_games_compared": int(len(hist)),
    "points_per_rating_point": round(float(ratio), 4),
    "share_of_historical_games_with_changed_rating": round(float((d.abs() > 1e-6).mean()), 3),
    "rating_change_in_spread_points": {"mean_abs": round(float(d.abs().mean()), 3), "median_abs": round(float(d.abs().median()), 3),
                                        "p90_abs": round(float(d.abs().quantile(0.9)), 3), "max_abs": round(float(d.abs().max()), 3)},
    "historical_open_lines_changed": int((hist.home_line_open_o - hist.home_line_open_n).abs().gt(1e-6).sum()),
    "historical_close_lines_changed": int((hist.home_line_close_o - hist.home_line_close_n).abs().gt(1e-6).sum()),
    "2026_close_lines_changed": int((m[m.season == 2026].home_line_close_o - m[m.season == 2026].home_line_close_n).abs().gt(1e-6).sum()),
}
json.dump(out, open(DATA_PROCESSED / "nfelo_vintage_comparison.json", "w"), indent=1)
print(json.dumps(out, indent=1))
