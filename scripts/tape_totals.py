"""Markets, trades and contracts in the Kalshi NFL tape by contract kind (Section 3.3 of the report).

Streams the trade tape, so it runs in constant memory. Writes data/processed/kalshi_tape_totals.csv.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmrisk import DATA_PROCESSED, DATA_RAW
from pmrisk.tape import count_by_kind

markets = pd.read_parquet(DATA_RAW / "kalshi_markets.parquet")
tot = count_by_kind(markets)
tot.loc["all"] = {"trades": tot.trades.sum(), "contracts": tot.contracts.sum(), "first": tot["first"].min(), "last": tot["last"].max(), "markets": tot.markets.sum()}
tot = tot[["markets", "trades", "contracts", "first", "last"]]
tot.to_csv(DATA_PROCESSED / "kalshi_tape_totals.csv")
pd.set_option("display.width", 160)
print(tot)
