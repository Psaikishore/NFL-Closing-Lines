"""Read the Kalshi trade tape whether it is one file or several per-year parts.

The full tape (61 million trades, 2.4 GB) is too large for a git repository, so it is distributed as
per-year parquet parts attached to a GitHub release: data/raw/kalshi_trades_<year>.parquet. The pull script
writes a single data/raw/kalshi_trades.parquet. Either layout works here.
"""

from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from . import DATA_RAW


def trade_files() -> list[Path]:
    single = DATA_RAW / "kalshi_trades.parquet"
    if single.exists():
        return [single]
    parts = sorted(DATA_RAW.glob("kalshi_trades_*.parquet"))
    if not parts:
        raise FileNotFoundError("no Kalshi trade tape: run scripts/tape_parts.py download, or scripts/pull_kalshi.py")
    return parts


def load_trades(asof: str | None = None, tickers=None, columns=None) -> pd.DataFrame:
    """Trades as a DataFrame. asof: keep trades created on or before this date (UTC), e.g. '2026-09-30'."""
    dataset = ds.dataset([str(f) for f in trade_files()], format="parquet")
    filt = None
    if asof is not None:
        filt = ds.field("created_time") <= pd.Timestamp(asof, tz="UTC").to_pydatetime()
    if tickers is not None:
        f2 = ds.field("ticker").isin(list(tickers))
        filt = f2 if filt is None else (filt & f2)
    return dataset.to_table(filter=filt, columns=columns).to_pandas()


def count_by_kind(markets: pd.DataFrame) -> pd.DataFrame:
    """Trades and contracts per market kind, streamed so the whole tape never sits in memory."""
    kind = dict(zip(markets.ticker, markets.kind))
    dataset = ds.dataset([str(f) for f in trade_files()], format="parquet")
    rows = {}
    for batch in dataset.to_batches(columns=["ticker", "contracts", "created_time"], batch_size=2_000_000):
        df = batch.to_pandas()
        df["kind"] = df.ticker.map(kind)
        g = df.groupby("kind", dropna=False).agg(trades=("ticker", "size"), contracts=("contracts", "sum"))
        for k, r in g.iterrows():
            acc = rows.setdefault(k, {"trades": 0, "contracts": 0.0, "first": df.created_time.min(), "last": df.created_time.max()})
            acc["trades"] += int(r.trades); acc["contracts"] += float(r.contracts)
            acc["first"] = min(acc["first"], df.created_time.min()); acc["last"] = max(acc["last"], df.created_time.max())
    out = pd.DataFrame(rows).T
    out["markets"] = markets.groupby("kind").size()
    return out
