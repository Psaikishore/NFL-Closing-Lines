"""Pull Kalshi NFL game-level markets (winner, spread, total) and their full trade history.

Writes data/raw/kalshi_markets.parquet, data/raw/kalshi_events.parquet and data/raw/kalshi_trades.parquet.
Trades are fetched per market and cached in data/raw/kalshi_trades/<ticker>.json. Re-running is incremental:
a market whose cache was written after it closed is complete and is skipped; any other market (new, still
trading, or cached while it was still open) is refreshed by fetching only the trades after the newest cached
one, then merging on trade_id. The parquet is rebuilt by streaming the previous parquet (minus the refreshed
tickers) and the refreshed caches through a pyarrow writer, so memory stays flat however large the tape gets.

Kalshi serves two tiers. The live endpoints (/markets, /markets/trades) only return records newer than a moving
cutoff (GET /historical/cutoff, roughly two months back); older markets and trades move to the free /historical/*
endpoints, which hold every settled market back to 2021. Each series is listed from both tiers (source="api" or
"historical"), and a market's trades are fetched from whichever tier(s) its open/close times straddle. Markets
that neither tier lists but whose trades are cached keep their previous row (listed=False) or, failing that, get a
row reconstructed from the ticker and the trades (source="reconstructed").

Usage:  python scripts/pull_kalshi.py [--full] [--series winner,spread,total]
        --full ignores the cache and refetches every market
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pmrisk import DATA_RAW
from pmrisk.kalshi import GAME_SERIES, KalshiClient

TRADES_DIR = DATA_RAW / "kalshi_trades"
TRADES_PARQUET = DATA_RAW / "kalshi_trades.parquet"
MARKET_FIELDS = [
    "ticker", "event_ticker", "title", "yes_sub_title", "strike_type", "floor_strike", "cap_strike",
    "open_time", "close_time", "expiration_time", "status", "result", "rules_primary", "rules_secondary",
]
TRADE_SCHEMA = pa.schema([
    ("trade_id", pa.large_string()), ("ticker", pa.large_string()), ("created_time", pa.timestamp("us", tz="UTC")),
    ("yes_price", pa.float64()), ("no_price", pa.float64()), ("contracts", pa.float64()),
    ("taker_side", pa.large_string()), ("taker_book_side", pa.large_string()), ("taker_outcome_side", pa.large_string()),
    ("is_block_trade", pa.bool_()),
])
# A cache written this long after the market's close_time is treated as complete.
CLOSE_MARGIN = pd.Timedelta(minutes=30)
CHUNK_ROWS = 2_000_000


def pull_markets(client: KalshiClient, kinds: list[str]) -> pd.DataFrame:
    rows = []
    for kind in kinds:
        series = GAME_SERIES[kind]
        live, hist = client.markets(series), client.historical_markets(series)
        for source, ms in (("api", live), ("historical", hist)):
            for m in ms:
                row = {k: m.get(k) for k in MARKET_FIELDS}
                row.update(series=series, kind=kind, source=source)
                rows.append(row)
        print(f"{series:<12} {len(live):>6} live + {len(hist):>6} historical markets")
    df = pd.DataFrame(rows).drop_duplicates("ticker").assign(listed=True)  # live rows come first and win
    prev_path = DATA_RAW / "kalshi_markets.parquet"
    if prev_path.exists():  # keep rows for markets neither tier returns (and rows of series not pulled this run)
        prev = pd.read_parquet(prev_path)
        prev = prev[~prev.ticker.isin(df.ticker)]
        prev["listed"] = prev.listed & ~prev.kind.isin(kinds)
        if "source" not in prev:
            prev["source"] = "api"
        df = pd.concat([df, prev], ignore_index=True)
    df = pd.concat([df, reconstruct_orphans(df)], ignore_index=True)
    print(f"{int(df.listed.sum())} listed markets ({int((df.source == 'historical').sum())} from the historical tier), "
          f"{int((~df.listed).sum())} no longer listed ({int((df.source == 'reconstructed').sum())} reconstructed)")
    df.to_parquet(prev_path, index=False)

    ev_rows = []
    for kind in kinds:
        series = GAME_SERIES[kind]
        for e in client.events(series):
            ev_rows.append({"event_ticker": e["event_ticker"], "series": series, "kind": kind,
                            "title": e.get("title"), "sub_title": e.get("sub_title")})
    ev = pd.DataFrame(ev_rows)
    ev_path = DATA_RAW / "kalshi_events.parquet"
    if ev_path.exists():
        prev = pd.read_parquet(ev_path)
        ev = pd.concat([ev, prev[~prev.event_ticker.isin(ev.event_ticker)]], ignore_index=True)
    ev.drop_duplicates("event_ticker").to_parquet(ev_path, index=False)
    return df


KIND_OF_SERIES = {v: k for k, v in GAME_SERIES.items()}


def reconstruct_orphans(markets: pd.DataFrame) -> pd.DataFrame:
    """Market rows for cached tickers that are in neither listing nor the previous parquet."""
    cached = {f.stem for f in TRADES_DIR.glob("*.json")} if TRADES_DIR.exists() else set()
    rows = []
    for ticker in sorted(cached - set(markets.ticker)):
        series, tail = ticker.split("-", 1)
        if series not in KIND_OF_SERIES:
            continue
        event_ticker, last = tail.rsplit("-", 1)
        kind = KIND_OF_SERIES[series]
        trades = json.loads((TRADES_DIR / f"{ticker}.json").read_text())
        row = {"ticker": ticker, "event_ticker": f"{series}-{event_ticker}", "series": series, "kind": kind,
               "strike_type": "structured" if kind == "winner" else "greater", "status": "finalized",
               "listed": False, "source": "reconstructed"}
        if kind == "winner":
            row.update(yes_sub_title=last, floor_strike=None)
        else:
            team = last.rstrip("0123456789")
            strike = float(last[len(team):]) - 0.5
            row.update(floor_strike=strike, yes_sub_title=(f"{team} wins by over {strike} points" if kind == "spread"
                                                            else f"Over {strike} points"))
        if trades:
            times = [t["created_time"] for t in trades]
            newest = max(trades, key=lambda t: t["created_time"])
            fmt = lambda ts: pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ")  # same whole-second format as the API
            row.update(open_time=fmt(min(times)), close_time=fmt(newest["created_time"]),
                       expiration_time=fmt(newest["created_time"]),
                       result="yes" if float(newest["yes_price_dollars"]) >= 0.5 else "no")
        else:
            row.update(result=None)
        rows.append(row)
    return pd.DataFrame(rows)


def needs_refresh(ticker: str, close_time, listed: bool, full: bool) -> bool:
    out = TRADES_DIR / f"{ticker}.json"
    if not listed:
        return False  # neither tier knows the market: nothing more to fetch
    if full or not out.exists():
        return True
    close = pd.to_datetime(close_time, utc=True, errors="coerce")
    if pd.isna(close):
        return True  # no close time known: treat as still trading
    cached_at = pd.Timestamp(os.path.getmtime(out), unit="s", tz="UTC")
    return cached_at < close + CLOSE_MARGIN


def fetch_trades(client: KalshiClient, ticker: str, open_time, close_time, cutoff: pd.Timestamp, full: bool) -> tuple[int, int]:
    """Refresh one market's cache from the tier(s) its lifetime straddles. Returns (new trades added, total cached)."""
    out = TRADES_DIR / f"{ticker}.json"
    cached = [] if (full or not out.exists()) else json.loads(out.read_text())
    min_ts = None
    if cached:
        newest = pd.to_datetime(max(t["created_time"] for t in cached), utc=True)
        min_ts = int(newest.timestamp()) - 1  # both endpoints return trades at or after min_ts, newest first
    opened = pd.to_datetime(open_time, utc=True, errors="coerce")
    closed = pd.to_datetime(close_time, utc=True, errors="coerce")
    new = []
    if pd.isna(opened) or opened < cutoff:  # some trades may predate the cutoff
        new += client.historical_trades(ticker, min_ts=min_ts)
    if pd.isna(closed) or closed + CLOSE_MARGIN >= cutoff:  # some trades may postdate it
        new += client.trades(ticker, min_ts=min_ts)
    by_id = {t["trade_id"]: t for t in cached}
    by_id.update({t["trade_id"]: t for t in new})  # the two tiers can overlap near the cutoff; trade_id de-duplicates
    added = len(by_id) - len(cached)
    trades = sorted(by_id.values(), key=lambda t: t["created_time"], reverse=True)
    out.write_text(json.dumps(trades))
    return added, len(trades)


def to_table(trades: list[dict]) -> pa.Table:
    df = pd.DataFrame(trades).rename(columns={"yes_price_dollars": "yes_price", "no_price_dollars": "no_price",
                                              "count_fp": "contracts"})
    df["created_time"] = pd.to_datetime(df["created_time"], utc=True, format="ISO8601")
    for c in ("yes_price", "no_price", "contracts"):
        df[c] = df[c].astype(float)
    for name in TRADE_SCHEMA.names:
        if name not in df:
            df[name] = None
    return pa.Table.from_pandas(df[TRADE_SCHEMA.names], schema=TRADE_SCHEMA, preserve_index=False)


def pull_trades(markets: pd.DataFrame, client: KalshiClient, full: bool = False, workers: int = 4) -> None:
    TRADES_DIR.mkdir(parents=True, exist_ok=True)
    cutoff = pd.to_datetime(client.historical_cutoff()["trades_created_ts"], utc=True)
    print(f"historical cutoff for trades: {cutoff:%Y-%m-%d %H:%M} UTC")
    todo = markets[[needs_refresh(t, c, l, full) for t, c, l in zip(markets.ticker, markets.close_time, markets.listed)]]
    print(f"{len(todo)} of {len(markets)} markets need a refresh (new, still trading, or cached before close)")
    added = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_trades, client, r.ticker, r.open_time, r.close_time, cutoff, full): r.ticker
                for r in todo.itertuples()}
        for f in tqdm(as_completed(futs), total=len(futs), desc="trades"):
            added += f.result()[0]
    print(f"{added:,} trades added to the cache")

    refreshed = set(todo.ticker)
    tmp = TRADES_PARQUET.with_suffix(".tmp.parquet")
    writer = pq.ParquetWriter(tmp, TRADE_SCHEMA)
    seen = set()
    if TRADES_PARQUET.exists() and not full:
        keep_mask = pa.array(sorted(refreshed), pa.large_string())
        for batch in pq.ParquetFile(TRADES_PARQUET).iter_batches(batch_size=CHUNK_ROWS):
            tbl = pa.Table.from_batches([batch]).select(TRADE_SCHEMA.names).cast(TRADE_SCHEMA)
            tbl = tbl.filter(pc.invert(pc.is_in(tbl["ticker"], value_set=keep_mask)))
            seen.update(pc.unique(tbl["ticker"]).to_pylist())
            writer.write_table(tbl)
    tickers = sorted(refreshed | (set(markets.ticker) - seen))
    print(f"reading {len(tickers)} market caches into the parquet")
    buf, n = [], 0
    for t in tqdm(tickers, desc="parquet"):
        path = TRADES_DIR / f"{t}.json"
        trades = json.loads(path.read_text()) if path.exists() else []
        if trades:
            buf.extend(trades)
        if len(buf) >= CHUNK_ROWS:
            writer.write_table(to_table(buf))
            buf = []
    if buf:
        writer.write_table(to_table(buf))
    writer.close()
    os.replace(tmp, TRADES_PARQUET)


def describe_parquet() -> str:
    pf = pq.ParquetFile(TRADES_PARQUET)
    t = pf.read(columns=["created_time", "contracts"])
    return (f"{pf.metadata.num_rows:,} trades, {pc.sum(t['contracts']).as_py():,.0f} contracts, "
            f"{pc.min(t['created_time']).as_py():%Y-%m-%d} to {pc.max(t['created_time']).as_py():%Y-%m-%d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="refetch every market from scratch")
    ap.add_argument("--series", default=",".join(GAME_SERIES), help="comma-separated kinds to pull (winner,spread,total)")
    args = ap.parse_args()
    kinds = [k.strip() for k in args.series.split(",") if k.strip()]
    client = KalshiClient()
    print("auth:", "signed" if client._private_key is not None else "public only")
    markets = pull_markets(client, kinds)
    print(f"{len(markets)} unique markets across {markets.event_ticker.nunique()} events")
    pull_trades(markets, client, full=args.full)
    print(describe_parquet())
