"""Download real NSE daily bars from Yahoo Finance and store them as Parquet.

This plays the role of "Project 1" (the market-data pipeline): it writes the files that
ParquetDataHandler reads through DuckDB.

Output:
  data/raw/bars.parquet               date, symbol, open, high, low, close, volume, adj_close, split_factor
  data/raw/corporate_actions.parquet  date, symbol, action ('split' | 'dividend'), value
  data/benchmark.parquet              date, symbol, close           (NIFTY 50 price index)
  data/fetch_log.json                 what was requested, what came back, what was missing
Then runs scripts/clean_data.py, which applies config/data_corrections.yaml and writes the
data/bars.parquet and data/corporate_actions.parquet the backtester reads.

Price conventions (documented because this is where backtests usually go wrong):
  * Yahoo's "Close" is split-adjusted, NOT as-traded. We rebuild the as-traded price as
        raw_t = yahoo_close_t * F_t,   F_t = product of split ratios with ex-date > t
    and store F_t as `split_factor`. open/high/low/close/volume in bars.parquet are as-traded
    (raw); the engine fills orders and counts shares in these units and applies splits and
    dividends as corporate-action events.
  * `adj_close` is Yahoo's split + dividend adjusted close: a total-return series used ONLY
    for signals, never for fills or share counts.
  * Dividends are stored per as-traded share on their ex-date.
  * Yahoo also folds some non-split events (e.g. RELIANCE's 2023 Jio Financial demerger) into
    its price history. For dates before such events our "raw" price differs from the exchange
    print; returns stay economically consistent. This is a known limit of the free source.

Usage:  python scripts/fetch_data.py [--start 2013-01-01] [--end YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def fetch_symbol(sym: str, start: str, end: str | None) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    ticker = yf.Ticker(f"{sym}.NS")
    for attempt in range(3):
        try:
            h = ticker.history(start=start, end=end, auto_adjust=False, actions=True)
            break
        except Exception as exc:  # network hiccup / rate limit
            print(f"  {sym}: attempt {attempt + 1} failed ({exc}); retrying")
            time.sleep(3 * (attempt + 1))
    else:
        return None
    if h is None or h.empty:
        return None

    h = h.copy()
    h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
    h = h[~h.index.duplicated(keep="last")].sort_index()

    splits = h["Stock Splits"].replace(0.0, np.nan).dropna()
    # F_t = product of ratios of splits strictly after t
    factor = pd.Series(1.0, index=h.index)
    for ex_date, ratio in splits.items():
        factor[h.index < ex_date] *= float(ratio)

    bars = pd.DataFrame(
        {
            "date": h.index.date,
            "symbol": sym,
            "open": h["Open"] * factor,
            "high": h["High"] * factor,
            "low": h["Low"] * factor,
            "close": h["Close"] * factor,
            "volume": (h["Volume"] / factor).round(),
            "adj_close": h["Adj Close"],
            "split_factor": factor,
        }
    )
    # Drop unusable rows: missing prices, non-positive prices, and zero-volume rows (Yahoo
    # sometimes emits placeholder rows on exchange holidays).
    ok = (
        bars[["open", "high", "low", "close", "adj_close"]].notna().all(axis=1)
        & (bars[["open", "close"]] > 0).all(axis=1)
        & (bars["volume"] > 0)
    )
    bars = bars[ok].reset_index(drop=True)

    actions = []
    for ex_date, ratio in splits.items():
        actions.append({"date": ex_date.date(), "symbol": sym, "action": "split", "value": float(ratio)})
    divs = h["Dividends"].replace(0.0, np.nan).dropna()
    for ex_date, d in divs.items():
        actions.append(
            {"date": ex_date.date(), "symbol": sym, "action": "dividend", "value": float(d * factor[ex_date])}
        )
    return bars, pd.DataFrame(actions, columns=["date", "symbol", "action", "value"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2013-01-01")
    ap.add_argument("--end", default=None)
    args = ap.parse_args()

    uni = yaml.safe_load((ROOT / "config" / "universe_nse.yaml").read_text())
    requested = uni["current_large_caps"] + uni["former_members_still_listed"] + uni["known_delisted_attempts"]

    all_bars, all_actions, log = [], [], {"requested": requested, "ok": {}, "missing": []}
    for i, sym in enumerate(requested, 1):
        res = fetch_symbol(sym, args.start, args.end)
        if res is None or res[0].empty:
            print(f"[{i}/{len(requested)}] {sym}: NO DATA")
            log["missing"].append(sym)
            continue
        bars, actions = res
        all_bars.append(bars)
        all_actions.append(actions)
        log["ok"][sym] = {"rows": len(bars), "first": str(bars["date"].min()), "last": str(bars["date"].max())}
        print(f"[{i}/{len(requested)}] {sym}: {len(bars)} bars {bars['date'].min()} -> {bars['date'].max()}")
        time.sleep(0.3)

    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    bars = pd.concat(all_bars, ignore_index=True)
    bars["date"] = pd.to_datetime(bars["date"])
    bars.to_parquet(DATA / "raw" / "bars.parquet", index=False)
    actions = pd.concat(all_actions, ignore_index=True)
    actions["date"] = pd.to_datetime(actions["date"])
    actions.to_parquet(DATA / "raw" / "corporate_actions.parquet", index=False)

    bm = yf.Ticker(uni["benchmark"]).history(start=args.start, end=args.end, auto_adjust=False)
    bm.index = pd.to_datetime(bm.index).tz_localize(None).normalize()
    pd.DataFrame({"date": bm.index, "symbol": "NIFTY50", "close": bm["Close"].values}).to_parquet(
        DATA / "benchmark.parquet", index=False
    )

    log["fetched_at"] = dt.datetime.now().isoformat(timespec="seconds")
    log["source"] = "Yahoo Finance via yfinance " + yf.__version__
    log["rows_total"] = int(len(bars))
    (DATA / "fetch_log.json").write_text(json.dumps(log, indent=2))
    print(f"\nWrote {len(bars):,} bars for {bars['symbol'].nunique()} symbols; missing: {log['missing']}")

    import clean_data  # same folder

    clean_data.main()


if __name__ == "__main__":
    main()
