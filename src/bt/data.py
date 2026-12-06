"""Market data access with look-ahead prevention built into the object graph.

How the guarantee works
-----------------------
The handler owns two stores:
  * `_source`  : every bar, loaded up front (private to the handler);
  * `_released`: a `BarStore` that starts EMPTY (all NaN) and is filled one row at a time by
                 `advance()`.
Strategies never receive the handler. They receive a `MarketView`, which holds a reference to
`_released` only. A bar that has not been released does not exist anywhere the strategy can
reach: there is nothing to "peek" at, because the future rows are NaN in the only store the
view can see. (Python cannot stop deliberate `gc`-level tricks; the API and the store
separation stop every accidental leak, and tests/test_lookahead.py proves it.)

Prices
------
open/high/low/close/volume are AS-TRADED (unadjusted) prices: fills and share counts use them.
adj_close is a total-return series used for signals only. Splits and dividends arrive as
corporate-action events on their ex-dates.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ("open", "high", "low", "close", "volume", "adj_close")


class LookAheadError(RuntimeError):
    """Raised when code asks for data later than the current bar."""


@dataclass(frozen=True, slots=True)
class Bar:
    ts: pd.Timestamp
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    adj_close: float


@dataclass(frozen=True, slots=True)
class CorporateAction:
    ts: pd.Timestamp
    symbol: str
    action: str  # 'split' (ratio, 2.0 = 1:1 bonus) | 'dividend' | 'spinoff' (₹ per share, paid as cash)
    value: float


class BarStore:
    """Bars released so far. Rows after `n_released - 1` are NaN and unreachable."""

    __slots__ = ("dates", "symbols", "_col", "_arr", "_rowpos", "_count", "n_released")

    def __init__(self, dates: pd.DatetimeIndex, symbols: list[str]):
        T, N = len(dates), len(symbols)
        self.dates = dates
        self.symbols = list(symbols)
        self._col = {s: j for j, s in enumerate(symbols)}
        self._arr = {f: np.full((T, N), np.nan) for f in FIELDS}
        self._rowpos = np.full((T, N), -1, dtype=np.int64)  # k-th valid bar of symbol j -> row
        self._count = np.zeros(N, dtype=np.int64)
        self.n_released = 0

    def _release(self, i: int, row: dict[str, np.ndarray]) -> None:
        assert i == self.n_released, "bars must be released in order"
        for f in FIELDS:
            self._arr[f][i] = row[f]
        valid = ~np.isnan(row["close"])
        js = np.flatnonzero(valid)
        self._rowpos[self._count[js], js] = i
        self._count[js] += 1
        self.n_released = i + 1

    # --- read API (used by MarketView) -------------------------------------------------
    @property
    def now(self) -> pd.Timestamp:
        if self.n_released == 0:
            raise LookAheadError("no bar has been released yet")
        return self.dates[self.n_released - 1]

    def col(self, symbol: str) -> int:
        try:
            return self._col[symbol]
        except KeyError:
            raise KeyError(f"unknown symbol {symbol!r}") from None

    def current_bar(self, symbol: str) -> Bar | None:
        i, j = self.n_released - 1, self.col(symbol)
        if i < 0 or np.isnan(self._arr["close"][i, j]):
            return None
        a = self._arr
        return Bar(self.dates[i], symbol, a["open"][i, j], a["high"][i, j], a["low"][i, j],
                   a["close"][i, j], a["volume"][i, j], a["adj_close"][i, j])

    def history_array(self, symbol: str, field: str, n: int) -> np.ndarray:
        """Last `n` valid values of `field` up to and including the current bar (a copy)."""
        j = self.col(symbol)
        k = self._count[j]
        rows = self._rowpos[max(0, k - n):k, j]
        out = self._arr[field][rows, j]  # fancy indexing returns a copy
        out.setflags(write=False)
        return out

    def n_bars(self, symbol: str) -> int:
        return int(self._count[self.col(symbol)])

    def history(self, symbol: str, n: int) -> pd.DataFrame:
        j = self.col(symbol)
        k = self._count[j]
        rows = self._rowpos[max(0, k - n):k, j]
        return pd.DataFrame({f: self._arr[f][rows, j] for f in FIELDS}, index=self.dates[rows])

    def universe(self, min_history: int = 1) -> list[str]:
        """Symbols that traded on the current bar and have at least `min_history` bars.

        Built per date from released data only: this is how the backtest avoids testing on a
        list of "today's" names (survivorship), to the extent the source data allows.
        """
        i = self.n_released - 1
        if i < 0:
            return []
        traded = ~np.isnan(self._arr["close"][i])
        ok = traded & (self._count >= min_history)
        return [self.symbols[j] for j in np.flatnonzero(ok)]


class MarketView:
    """The read-only, present-and-past-only window a Strategy (or sizer) gets."""

    __slots__ = ("_store",)

    def __init__(self, store: BarStore):
        self._store = store

    @property
    def now(self) -> pd.Timestamp:
        return self._store.now

    @property
    def symbols(self) -> list[str]:
        return list(self._store.symbols)

    def current_bar(self, symbol: str) -> Bar | None:
        return self._store.current_bar(symbol)

    def history(self, symbol: str, n: int) -> pd.DataFrame:
        return self._store.history(symbol, n)

    def history_array(self, symbol: str, field: str, n: int) -> np.ndarray:
        return self._store.history_array(symbol, field, n)

    def n_bars(self, symbol: str) -> int:
        return self._store.n_bars(symbol)

    def universe(self, min_history: int = 1) -> list[str]:
        return self._store.universe(min_history)

    def bar_at(self, symbol: str, ts) -> Bar | None:
        ts = pd.Timestamp(ts)
        if ts > self._store.now:
            raise LookAheadError(f"requested {symbol} at {ts.date()} but current bar is {self._store.now.date()}")
        h = self._store.history(symbol, self._store.n_bars(symbol))
        if ts not in h.index:
            return None
        r = h.loc[ts]
        return Bar(ts, symbol, r.open, r.high, r.low, r.close, r.volume, r.adj_close)


class DataHandler(ABC):
    """Releases bars one at a time. Only the engine calls `advance`."""

    @abstractmethod
    def advance(self) -> bool: ...

    @abstractmethod
    def view(self) -> MarketView: ...

    @abstractmethod
    def current_bar(self, symbol: str) -> Bar | None: ...

    @abstractmethod
    def history(self, symbol: str, n: int) -> pd.DataFrame: ...

    @abstractmethod
    def corporate_actions_today(self) -> list[CorporateAction]: ...

    @property
    @abstractmethod
    def now(self) -> pd.Timestamp: ...


class PanelDataHandler(DataHandler):
    """In-memory handler built from a long DataFrame [date, symbol, open, ..., adj_close].

    `end` truncates the source: bars after it are never loaded, so they can't leak.
    Bars before `start` are released by `fast_forward()` as warm-up history.
    """

    def __init__(self, bars: pd.DataFrame, actions: pd.DataFrame | None = None,
                 start=None, end=None, symbols: list[str] | None = None):
        bars = bars.copy()
        bars["date"] = pd.to_datetime(bars["date"])
        if symbols is not None:
            bars = bars[bars["symbol"].isin(symbols)]
        if end is not None:
            bars = bars[bars["date"] <= pd.Timestamp(end)]
        if bars.empty:
            raise ValueError("no bars in the requested range")
        missing = [f for f in FIELDS if f not in bars.columns]
        if "adj_close" in missing:
            bars["adj_close"] = bars["close"]
            missing.remove("adj_close")
        if missing:
            raise ValueError(f"bars missing columns {missing}")

        self._dates = pd.DatetimeIndex(sorted(bars["date"].unique()))
        self._symbols = sorted(bars["symbol"].unique())
        wide = {f: bars.pivot(index="date", columns="symbol", values=f)
                .reindex(index=self._dates, columns=self._symbols).to_numpy(float) for f in FIELDS}
        self._source = wide
        self._released = BarStore(self._dates, self._symbols)
        self._view = MarketView(self._released)
        self._i = -1
        self.start = pd.Timestamp(start) if start is not None else self._dates[0]

        self._actions: dict[pd.Timestamp, list[CorporateAction]] = {}
        if actions is not None and len(actions):
            a = actions.copy()
            a["date"] = pd.to_datetime(a["date"])
            a = a[a["symbol"].isin(self._symbols)]
            for r in a.itertuples(index=False):
                self._actions.setdefault(r.date, []).append(CorporateAction(r.date, r.symbol, r.action, float(r.value)))

    # --- engine-facing API ---------------------------------------------------------------
    def advance(self) -> bool:
        if self._i + 1 >= len(self._dates):
            return False
        self._i += 1
        self._released._release(self._i, {f: self._source[f][self._i] for f in FIELDS})
        return True

    def fast_forward(self) -> None:
        """Release warm-up bars strictly before `start` (no trading happens on them)."""
        while self._i + 1 < len(self._dates) and self._dates[self._i + 1] < self.start:
            self.advance()

    def corporate_actions_today(self) -> list[CorporateAction]:
        return list(self._actions.get(self.now, []))

    @property
    def now(self) -> pd.Timestamp:
        return self._released.now

    @property
    def symbols(self) -> list[str]:
        return list(self._symbols)

    def view(self) -> MarketView:
        return self._view

    def current_bar(self, symbol: str) -> Bar | None:
        return self._released.current_bar(symbol)

    def history(self, symbol: str, n: int) -> pd.DataFrame:
        """Return the last n bars up to and including the current bar. Never beyond."""
        return self._released.history(symbol, n)


class ParquetDataHandler(PanelDataHandler):
    """Reads the market-data pipeline's Parquet files through DuckDB."""

    def __init__(self, bars_path: str | Path, actions_path: str | Path | None = None,
                 start=None, end=None, warmup_start=None, symbols: list[str] | None = None):
        import duckdb

        con = duckdb.connect()
        where, params = ["1=1"], []
        if warmup_start is not None:
            where.append("date >= ?")
            params.append(pd.Timestamp(warmup_start).to_pydatetime())
        if end is not None:
            where.append("date <= ?")
            params.append(pd.Timestamp(end).to_pydatetime())
        if symbols:
            where.append(f"symbol IN ({','.join('?' * len(symbols))})")
            params.extend(symbols)
        q = (f"SELECT date, symbol, open, high, low, close, volume, adj_close "
             f"FROM read_parquet(?) WHERE {' AND '.join(where)} ORDER BY date, symbol")
        bars = con.execute(q, [str(bars_path), *params]).df()
        actions = None
        if actions_path is not None and Path(actions_path).exists():
            actions = con.execute("SELECT date, symbol, action, value FROM read_parquet(?)", [str(actions_path)]).df()
        con.close()
        super().__init__(bars, actions, start=start, end=end, symbols=symbols)


class CSVDataHandler(PanelDataHandler):
    def __init__(self, path: str | Path, **kw):
        super().__init__(pd.read_csv(path, parse_dates=["date"]), **kw)
