"""Performance metrics. Formulas are written out so they can be checked and explained.

Conventions (stated in every report):
  * 252 trading days per year.
  * Returns are daily close-to-close changes in total equity (cash + marked positions).
  * Sharpe/Sortino use a constant annual risk-free rate (default 0). India's T-bill yield
    has been well above 0 over the sample, so rf=0 flatters Sharpe; the report says which rf
    it used.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def drawdown(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1.0


def compute_metrics(equity: pd.Series, fills: pd.DataFrame | None = None, rf_annual: float = 0.0,
                    trades: pd.DataFrame | None = None, gross_exposure: pd.Series | None = None) -> dict:
    equity = equity.dropna()
    r = equity.pct_change().dropna()
    n = len(r)
    out: dict[str, float] = {}
    out["start_equity"] = float(equity.iloc[0])
    out["end_equity"] = float(equity.iloc[-1])
    out["total_return"] = equity.iloc[-1] / equity.iloc[0] - 1
    out["cagr"] = (equity.iloc[-1] / equity.iloc[0]) ** (TRADING_DAYS / n) - 1 if n > 0 else math.nan
    out["ann_vol"] = r.std(ddof=1) * math.sqrt(TRADING_DAYS) if n > 1 else math.nan

    rf_d = rf_annual / TRADING_DAYS
    ex = r - rf_d
    sd = r.std(ddof=1)
    out["sharpe"] = ex.mean() / sd * math.sqrt(TRADING_DAYS) if n > 1 and sd > 0 else math.nan
    downside = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)) if n > 0 else math.nan
    out["sortino"] = ex.mean() / downside * math.sqrt(TRADING_DAYS) if downside and downside > 0 else math.nan

    dd = drawdown(equity)
    out["max_drawdown"] = float(dd.min())
    trough = dd.idxmin()
    peak = equity.loc[:trough].idxmax()
    out["max_dd_peak"] = str(pd.Timestamp(peak).date())
    out["max_dd_trough"] = str(pd.Timestamp(trough).date())
    underwater = (dd < 0).astype(int)
    runs = underwater.groupby((underwater == 0).cumsum()).sum()
    out["longest_underwater_days"] = int(runs.max()) if len(runs) else 0
    out["calmar"] = out["cagr"] / abs(out["max_drawdown"]) if out["max_drawdown"] < 0 else math.nan
    out["years"] = n / TRADING_DAYS

    if gross_exposure is not None and len(gross_exposure):
        out["avg_gross_exposure"] = float(gross_exposure.mean())

    if fills is not None and len(fills):
        traded = fills["notional"].sum()
        out["turnover_per_year"] = traded / equity.mean() / max(out["years"], 1e-9)
        out["total_costs"] = float(fills["cost_total"].sum())
        out["costs_pct_avg_equity_per_year"] = out["total_costs"] / equity.mean() / max(out["years"], 1e-9)
        out["n_fills"] = int(len(fills))
    else:
        out.update(turnover_per_year=0.0, total_costs=0.0, costs_pct_avg_equity_per_year=0.0, n_fills=0)

    if trades is not None and len(trades):
        pnl = trades["pnl"]
        wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
        out["n_round_trips"] = int(len(trades))
        out["hit_rate"] = len(wins) / len(trades)
        out["avg_win"] = float(wins.mean()) if len(wins) else 0.0
        out["avg_loss"] = float(losses.mean()) if len(losses) else 0.0
        out["avg_win_pct"] = float(trades.loc[pnl > 0, "return"].mean()) if len(wins) else 0.0
        out["avg_loss_pct"] = float(trades.loc[pnl <= 0, "return"].mean()) if len(losses) else 0.0
        out["profit_factor"] = wins.sum() / -losses.sum() if losses.sum() < 0 else math.inf
        # Trades are FIFO lot slices of very different sizes: a small lot held for years can
        # return +700% and dominate an unweighted mean. Median and P&L-weighted are more honest.
        out["median_trade_return"] = float(trades["return"].median())
        out["weighted_trade_return"] = float(pnl.sum() / (trades["qty"] * trades["entry_px"]).sum())
        out["avg_holding_days"] = float(trades["holding_days"].mean())
    else:
        out.update(n_round_trips=0, hit_rate=math.nan, avg_win=math.nan, avg_loss=math.nan,
                   avg_win_pct=math.nan, avg_loss_pct=math.nan, profit_factor=math.nan, avg_holding_days=math.nan,
                   median_trade_return=math.nan, weighted_trade_return=math.nan)
    return out


def round_trips(fills: pd.DataFrame, splits: list[tuple] | None = None) -> pd.DataFrame:
    """Match buys and sells FIFO per symbol into closed trades (long-only).

    P&L includes both sides' costs, allocated per share. Dividends are not part of trade P&L
    (they are reported separately). Splits rescale open lots.
    """
    if fills is None or fills.empty:
        return pd.DataFrame(columns=["symbol", "entry_ts", "exit_ts", "qty", "entry_px", "exit_px",
                                     "pnl", "return", "holding_days"])
    events = [("fill", r.ts, r) for r in fills.itertuples()]
    events += [("split", ts, (sym, ratio)) for ts, sym, ratio in (splits or [])]
    # splits on a date happen before that date's fills
    events.sort(key=lambda e: (e[1], 0 if e[0] == "split" else 1))

    lots: dict[str, deque] = defaultdict(deque)  # [qty, px, cost_per_share, ts]
    out = []
    for kind, ts, x in events:
        if kind == "split":
            sym, ratio = x
            for lot in lots[sym]:
                lot[0] *= ratio
                lot[1] /= ratio
                lot[2] /= ratio
            continue
        f = x
        cps = f.cost_total / abs(f.qty)
        if f.qty > 0:
            lots[f.symbol].append([f.qty, f.price, cps, f.ts])
            continue
        to_close = -f.qty
        while to_close > 1e-9 and lots[f.symbol]:
            lot = lots[f.symbol][0]
            q = min(lot[0], to_close)
            pnl = q * (f.price - lot[1]) - q * (lot[2] + cps)
            out.append({"symbol": f.symbol, "entry_ts": lot[3], "exit_ts": f.ts, "qty": q, "entry_px": lot[1],
                        "exit_px": f.price, "pnl": pnl, "return": pnl / (q * lot[1]),
                        "holding_days": (pd.Timestamp(f.ts) - pd.Timestamp(lot[3])).days})
            lot[0] -= q
            to_close -= q
            if lot[0] <= 1e-9:
                lots[f.symbol].popleft()
    return pd.DataFrame(out)


def monthly_returns(equity: pd.Series) -> pd.DataFrame:
    m = equity.resample("ME").last()
    first = equity.iloc[0]
    rets = m.pct_change()
    rets.iloc[0] = m.iloc[0] / first - 1
    tbl = pd.DataFrame({"year": rets.index.year, "month": rets.index.month, "ret": rets.values})
    pivot = tbl.pivot(index="year", columns="month", values="ret").reindex(columns=range(1, 13))
    y = equity.resample("YE").last()
    yr = y.pct_change()
    yr.iloc[0] = y.iloc[0] / first - 1
    pivot["Year"] = yr.values
    pivot.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Year"]
    return pivot


def cost_breakdown(fills: pd.DataFrame) -> pd.Series:
    cols = [c for c in fills.columns if c.startswith("cost_")] if fills is not None and len(fills) else []
    if not cols:
        return pd.Series(dtype=float)
    return fills[cols].sum().rename(lambda c: c.removeprefix("cost_"))
