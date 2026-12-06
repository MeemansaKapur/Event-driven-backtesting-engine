"""Vectorised reference engine for the single-stock moving-average crossover.

An independent implementation used ONLY to cross-check the event-driven engine. It has no
per-bar Python loop and shares no code with the event-driven path except the CostModel's
rates. It works in split-adjusted prices (rebuilt here from the split events), while the
event engine works in as-traded prices with explicit split events. If both give the same
equity curve, the event engine's signal timing, next-open fills, sizing, cash clipping,
proportional costs, slippage, dividend and split handling all agree with a closed-form
calculation.

Assumptions (the cross-check runs both engines this way):
  * fractional shares;
  * proportional costs only (no flat DP fee, no brokerage cap), so equity is homogeneous in
    starting capital and can be written as a product of per-episode multipliers;
  * fixed-bps slippage; next-open fills; long/flat with weight 1.

Derivation, for one holding episode entered at the open of day d and exited at the open of e
(prices split-adjusted, C close, O open, k slippage, rb/rs buy/sell cost rates):
  E   = equity at the close of d-1 (all cash)
  q   = E * a,  a = min(1/C[d-1],  1/(O[d](1+k)(1+rb)))      sized at close, cut to cash
  r   = E * b,  b = 1 - a * O[d](1+k)(1+rb)                   cash left after the buy
  equity[t]  = E (b + a (C[t] + D[t]))        d <= t < e,  D = dividends with ex-date in (d, t]
  equity[e]  = E (b + a (D[e] + O[e](1-k)(1-rs)))
Between episodes equity is flat, and E for the next episode is equity[e].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .costs import CostModel
from .events import Side


def split_adjust(bars: pd.DataFrame, actions: pd.DataFrame | None) -> pd.DataFrame:
    """Turn one symbol's as-traded bars into split-adjusted bars with a dividend column."""
    df = bars.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    factor = pd.Series(1.0, index=df.index)
    div = pd.Series(0.0, index=df.index)
    if actions is not None and len(actions):
        a = actions.copy()
        a["date"] = pd.to_datetime(a["date"])
        for r in a[a["action"] == "split"].itertuples():
            factor[df.index < r.date] *= r.value
        for r in a[a["action"].isin(["dividend", "spinoff"])].itertuples():
            if r.date in div.index:
                div[r.date] += r.value
    out = pd.DataFrame(index=df.index)
    out["open"] = df["open"] / factor
    out["close"] = df["close"] / factor
    out["adj_close"] = df["adj_close"]
    out["dividend"] = div / factor
    return out


def vectorised_ma_cross(bars: pd.DataFrame, actions: pd.DataFrame | None, fast: int, slow: int,
                        start, end, initial_cash: float, cost_model: CostModel,
                        slippage_bps: float = 0.0) -> pd.Series:
    if not cost_model.is_proportional:
        raise ValueError("vectorised engine supports proportional costs only")
    rb = cost_model.proportional_rate(Side.BUY)
    rs = cost_model.proportional_rate(Side.SELL)
    k = slippage_bps / 1e4

    df = split_adjust(bars, actions)
    df = df[df.index <= pd.Timestamp(end)]
    fast_ma = df["adj_close"].rolling(fast).mean()
    slow_ma = df["adj_close"].rolling(slow).mean()
    df["signal"] = (fast_ma > slow_ma).astype(float)

    d = df[df.index >= pd.Timestamp(start)].copy()
    sig = d["signal"]
    pos = sig.shift(1).fillna(0.0)  # decided at close t-1, held from open t
    prev_pos = pos.shift(1).fillna(0.0)
    entry = (pos == 1) & (prev_pos == 0)
    exit_ = (pos == 0) & (prev_pos == 1)

    O, C, div = d["open"], d["close"], d["dividend"]
    prev_C = C.shift(1)
    fp_buy = O * (1 + k) * (1 + rb)
    a = np.minimum(1 / prev_C, 1 / fp_buy)
    b = 1 - a * fp_buy
    A = a.where(entry).ffill()
    B = b.where(entry).ffill()

    episode = entry.cumsum()
    held_div = div.where(((pos == 1) & ~entry) | exit_, 0.0)
    D = held_div.groupby(episode).cumsum()

    exit_mult = B + A * (D + O * (1 - k) * (1 - rs))
    cum = exit_mult.where(exit_, 1.0).cumprod()
    E_entry = (initial_cash * cum.shift(1).fillna(1.0)).where(entry).ffill()

    equity = pd.Series(initial_cash * cum, index=d.index)
    held = pos == 1
    equity[held] = (E_entry * (B + A * (C + D)))[held]
    equity[exit_] = (E_entry * exit_mult)[exit_]
    return equity.rename("equity")
