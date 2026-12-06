"""Short-term mean reversion with a volatility filter.

Entry : z-score of price vs its `lookback`-day mean < entry_z, AND the stock is in a calm
        regime (short-window realised vol below long-window realised vol).
Exit  : z-score back above exit_z, OR held `max_hold` bars, OR price fell `stop_loss` below
        the entry reference price.
Up to `max_positions` names at a time, each 1/max_positions of equity.

The holding-period counter, entry price and stop make the logic path-dependent: each day's
decision depends on what happened since entry. This is awkward to vectorise and is why the
event-driven engine exists.
"""
from __future__ import annotations

import math

import numpy as np

from ..data import MarketView
from ..events import SignalEvent
from ..strategy import Strategy


class MeanReversion(Strategy):
    name = "mean_reversion"

    def __init__(self, lookback: int = 20, entry_z: float = -2.0, exit_z: float = 0.0,
                 vol_short: int = 20, vol_long: int = 252, max_positions: int = 10,
                 max_hold: int = 20, stop_loss: float = 0.10):
        self.lookback, self.entry_z, self.exit_z = lookback, entry_z, exit_z
        self.vol_short, self.vol_long = vol_short, vol_long
        self.max_positions, self.max_hold, self.stop_loss = max_positions, max_hold, stop_loss
        self._open: dict[str, dict] = {}  # symbol -> {"entry_px", "bars"}
        self.exit_reasons: dict[str, int] = {"reverted": 0, "max_hold": 0, "stop_loss": 0}

    def _z(self, data: MarketView, s: str) -> float:
        px = data.history_array(s, "adj_close", self.lookback)
        if len(px) < self.lookback:
            return math.nan
        sd = px.std(ddof=1)
        return (px[-1] - px.mean()) / sd if sd > 0 else math.nan

    def _calm(self, data: MarketView, s: str) -> bool:
        px = data.history_array(s, "adj_close", self.vol_long + 1)
        r = np.diff(np.log(px))
        return r[-self.vol_short:].std(ddof=1) < r.std(ddof=1)

    def on_bar(self, data: MarketView) -> list[SignalEvent]:
        signals: list[SignalEvent] = []
        w = 1.0 / self.max_positions

        for s in sorted(self._open):
            bar = data.current_bar(s)
            if bar is None:
                continue
            st = self._open[s]
            st["bars"] += 1
            z = self._z(data, s)
            reason = None
            if bar.adj_close <= st["entry_px"] * (1 - self.stop_loss):
                reason = "stop_loss"
            elif z >= self.exit_z:
                reason = "reverted"
            elif st["bars"] >= self.max_hold:
                reason = "max_hold"
            if reason:
                self.exit_reasons[reason] += 1
                signals.append(self.signal(data, s, 0.0))
                del self._open[s]

        free = self.max_positions - len(self._open)
        if free > 0:
            cands = []
            for s in data.universe(min_history=self.vol_long + 1):
                if s in self._open:
                    continue
                z = self._z(data, s)
                if z < self.entry_z and self._calm(data, s):
                    cands.append((z, s))
            for z, s in sorted(cands)[:free]:
                self._open[s] = {"entry_px": data.current_bar(s).adj_close, "bars": 0}
                signals.append(self.signal(data, s, w))
        return signals
