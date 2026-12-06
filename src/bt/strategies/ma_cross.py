"""Moving-average crossover on one stock: long when fast MA > slow MA, flat otherwise.

The simplest strategy, and the one used to cross-check the event-driven engine against the
vectorised reference engine (bt.vectorised).
"""
from __future__ import annotations

from ..data import MarketView
from ..events import SignalEvent
from ..strategy import Strategy


class MovingAverageCross(Strategy):
    name = "ma_cross"

    def __init__(self, symbol: str, fast: int = 50, slow: int = 200, weight: float = 1.0):
        if fast >= slow:
            raise ValueError("fast must be shorter than slow")
        self.symbol, self.fast, self.slow, self.weight = symbol, fast, slow, weight
        self._state = 0.0  # last target we asked for; signals are only sent on changes

    def on_bar(self, data: MarketView) -> list[SignalEvent]:
        if data.current_bar(self.symbol) is None:
            return []
        px = data.history_array(self.symbol, "adj_close", self.slow)
        if len(px) < self.slow:
            return []
        want = self.weight if px[-self.fast:].mean() > px.mean() else 0.0
        if want == self._state:
            return []
        self._state = want
        return [self.signal(data, self.symbol, want)]
