"""Cross-sectional momentum (12-1): rank the universe by past return, skipping the latest month,
hold the top N equally weighted, rebalance monthly.

Rebalance timing avoids calendar look-ahead: "is today the last trading day of the month?"
needs tomorrow's date. Instead we rebalance on the FIRST bar of each new month (signal at its
close, fill at the next open).
"""
from __future__ import annotations

from ..data import MarketView
from ..events import SignalEvent
from ..strategy import Strategy


class CrossSectionalMomentum(Strategy):
    name = "momentum"

    def __init__(self, lookback: int = 252, skip: int = 21, top_n: int = 10, gross_exposure: float = 1.0):
        if skip >= lookback:
            raise ValueError("skip must be shorter than lookback")
        self.lookback, self.skip, self.top_n, self.gross_exposure = lookback, skip, top_n, gross_exposure
        self._month = None
        self._held: set[str] = set()
        self.rebalance_log: list[dict] = []

    def on_bar(self, data: MarketView) -> list[SignalEvent]:
        month = (data.now.year, data.now.month)
        if month == self._month:
            return []
        self._month = month

        scores = {}
        for s in data.universe(min_history=self.lookback + 1):
            px = data.history_array(s, "adj_close", self.lookback + 1)
            scores[s] = px[-1 - self.skip] / px[0] - 1.0
        if len(scores) < self.top_n:
            return []
        top = sorted(scores, key=lambda s: (-scores[s], s))[: self.top_n]  # ties broken by name: deterministic
        w = self.gross_exposure / self.top_n

        exits = sorted(self._held - set(top))
        signals = [self.signal(data, s, 0.0) for s in exits]
        signals += [self.signal(data, s, w) for s in top]
        self.rebalance_log.append({"ts": data.now, "universe_size": len(scores), "selected": top})
        # A name with no bar today (suspended) can't be sold today: keep it on the exit list.
        self._held = set(top) | {s for s in exits if data.current_bar(s) is None}
        return signals
