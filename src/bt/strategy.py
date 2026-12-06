"""What a quant writes: a small class that turns market data into target weights.

The strategy says WHAT it wants ("100% in RELIANCE", "10% each in these 10 names"). It does
not know about cash, share counts, costs or limits: the Portfolio and RiskManager decide HOW
MUCH, so the same strategy can be tested under different sizing and risk rules.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .data import MarketView
from .events import SignalEvent


class Strategy(ABC):
    """Template: the engine calls `on_bar` once per released bar with a MarketView.

    `data` only exposes bars up to and including the current one.
    """

    name: str = "strategy"

    @abstractmethod
    def on_bar(self, data: MarketView) -> list[SignalEvent]: ...

    def params(self) -> dict[str, Any]:
        return {k: v for k, v in vars(self).items() if not k.startswith("_")}

    @staticmethod
    def signal(data: MarketView, symbol: str, weight: float) -> SignalEvent:
        return SignalEvent(data.now, symbol, float(weight))
