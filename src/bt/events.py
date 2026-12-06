"""Immutable event objects passed through the event queue.

Events are frozen dataclasses: once created they cannot be changed, so they are safe to log,
replay and compare in tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import pandas as pd


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"  # filled by the broker's FillRule (default: next bar's open)


@dataclass(frozen=True)
class CostBreakdown:
    """Line-by-line transaction costs, in rupees, so they can be reconciled with a contract note."""

    brokerage: float = 0.0
    stt: float = 0.0
    exchange: float = 0.0
    sebi: float = 0.0
    ipft: float = 0.0
    stamp: float = 0.0
    gst: float = 0.0
    dp: float = 0.0

    @property
    def total(self) -> float:
        return self.brokerage + self.stt + self.exchange + self.sebi + self.ipft + self.stamp + self.gst + self.dp

    def __add__(self, other: "CostBreakdown") -> "CostBreakdown":
        return CostBreakdown(
            *(getattr(self, f) + getattr(other, f) for f in self.fields())
        )

    @staticmethod
    def fields() -> tuple[str, ...]:
        return ("brokerage", "stt", "exchange", "sebi", "ipft", "stamp", "gst", "dp")

    def as_dict(self) -> dict[str, float]:
        d = {f: getattr(self, f) for f in self.fields()}
        d["total"] = self.total
        return d


@dataclass(frozen=True)
class MarketEvent:
    """A new bar has been released. `ts` is the bar's date."""

    ts: pd.Timestamp


@dataclass(frozen=True)
class SignalEvent:
    """What the strategy wants: a target portfolio weight for one symbol (0 = flat)."""

    ts: pd.Timestamp
    symbol: str
    target_weight: float


@dataclass(frozen=True)
class OrderEvent:
    """What the portfolio decided to trade. `qty` > 0 buys, < 0 sells.

    `ref_price` is the price the order was sized at (signal-bar close). The fill happens later,
    at a price chosen by the broker's FillRule, never at `ref_price` itself.
    """

    ts: pd.Timestamp
    symbol: str
    qty: float
    order_type: OrderType = OrderType.MARKET
    ref_price: float = float("nan")
    attempt: int = 0  # how many bars this order has been worked (carried-over remainders)

    @property
    def side(self) -> Side:
        return Side.BUY if self.qty > 0 else Side.SELL

    def scaled(self, ratio: float) -> "OrderEvent":
        """Order adjusted for a stock split between order and fill (qty up, price down)."""
        return OrderEvent(self.ts, self.symbol, self.qty * ratio, self.order_type, self.ref_price / ratio, self.attempt)

    def carried(self, ts, qty: float) -> "OrderEvent":
        """The unfilled remainder, to be worked again on the next bar."""
        return OrderEvent(ts, self.symbol, qty, self.order_type, self.ref_price, self.attempt + 1)


@dataclass(frozen=True)
class FillEvent:
    """An executed trade. `qty` is signed (buy > 0). `price` already includes slippage."""

    ts: pd.Timestamp
    symbol: str
    qty: float
    price: float
    costs: CostBreakdown = field(default_factory=CostBreakdown)
    order_ts: pd.Timestamp | None = None
    requested_qty: float | None = None

    @property
    def side(self) -> Side:
        return Side.BUY if self.qty > 0 else Side.SELL

    @property
    def notional(self) -> float:
        return abs(self.qty) * self.price
