"""Portfolio: turns signals into orders, books fills, applies corporate actions, marks to market.

Accounting identity, checked on every bar:  equity == cash + sum(qty * last_close)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from .data import MarketView
from .events import FillEvent, OrderEvent, SignalEvent
from .risk import PositionSizer, RiskManager, TargetWeightSizer


@dataclass
class EquityPoint:
    ts: pd.Timestamp
    equity: float
    cash: float
    positions_value: float
    gross_exposure: float
    n_positions: int


class Portfolio:
    def __init__(self, initial_cash: float, sizer: PositionSizer | None = None,
                 risk: RiskManager | None = None, fractional_shares: bool = False,
                 min_trade_weight: float = 0.0):
        self.initial_cash = float(initial_cash)
        self.cash = float(initial_cash)
        self.positions: dict[str, float] = {}
        self.last_price: dict[str, float] = {}
        self.sizer = sizer or TargetWeightSizer()
        self.risk = risk or RiskManager()
        self.fractional = fractional_shares
        self.min_trade_weight = min_trade_weight

        self._pending: dict[str, float] = {}  # qty in orders not yet resolved by the broker
        self._target_w: dict[str, float] = {}  # last accepted target weight per symbol

        self.fills: list[FillEvent] = []
        self.equity_curve: list[EquityPoint] = []
        self.dividends: list[tuple[pd.Timestamp, str, float, str]] = []  # (ts, symbol, amount, kind)
        self.splits: list[tuple[pd.Timestamp, str, float]] = []
        self.skipped_signals: list[tuple[pd.Timestamp, str, str]] = []

    # ---------------------------------------------------------------------- valuation
    @property
    def positions_value(self) -> float:
        return sum(q * self.last_price[s] for s, q in self.positions.items())

    @property
    def equity(self) -> float:
        return self.cash + self.positions_value

    def weight(self, symbol: str) -> float:
        eq = self.equity
        q = self.positions.get(symbol, 0.0)
        return q * self.last_price.get(symbol, 0.0) / eq if eq > 0 else 0.0

    def mark_to_market(self, ts: pd.Timestamp, data: MarketView) -> None:
        for s in self.positions:
            bar = data.current_bar(s)
            if bar is not None:  # no bar (suspension): keep last known price
                self.last_price[s] = bar.close
        pv = self.positions_value
        eq = self.cash + pv
        gross = sum(abs(q) * self.last_price[s] for s, q in self.positions.items())
        self.equity_curve.append(EquityPoint(ts, eq, self.cash, pv, gross / eq if eq > 0 else 0.0,
                                             sum(1 for q in self.positions.values() if q != 0)))

    # ---------------------------------------------------------------------- signals -> orders
    def on_signal(self, sig: SignalEvent, data: MarketView) -> list[OrderEvent]:
        bar = data.current_bar(sig.symbol)
        if bar is None:
            self.skipped_signals.append((sig.ts, sig.symbol, "no bar on signal date"))
            return []
        price = bar.close  # sizing price: signal-bar close (the fill happens later, at a new price)
        equity = self.equity
        if equity <= 0:
            self.skipped_signals.append((sig.ts, sig.symbol, "non-positive equity"))
            return []

        w = self.sizer.weight(sig.symbol, sig.target_weight, equity, data)
        other_gross = sum(abs(v) for s, v in self._target_w.items() if s != sig.symbol)
        w = self.risk.clip(sig.ts, sig.symbol, w, other_gross)
        if w == 0:
            self._target_w.pop(sig.symbol, None)
        else:
            self._target_w[sig.symbol] = w

        target_qty = w * equity / price
        if not self.fractional:
            target_qty = float(math.trunc(target_qty))
        current = self.positions.get(sig.symbol, 0.0) + self._pending.get(sig.symbol, 0.0)
        delta = target_qty - current
        if abs(delta) < 1e-12:
            return []
        closing = target_qty == 0
        if not closing and abs(delta) * price < self.min_trade_weight * equity:
            return []  # drift too small to be worth the costs
        self._pending[sig.symbol] = self._pending.get(sig.symbol, 0.0) + delta
        return [OrderEvent(sig.ts, sig.symbol, delta, ref_price=price)]

    def order_resolved(self, order: OrderEvent, carried_qty: float = 0.0) -> None:
        """The broker has worked `order`: release its pending qty, except any remainder the broker
        carried over to the next bar (that is still pending)."""
        left = self._pending.get(order.symbol, 0.0) - order.qty + carried_qty
        if abs(left) < 1e-9:
            self._pending.pop(order.symbol, None)
        else:
            self._pending[order.symbol] = left

    # ---------------------------------------------------------------------- fills
    def on_fill(self, fill: FillEvent) -> None:
        cost = fill.costs.total
        assert cost >= 0, "costs can only reduce equity"
        self.cash -= fill.qty * fill.price + cost
        q = self.positions.get(fill.symbol, 0.0) + fill.qty
        if abs(q) < 1e-9:
            self.positions.pop(fill.symbol, None)
        else:
            self.positions[fill.symbol] = q
        self.last_price.setdefault(fill.symbol, fill.price)
        self.fills.append(fill)

    # ---------------------------------------------------------------------- corporate actions
    def apply_split(self, ts, symbol: str, ratio: float) -> None:
        if symbol in self._pending:
            self._pending[symbol] *= ratio
        if symbol in self.positions:
            self.positions[symbol] *= ratio
            self.last_price[symbol] /= ratio
            self.splits.append((ts, symbol, ratio))

    def apply_dividend(self, ts, symbol: str, per_share: float, kind: str = "dividend") -> None:
        """Cash dividend, or a demerger modelled as cash (kind='spinoff'), paid on the ex-date."""
        q = self.positions.get(symbol, 0.0)
        if q != 0:
            amount = q * per_share  # a short position pays it
            self.cash += amount
            self.dividends.append((ts, symbol, amount, kind))
