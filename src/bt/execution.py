"""Simulated broker: fills orders on a LATER bar than the one that generated them.

Fill pipeline for one order:
  1. bar for the symbol on the fill date? if not (suspended / delisted) -> cancelled
  2. reference price from the FillRule (default: this bar's OPEN)
  3. participation cap from the slippage model (partial fill, remainder cancelled)
  4. fill price = slippage applied to the reference price
  5. buys are cut to what the cash can pay for, INCLUDING costs
  6. cost breakdown from the CostModel
What is not filled depends on why:
  * liquidity (participation cap) or no bar (suspension): the remainder keeps working on the
    following bars, up to `max_carry_bars`. Dropping it would leave the portfolio holding
    shares the strategy believes it sold: an unintended position that can quietly add (or
    lose) a lot of return. That bug was found in this project's momentum run; see README.
  * insufficient cash: the buy is cut and the remainder cancelled (the target was too big).
Everything not filled is logged.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

from .costs import CostModel
from .data import Bar
from .events import FillEvent, OrderEvent, Side
from .slippage import NoSlippage, SlippageModel


class FillRule(ABC):
    name = "fill_rule"

    @abstractmethod
    def reference_price(self, bar: Bar) -> float: ...


class NextOpen(FillRule):
    """Market-on-open on the bar after the signal. The default."""

    name = "next_open"

    def reference_price(self, bar):
        return bar.open


class NextClose(FillRule):
    """Market-on-close on the bar after the signal (more conservative for slow signals)."""

    name = "next_close"

    def reference_price(self, bar):
        return bar.close


FILL_RULES = {"next_open": NextOpen, "next_close": NextClose}


@dataclass
class ExecutionResult:
    fill: FillEvent | None
    carried_qty: float = 0.0  # signed remainder re-booked for the next bar


CARRY_REASONS = ("participation cap", "no bar on fill date")


@dataclass
class UnfilledOrder:
    ts: pd.Timestamp
    order: OrderEvent
    unfilled_qty: float
    reason: str


class ExecutionHandler(ABC):
    @abstractmethod
    def submit(self, order: OrderEvent) -> None: ...

    @abstractmethod
    def due_orders(self, ts: pd.Timestamp) -> list[OrderEvent]: ...

    @abstractmethod
    def execute(self, order: OrderEvent, bar: Bar | None, ts: pd.Timestamp, cash: float) -> "ExecutionResult": ...


class SimulatedBroker(ExecutionHandler):
    def __init__(self, cost_model: CostModel, slippage: SlippageModel | None = None,
                 fill_rule: FillRule | None = None, fractional_shares: bool = False,
                 max_carry_bars: int = 20):
        self.max_carry_bars = max_carry_bars
        self.cost_model = cost_model
        self.slippage = slippage or NoSlippage()
        self.fill_rule = fill_rule or NextOpen()
        self.fractional = fractional_shares
        self._book: list[OrderEvent] = []
        self.unfilled: list[UnfilledOrder] = []

    def submit(self, order: OrderEvent) -> None:
        self._book.append(order)

    def scale_for_split(self, symbol: str, ratio: float) -> None:
        self._book = [o.scaled(ratio) if o.symbol == symbol else o for o in self._book]

    def due_orders(self, ts: pd.Timestamp) -> list[OrderEvent]:
        """Orders created strictly before `ts`. Sells first so their cash funds the buys."""
        due = [o for o in self._book if o.ts < ts]
        self._book = [o for o in self._book if o.ts >= ts]
        return sorted(due, key=lambda o: o.qty > 0)

    @property
    def open_orders(self) -> list[OrderEvent]:
        return list(self._book)

    def _round(self, q: float) -> float:
        return q if self.fractional else float(math.floor(q + 1e-9))

    def max_affordable_qty(self, cash: float, price: float) -> float:
        if cash <= 0 or price <= 0:
            return 0.0
        rate = self.cost_model.cost(Side.BUY, cash).total / cash
        q = self._round(cash / (price * (1 + rate)))
        while q > 0 and q * price + self.cost_model.cost(Side.BUY, q * price).total > cash:
            q = q * (1 - 1e-12) if self.fractional else q - 1
        return max(q, 0.0)

    def _not_filled(self, ts, order: OrderEvent, unfilled: float, reason: str) -> float:
        """Log the unfilled part; re-book it if the reason allows. Returns the signed carried qty."""
        signed = unfilled if order.qty > 0 else -unfilled
        if reason in CARRY_REASONS and order.attempt < self.max_carry_bars:
            self._book.append(order.carried(ts, signed))
            self.unfilled.append(UnfilledOrder(ts, order, unfilled, reason + " (carried)"))
            return signed
        self.unfilled.append(UnfilledOrder(ts, order, unfilled, reason))
        return 0.0

    def execute(self, order, bar, ts, cash) -> ExecutionResult:
        if bar is None:
            return ExecutionResult(None, self._not_filled(ts, order, abs(order.qty), "no bar on fill date"))
        side = order.side
        qty = abs(order.qty)
        reason = None

        cap = self.slippage.max_fill_qty(bar)
        if math.isfinite(cap):
            cap = self._round(cap)
        if qty > cap:
            qty, reason = cap, "participation cap"

        price = self.slippage.fill_price(side, self.fill_rule.reference_price(bar), qty, bar)
        if side is Side.BUY:
            affordable = self.max_affordable_qty(cash, price)
            if qty > affordable:
                qty, reason = affordable, "insufficient cash"

        if qty <= 0:
            return ExecutionResult(None, self._not_filled(ts, order, abs(order.qty), reason or "zero quantity"))
        carried = self._not_filled(ts, order, abs(order.qty) - qty, reason) if reason else 0.0

        signed = qty if side is Side.BUY else -qty
        costs = self.cost_model.cost(side, qty * price)
        fill = FillEvent(ts, order.symbol, signed, price, costs, order_ts=order.ts, requested_qty=order.qty)
        return ExecutionResult(fill, carried)
