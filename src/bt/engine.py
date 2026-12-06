"""The event loop.

Per bar t (in this order):
  1. corporate actions with ex-date t   (splits rescale positions AND open orders;
                                          dividends and spin-off value -> cash)
  2. fill orders created on bars < t     (at bar t's open by default: sells first, then buys;
                                          liquidity-limited remainders carry to t+1)
  3. mark to market at bar t's close
  4. MarketEvent(t) -> Strategy -> SignalEvents -> Portfolio/Risk -> OrderEvents -> broker book
     (these orders can fill at bar t+1 at the earliest: no same-bar fills)

Components never call each other directly: each handler puts events on the queue and the
engine dispatches them. Any component can therefore be tested alone, with fakes for the rest.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .data import PanelDataHandler
from .events import FillEvent, MarketEvent, OrderEvent, SignalEvent
from .execution import SimulatedBroker, UnfilledOrder
from .portfolio import Portfolio
from .risk import RiskEvent
from .strategy import Strategy


@dataclass
class BacktestResult:
    equity: pd.DataFrame  # index ts: equity, cash, positions_value, gross_exposure, n_positions
    fills: pd.DataFrame
    unfilled: list[UnfilledOrder]
    risk_events: list[RiskEvent]
    dividends: pd.DataFrame
    splits: list[tuple]
    open_orders_at_end: list[OrderEvent]
    final_positions: dict[str, float]
    initial_cash: float
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def equity_series(self) -> pd.Series:
        return self.equity["equity"]


class Backtest:
    def __init__(self, data: PanelDataHandler, strategy: Strategy, portfolio: Portfolio,
                 broker: SimulatedBroker, config: dict | None = None):
        self.data = data
        self.strategy = strategy
        self.portfolio = portfolio
        self.broker = broker
        self.config = config or {}
        self._queue: deque = deque()
        self.event_counts = {"market": 0, "signal": 0, "order": 0, "fill": 0}

    # ------------------------------------------------------------------ dispatch
    def _drain(self) -> None:
        view = self.data.view()
        while self._queue:
            ev = self._queue.popleft()
            if isinstance(ev, MarketEvent):
                self.event_counts["market"] += 1
                signals = self.strategy.on_bar(view) or []
                # Reductions before additions, so risk limits see the capacity being freed.
                for s in sorted(signals, key=lambda s: abs(s.target_weight)):
                    self._queue.append(s)
            elif isinstance(ev, SignalEvent):
                self.event_counts["signal"] += 1
                self._queue.extend(self.portfolio.on_signal(ev, view))
            elif isinstance(ev, OrderEvent):
                self.event_counts["order"] += 1
                self.broker.submit(ev)
            elif isinstance(ev, FillEvent):
                self.event_counts["fill"] += 1
                self.portfolio.on_fill(ev)
            else:  # pragma: no cover
                raise TypeError(f"unknown event {ev!r}")

    # ------------------------------------------------------------------ main loop
    def run(self) -> BacktestResult:
        self.data.fast_forward()  # release warm-up history; nothing trades on it
        pf, broker = self.portfolio, self.broker
        while self.data.advance():
            ts = self.data.now

            for ca in self.data.corporate_actions_today():
                if ca.action == "split":
                    pf.apply_split(ts, ca.symbol, ca.value)
                    broker.scale_for_split(ca.symbol, ca.value)
                elif ca.action in ("dividend", "spinoff"):
                    pf.apply_dividend(ts, ca.symbol, ca.value, kind=ca.action)

            for order in broker.due_orders(ts):
                res = broker.execute(order, self.data.current_bar(order.symbol), ts, pf.cash)
                pf.order_resolved(order, res.carried_qty)
                if res.fill is not None:
                    self._queue.append(res.fill)
                    self._drain()

            pf.mark_to_market(ts, self.data.view())
            self._queue.append(MarketEvent(ts))
            self._drain()

        return self._result()

    def _result(self) -> BacktestResult:
        pf = self.portfolio
        eq = pd.DataFrame([vars(p) for p in pf.equity_curve]).set_index("ts")
        fills = pd.DataFrame(
            [{"ts": f.ts, "order_ts": f.order_ts, "symbol": f.symbol, "side": f.side.value, "qty": f.qty,
              "requested_qty": f.requested_qty, "price": f.price, "notional": f.notional,
              **{f"cost_{k}": v for k, v in f.costs.as_dict().items()}} for f in pf.fills]
        )
        divs = pd.DataFrame(pf.dividends, columns=["ts", "symbol", "amount", "kind"])
        return BacktestResult(
            equity=eq, fills=fills, unfilled=list(self.broker.unfilled), risk_events=list(pf.risk.events),
            dividends=divs, splits=list(pf.splits), open_orders_at_end=self.broker.open_orders,
            final_positions=dict(pf.positions), initial_cash=pf.initial_cash,
            meta={"event_counts": dict(self.event_counts), **self.config},
        )
