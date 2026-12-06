"""Position sizing and risk limits.

Sizers turn a strategy's target weight into a sized weight (Strategy pattern). The RiskManager
then clips that weight, the same way for every strategy. The Portfolio turns the final weight
into a share quantity.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import MarketView


class PositionSizer(ABC):
    @abstractmethod
    def weight(self, symbol: str, target_weight: float, equity: float, data: MarketView) -> float: ...


@dataclass(frozen=True)
class TargetWeightSizer(PositionSizer):
    """Use the strategy's weight as is (strategies emitting 1/N give equal weight)."""

    def weight(self, symbol, target_weight, equity, data):
        return target_weight


@dataclass(frozen=True)
class FixedNotionalSizer(PositionSizer):
    """Every non-zero signal gets the same rupee amount."""

    notional: float = 1_000_000.0

    def weight(self, symbol, target_weight, equity, data):
        if target_weight == 0 or equity <= 0:
            return 0.0
        return math.copysign(self.notional / equity, target_weight)


@dataclass(frozen=True)
class VolatilityTargetSizer(PositionSizer):
    """Scale each position so its own annualised volatility contribution is `target_vol` x weight."""

    target_vol: float = 0.20
    lookback: int = 60
    max_scale: float = 1.0

    def weight(self, symbol, target_weight, equity, data):
        if target_weight == 0:
            return 0.0
        px = data.history_array(symbol, "adj_close", self.lookback + 1)
        if len(px) < self.lookback + 1:
            return 0.0
        vol = float(np.std(np.diff(np.log(px)), ddof=1) * math.sqrt(252))
        scale = self.max_scale if vol <= 0 else min(self.max_scale, self.target_vol / vol)
        return target_weight * scale


def make_sizer(cfg: dict | None) -> PositionSizer:
    cfg = dict(cfg or {"model": "target_weight"})
    kind = cfg.pop("model")
    return {"target_weight": TargetWeightSizer, "fixed_notional": FixedNotionalSizer,
            "volatility_target": VolatilityTargetSizer}[kind](**cfg)


@dataclass
class RiskEvent:
    ts: pd.Timestamp
    symbol: str
    rule: str
    requested: float
    allowed: float


@dataclass
class RiskManager:
    """Limits applied to every strategy identically.

    max_position_weight : |weight| cap per symbol (fraction of equity)
    max_gross_exposure  : cap on sum of |weights| across symbols
    allow_short         : Indian cash-segment delivery can't be held short overnight, so the
                          default is False
    The cash check happens at fill time in the broker (the fill price is not known earlier).
    """

    max_position_weight: float = 1.0
    max_gross_exposure: float = 1.0
    allow_short: bool = False
    events: list[RiskEvent] = field(default_factory=list)

    def clip(self, ts, symbol: str, weight: float, other_gross: float) -> float:
        w = weight
        if not self.allow_short and w < 0:
            self.events.append(RiskEvent(ts, symbol, "no_short", weight, 0.0))
            w = 0.0
        if abs(w) > self.max_position_weight:
            capped = math.copysign(self.max_position_weight, w)
            self.events.append(RiskEvent(ts, symbol, "max_position_weight", w, capped))
            w = capped
        room = max(0.0, self.max_gross_exposure - other_gross)
        if abs(w) > room + 1e-12:
            capped = math.copysign(room, w)
            self.events.append(RiskEvent(ts, symbol, "max_gross_exposure", w, capped))
            w = capped
        return w

    @classmethod
    def from_config(cls, cfg: dict | None) -> "RiskManager":
        return cls(**(cfg or {}))
