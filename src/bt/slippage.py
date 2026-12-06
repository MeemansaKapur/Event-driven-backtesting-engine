"""Pluggable slippage models (Strategy pattern).

A model takes the fill rule's reference price (e.g. the next bar's open) and returns the price
actually paid, plus how many shares the bar can absorb. Fixed-bps and spread models never limit
quantity; the volume model caps participation at a fraction of the bar's volume.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .data import Bar
from .events import Side


class SlippageModel(ABC):
    @abstractmethod
    def fill_price(self, side: Side, ref_price: float, qty: float, bar: Bar) -> float: ...

    def max_fill_qty(self, bar: Bar) -> float:
        return math.inf

    def describe(self) -> str:
        return repr(self)


@dataclass(frozen=True)
class NoSlippage(SlippageModel):
    def fill_price(self, side, ref_price, qty, bar):
        return ref_price


@dataclass(frozen=True)
class FixedBpsSlippage(SlippageModel):
    """Pay k basis points worse than the reference price."""

    bps: float = 5.0

    def fill_price(self, side, ref_price, qty, bar):
        k = self.bps / 1e4
        return ref_price * (1 + k) if side is Side.BUY else ref_price * (1 - k)


@dataclass(frozen=True)
class SpreadSlippage(SlippageModel):
    """Cross half of a typical bid-ask spread. `spread_bps` should come from quote data."""

    spread_bps: float = 4.0

    def fill_price(self, side, ref_price, qty, bar):
        half = self.spread_bps / 2 / 1e4
        return ref_price * (1 + half) if side is Side.BUY else ref_price * (1 - half)


@dataclass(frozen=True)
class VolumeImpactSlippage(SlippageModel):
    """Square-root market impact plus a participation cap.

    impact = base_bps + impact_coeff_bps * sqrt(qty / bar_volume)
    At most `max_participation` of the bar's volume can be filled; the rest of the order is
    cancelled (day-order semantics) and recorded as unfilled.
    """

    base_bps: float = 2.0
    impact_coeff_bps: float = 50.0
    max_participation: float = 0.05

    def fill_price(self, side, ref_price, qty, bar):
        participation = abs(qty) / bar.volume if bar.volume > 0 else 1.0
        k = (self.base_bps + self.impact_coeff_bps * math.sqrt(participation)) / 1e4
        return ref_price * (1 + k) if side is Side.BUY else ref_price * (1 - k)

    def max_fill_qty(self, bar):
        return self.max_participation * bar.volume


def make_slippage(cfg: dict | None) -> SlippageModel:
    cfg = dict(cfg or {"model": "none"})
    kind = cfg.pop("model")
    return {
        "none": NoSlippage,
        "fixed_bps": FixedBpsSlippage,
        "spread": SpreadSlippage,
        "volume_impact": VolumeImpactSlippage,
    }[kind](**cfg)
