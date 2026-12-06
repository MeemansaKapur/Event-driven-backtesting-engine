"""Indian equity transaction-cost model.

Every rate lives in config/costs_india_equity.yaml with its source and the date it was checked.
Nothing here is hard-coded: the dataclass only knows how to combine rates into a breakdown.

All rates are FRACTIONS of traded value (0.001 = 0.1%), never percentages, to avoid the classic
100x unit bug.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from .events import CostBreakdown, Side


@dataclass(frozen=True)
class CostModel:
    name: str = "zero"
    brokerage_rate: float = 0.0
    brokerage_cap: float | None = None  # rupees per executed order, e.g. 20 for intraday
    stt_buy_rate: float = 0.0
    stt_sell_rate: float = 0.0
    exchange_rate: float = 0.0  # NSE transaction charge
    sebi_rate: float = 0.0  # SEBI turnover fee
    ipft_rate: float = 0.0  # NSE Investor Protection Fund Trust
    stamp_buy_rate: float = 0.0
    gst_rate: float = 0.0  # on brokerage + exchange + SEBI + IPFT
    dp_charge_sell: float = 0.0  # rupees per scrip per sell day (delivery), GST included
    checked_on: str | None = None
    source: str | None = None

    def cost(self, side: Side, notional: float) -> CostBreakdown:
        if notional <= 0:
            return CostBreakdown()
        brokerage = self.brokerage_rate * notional
        if self.brokerage_cap is not None:
            brokerage = min(brokerage, self.brokerage_cap)
        stt = (self.stt_buy_rate if side is Side.BUY else self.stt_sell_rate) * notional
        exchange = self.exchange_rate * notional
        sebi = self.sebi_rate * notional
        ipft = self.ipft_rate * notional
        stamp = self.stamp_buy_rate * notional if side is Side.BUY else 0.0
        gst = self.gst_rate * (brokerage + exchange + sebi + ipft)
        dp = self.dp_charge_sell if side is Side.SELL else 0.0
        return CostBreakdown(brokerage, stt, exchange, sebi, ipft, stamp, gst, dp)

    @property
    def is_proportional(self) -> bool:
        """True if cost is exactly rate * notional (no caps, no flat fees)."""
        return self.brokerage_cap is None and self.dp_charge_sell == 0.0

    def proportional_rate(self, side: Side) -> float:
        """Total cost as a fraction of notional. Only exact when `is_proportional`."""
        return self.cost(side, 1e7).total / 1e7 if self.is_proportional else float("nan")

    def without_flat_fees(self) -> "CostModel":
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d.update(brokerage_cap=None, dp_charge_sell=0.0, name=self.name + " (proportional part)")
        return CostModel(**d)

    @classmethod
    def from_yaml(cls, path: str | Path, profile: str) -> "CostModel":
        doc = yaml.safe_load(Path(path).read_text())
        p = doc["profiles"][profile]
        allowed = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in p.items() if k in allowed}
        return cls(name=profile, checked_on=str(doc.get("checked_on")), source=doc.get("source"), **kwargs)


ZERO_COSTS = CostModel()
