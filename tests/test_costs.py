"""Cost breakdowns checked against hand calculations with the rates in config (Zerodha, 2026-12-07).

Delivery, ₹1,00,000 BUY:
  STT 0.1%                 100.0000
  NSE 0.00307%               3.0700
  SEBI ₹10/crore             0.1000
  IPFT ₹0.01/crore           0.0001
  Stamp 0.015%              15.0000
  GST 18% x (0 + 3.07 + 0.1 + 0.0001) = 0.570618
  Total                    118.740718
Delivery, ₹1,00,000 SELL: same minus stamp, plus DP ₹15.34  -> 119.080718
Round trip ≈ ₹237.82 per ₹1 lakh, i.e. ~23.8 bps: STT alone is 20 bps of it.
"""
import pytest

from bt.costs import ZERO_COSTS, CostModel
from bt.events import Side

from .conftest import ROOT

COSTS = ROOT / "config" / "costs_india_equity.yaml"


@pytest.fixture
def delivery():
    return CostModel.from_yaml(COSTS, "delivery")


@pytest.fixture
def intraday():
    return CostModel.from_yaml(COSTS, "intraday")


def test_delivery_buy_breakdown(delivery):
    c = delivery.cost(Side.BUY, 100_000)
    assert c.brokerage == 0
    assert c.stt == pytest.approx(100.0)
    assert c.exchange == pytest.approx(3.07)
    assert c.sebi == pytest.approx(0.10)
    assert c.ipft == pytest.approx(0.0001)
    assert c.stamp == pytest.approx(15.0)
    assert c.gst == pytest.approx(0.570618)
    assert c.dp == 0
    assert c.total == pytest.approx(118.740718)


def test_delivery_sell_breakdown(delivery):
    c = delivery.cost(Side.SELL, 100_000)
    assert c.stamp == 0
    assert c.dp == pytest.approx(15.34)
    assert c.total == pytest.approx(119.080718)


def test_round_trip_bps(delivery):
    rt = delivery.cost(Side.BUY, 100_000).total + delivery.cost(Side.SELL, 100_000).total
    assert rt == pytest.approx(237.821436)
    assert rt / 100_000 * 1e4 == pytest.approx(23.78, abs=0.01)


def test_intraday_brokerage_cap(intraday):
    big = intraday.cost(Side.BUY, 100_000)  # 0.03% = ₹30 > cap ₹20
    assert big.brokerage == pytest.approx(20.0)
    assert big.stamp == pytest.approx(3.0)
    assert big.stt == 0
    assert big.gst == pytest.approx(0.18 * (20 + 3.07 + 0.1 + 0.0001))
    small = intraday.cost(Side.SELL, 10_000)  # 0.03% = ₹3 < cap
    assert small.brokerage == pytest.approx(3.0)
    assert small.stt == pytest.approx(2.5)


def test_rates_are_fractions_not_percent(delivery):
    # a 100x unit bug would make STT on ₹1 lakh ₹10,000
    assert delivery.cost(Side.BUY, 100_000).stt < 1_000


def test_costs_never_negative(delivery, intraday):
    for cm in (delivery, intraday, ZERO_COSTS):
        for side in Side:
            for n in (0, 1, 1e3, 1e6, 1e9):
                c = cm.cost(side, n)
                assert all(v >= 0 for v in c.as_dict().values())


def test_provenance_recorded(delivery):
    assert delivery.checked_on == "2026-12-07"
    assert "zerodha.com" in delivery.source


def test_breakdown_adds_up(delivery):
    a = delivery.cost(Side.BUY, 50_000)
    b = delivery.cost(Side.SELL, 70_000)
    s = a + b
    assert s.total == pytest.approx(a.total + b.total)
