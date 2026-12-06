"""A 5-bar, 1-stock, 1-trade backtest worked out by hand.

Bars (ABC):        open   close
  d1  2024-01-01    100    100    signal: target weight 1.0 (sized at close 100)
  d2  2024-01-02    102    104    BUY fills at open 102
  d3  2024-01-03    105    103    signal: target weight 0
  d4  2024-01-04    101    106    SELL fills at open 101
  d5  2024-01-05    107    108

Starting cash ₹10,000. Costs: brokerage 0.1% of notional, nothing else. No slippage. Whole shares.

d1 close  equity 10,000 -> target = trunc(10,000 / 100) = 100 shares -> BUY 100
d2 open   100 * 102 * 1.001 = 10,210.20 > 10,000 cash, so the broker cuts the order to what cash pays
          for: floor(10,000 / (102 * 1.001)) = floor(97.94) = 97 shares
          notional 97 * 102 = 9,894.00, brokerage 9.894, cash = 10,000 - 9,894 - 9.894 = 96.106
d2 close  equity = 96.106 + 97 * 104 = 10,184.106
d3 close  equity = 96.106 + 97 * 103 = 10,087.106   -> SELL 97
d4 open   proceeds 97 * 101 = 9,797.00, brokerage 9.797, cash = 96.106 + 9,797 - 9.797 = 9,883.309
d4, d5    equity = 9,883.309 (flat)
Trade P&L = 97 * (101 - 102) - (9.894 + 9.797) = -116.691 = 9,883.309 - 10,000   ✓
"""
import pandas as pd
import pytest

from bt.analytics import round_trips
from bt.costs import CostModel
from bt.data import PanelDataHandler
from bt.engine import Backtest
from bt.execution import SimulatedBroker
from bt.portfolio import Portfolio

from .conftest import ScriptedStrategy


def mini_result():
    dates = pd.bdate_range("2024-01-01", periods=5)
    opens, closes = [100, 102, 105, 101, 107], [100, 104, 103, 106, 108]
    bars = pd.DataFrame({"date": dates, "symbol": "ABC", "open": opens, "high": [max(o, c) for o, c in zip(opens, closes)],
                         "low": [min(o, c) for o, c in zip(opens, closes)], "close": closes, "volume": 1e6})
    data = PanelDataHandler(bars)
    strat = ScriptedStrategy({dates[0]: {"ABC": 1.0}, dates[2]: {"ABC": 0.0}})
    cm = CostModel(brokerage_rate=0.001)
    pf = Portfolio(10_000)
    broker = SimulatedBroker(cm)
    return Backtest(data, strat, pf, broker).run(), dates


def test_equity_path_matches_hand_calculation():
    res, dates = mini_result()
    expected = [10_000.0, 10_184.106, 10_087.106, 9_883.309, 9_883.309]
    assert res.equity_series.tolist() == pytest.approx(expected, abs=1e-9)


def test_fills_and_costs():
    res, dates = mini_result()
    f = res.fills
    assert f["ts"].tolist() == [dates[1], dates[3]]
    assert f["qty"].tolist() == [97, -97]
    assert f["price"].tolist() == [102, 101]
    assert f["cost_brokerage"].tolist() == pytest.approx([9.894, 9.797])
    assert f["cost_total"].sum() == pytest.approx(19.691)


def test_cash_cut_is_logged():
    res, _ = mini_result()
    assert len(res.unfilled) == 1
    u = res.unfilled[0]
    assert u.reason == "insufficient cash" and u.unfilled_qty == 3


def test_round_trip_pnl():
    res, _ = mini_result()
    t = round_trips(res.fills)
    assert len(t) == 1
    assert t["pnl"].iloc[0] == pytest.approx(-116.691)
    assert t["pnl"].iloc[0] == pytest.approx(res.equity_series.iloc[-1] - 10_000)


def test_no_position_at_end():
    res, _ = mini_result()
    assert res.final_positions == {}
    assert res.equity["cash"].iloc[-1] == pytest.approx(9_883.309)
