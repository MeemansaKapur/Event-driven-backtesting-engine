"""Differential test: event-driven engine == independent vectorised engine.

Same strategy (MA cross), same fill rule (next open), same costs and slippage, fractional
shares, data with splits and dividends. Any bug in signal timing, sizing, cash clipping, costs
or corporate actions in either engine makes the curves diverge.
"""
import duckdb
import numpy as np
import pandas as pd
import pytest

from bt.costs import ZERO_COSTS, CostModel
from bt.data import PanelDataHandler
from bt.engine import Backtest
from bt.events import Side
from bt.execution import SimulatedBroker
from bt.portfolio import Portfolio
from bt.slippage import FixedBpsSlippage, NoSlippage
from bt.strategies import MovingAverageCross
from bt.vectorised import vectorised_ma_cross

from .conftest import ROOT, make_bars

INDIA_PROPORTIONAL = CostModel.from_yaml(ROOT / "config" / "costs_india_equity.yaml", "delivery").without_flat_fees()


def event_curve(bars, acts, fast, slow, start, cm, bps, cash=1e6):
    data = PanelDataHandler(bars, acts, start=start)
    slip = FixedBpsSlippage(bps) if bps else NoSlippage()
    pf = Portfolio(cash, fractional_shares=True)
    broker = SimulatedBroker(cm, slip, fractional_shares=True)
    res = Backtest(data, MovingAverageCross("AAA", fast, slow), pf, broker).run()
    return res


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("cm,bps", [(ZERO_COSTS, 0.0), (INDIA_PROPORTIONAL, 5.0), (CostModel(brokerage_rate=0.01), 25.0)])
@pytest.mark.parametrize("fast,slow", [(5, 20), (20, 60)])
def test_equity_curves_identical(seed, cm, bps, fast, slow):
    bars, acts = make_bars(("AAA",), n=700, seed=seed,
                           splits={"AAA": [(250, 2.0), (500, 5.0)]},
                           dividends={"AAA": [(120, 3.0), (380, 1.5), (600, 0.4)]})
    start = bars["date"].iloc[100]
    end = bars["date"].iloc[-1]
    res = event_curve(bars, acts, fast, slow, start, cm, bps)
    ev = res.equity_series
    vec = vectorised_ma_cross(bars, acts, fast, slow, start, end, 1e6, cm, slippage_bps=bps).reindex(ev.index)
    assert len(res.fills) >= 4, "test must actually trade"
    np.testing.assert_allclose(ev.values, vec.values, rtol=1e-9)


def test_corporate_actions_were_exercised():
    bars, acts = make_bars(("AAA",), n=700, seed=1, splits={"AAA": [(250, 2.0), (500, 5.0)]},
                           dividends={"AAA": [(120, 3.0), (380, 1.5), (600, 0.4)]})
    res = event_curve(bars, acts, 5, 20, bars["date"].iloc[100], ZERO_COSTS, 0.0)
    assert len(res.dividends) + len(res.splits) >= 1


def test_costs_only_ever_reduce_equity():
    bars, acts = make_bars(("AAA",), n=700, seed=4)
    start = bars["date"].iloc[100]
    with_costs = event_curve(bars, acts, 5, 20, start, INDIA_PROPORTIONAL, 5.0).equity_series
    free = event_curve(bars, acts, 5, 20, start, ZERO_COSTS, 0.0).equity_series
    assert (with_costs <= free + 1e-9).all()
    assert with_costs.iloc[-1] < free.iloc[-1]


def test_real_reliance_data(real_data_available):
    bars_p, acts_p = real_data_available
    con = duckdb.connect()
    bars = con.execute("SELECT * FROM read_parquet(?) WHERE symbol='RELIANCE' AND date >= '2013-01-01'", [str(bars_p)]).df()
    acts = con.execute("SELECT * FROM read_parquet(?) WHERE symbol='RELIANCE'", [str(acts_p)]).df()
    bars["symbol"] = "AAA"
    acts["symbol"] = "AAA"
    start, end = pd.Timestamp("2015-01-01"), bars["date"].max()
    res = event_curve(bars, acts, 50, 200, start, INDIA_PROPORTIONAL, 5.0)
    ev = res.equity_series
    vec = vectorised_ma_cross(bars, acts, 50, 200, start, end, 1e6, INDIA_PROPORTIONAL, 5.0).reindex(ev.index)
    assert len(res.splits) >= 1 and len(res.dividends) >= 1  # real bonus issues and dividends were applied
    np.testing.assert_allclose(ev.values, vec.values, rtol=1e-9)


def test_vectorised_refuses_flat_fees():
    full = CostModel.from_yaml(ROOT / "config" / "costs_india_equity.yaml", "delivery")
    assert not full.is_proportional
    bars, acts = make_bars(("AAA",), n=50)
    with pytest.raises(ValueError):
        vectorised_ma_cross(bars, acts, 5, 20, bars["date"].iloc[25], bars["date"].iloc[-1], 1e6, full)


def test_proportional_rate_of_real_delivery_costs():
    # buy: STT 0.1% + NSE 0.00307% + SEBI 0.0001% + IPFT + stamp 0.015% + 18% GST on (NSE+SEBI+IPFT)
    rb = INDIA_PROPORTIONAL.proportional_rate(Side.BUY)
    assert rb == pytest.approx(0.001 + 0.0000307 + 0.000001 + 1e-9 + 0.00015 + 0.18 * (0.0000307 + 0.000001 + 1e-9))
