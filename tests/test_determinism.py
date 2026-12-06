"""Determinism, accounting conservation, corporate actions and the zero-cost identity."""
import numpy as np
import pandas as pd
import pytest

from bt.costs import ZERO_COSTS, CostModel
from bt.data import PanelDataHandler
from bt.engine import Backtest
from bt.execution import SimulatedBroker
from bt.portfolio import Portfolio
from bt.risk import RiskManager
from bt.slippage import VolumeImpactSlippage
from bt.strategies import CrossSectionalMomentum, MeanReversion

from .conftest import ROOT, ScriptedStrategy, make_bars

SYMS = tuple(f"S{i:02d}" for i in range(20))
INDIA = CostModel.from_yaml(ROOT / "config" / "costs_india_equity.yaml", "delivery")


def momentum_run(seed=7):
    bars, acts = make_bars(SYMS, n=500, seed=seed,
                           splits={"S03": [(300, 2.0)], "S07": [(320, 10.0)]},
                           dividends={s: [(200, 1.0), (450, 2.0)] for s in SYMS[:10]})
    data = PanelDataHandler(bars, acts, start=bars["date"].iloc[100])
    pf = Portfolio(1e7, risk=RiskManager(max_position_weight=0.25), min_trade_weight=0.01)
    broker = SimulatedBroker(INDIA, VolumeImpactSlippage())
    return Backtest(data, CrossSectionalMomentum(lookback=60, skip=5, top_n=5, gross_exposure=0.98), pf, broker).run(), bars, acts


def test_same_config_same_result():
    a, *_ = momentum_run()
    b, *_ = momentum_run()
    pd.testing.assert_frame_equal(a.equity, b.equity)
    pd.testing.assert_frame_equal(a.fills, b.fills)


def test_mean_reversion_deterministic():
    bars, acts = make_bars(SYMS, n=500, seed=3)
    def go():
        data = PanelDataHandler(bars, acts, start=bars["date"].iloc[260])
        return Backtest(data, MeanReversion(vol_long=252), Portfolio(1e7), SimulatedBroker(INDIA)).run()
    a, b = go(), go()
    pd.testing.assert_frame_equal(a.equity, b.equity)
    assert len(a.fills) > 0


def test_conservation_rebuilt_from_fills():
    """Rebuild cash and positions independently from the fill/dividend/split logs and re-mark them:
    cash + sum(qty * close) must equal reported equity on every bar."""
    res, bars, acts = momentum_run()
    closes = bars.pivot(index="date", columns="symbol", values="close")
    fills = res.fills.groupby("ts")
    divs = res.dividends.groupby("ts")["amount"].sum()
    splits = {}
    for ts, sym, ratio in res.splits:
        splits.setdefault(ts, []).append((sym, ratio))
    cash, pos, last = 1e7, {}, {}
    for ts, row in res.equity.iterrows():
        for sym, ratio in splits.get(ts, []):
            pos[sym] *= ratio
        cash += divs.get(ts, 0.0)
        if ts in fills.groups:
            for f in fills.get_group(ts).itertuples():
                cash -= f.qty * f.price + f.cost_total
                pos[f.symbol] = pos.get(f.symbol, 0.0) + f.qty
        for s in pos:
            if not np.isnan(closes.at[ts, s]):
                last[s] = closes.at[ts, s]
        equity = cash + sum(q * last[s] for s, q in pos.items())
        assert equity == pytest.approx(row["equity"], rel=1e-10)
        assert row["cash"] == pytest.approx(cash, rel=1e-10, abs=1e-6)


def test_cash_never_negative_long_only():
    res, *_ = momentum_run()
    assert (res.equity["cash"] >= -1e-6).all()


def test_costs_recorded_and_positive():
    res, *_ = momentum_run()
    assert (res.fills["cost_total"] > 0).all()
    assert (res.fills["cost_stt"] > 0).all()


def test_zero_cost_zero_slippage_equals_pure_returns():
    """Buy and hold with no costs, no slippage, no overnight gaps, fractional shares:
    equity must track the stock's own price return exactly."""
    bars, acts = make_bars(("AAA",), n=200, seed=11, gapless=True)
    dates = sorted(bars["date"].unique())
    strat = ScriptedStrategy({dates[0]: {"AAA": 1.0}})
    res = Backtest(PanelDataHandler(bars, acts), strat, Portfolio(1e6, fractional_shares=True),
                   SimulatedBroker(ZERO_COSTS, fractional_shares=True)).run()
    close = bars.set_index("date")["close"]
    np.testing.assert_allclose(res.equity_series.values, 1e6 * close.values / close.iloc[0], rtol=1e-12)


def test_split_keeps_equity_continuous_and_scales_shares():
    bars, acts = make_bars(("AAA",), n=60, seed=5, gapless=True, splits={"AAA": [(30, 2.0)]})
    dates = sorted(bars["date"].unique())
    res = Backtest(PanelDataHandler(bars, acts), ScriptedStrategy({dates[0]: {"AAA": 1.0}}),
                   Portfolio(1e6), SimulatedBroker(ZERO_COSTS)).run()
    assert res.splits == [(dates[30], "AAA", 2.0)]
    q0 = res.fills["qty"].iloc[0]
    assert res.final_positions["AAA"] == 2 * q0
    r = res.equity_series.pct_change().iloc[30]
    raw_r = bars["close"].iloc[30] / bars["close"].iloc[29] - 1
    assert raw_r < -0.4 and abs(r) < 0.1  # raw price halves; equity doesn't


def test_split_between_order_and_fill_rescales_the_order():
    bars, acts = make_bars(("AAA",), n=40, seed=6, gapless=True, splits={"AAA": [(21, 5.0)]})
    dates = sorted(bars["date"].unique())
    res = Backtest(PanelDataHandler(bars, acts), ScriptedStrategy({dates[20]: {"AAA": 0.5}}),
                   Portfolio(1e6), SimulatedBroker(ZERO_COSTS)).run()
    f = res.fills.iloc[0]
    assert f["ts"] == dates[21]
    assert f["notional"] / res.equity_series.iloc[20] == pytest.approx(0.5, rel=0.01)


def test_dividend_credited_to_holder_on_ex_date():
    bars, acts = make_bars(("AAA",), n=40, seed=8, gapless=True, dividends={"AAA": [(25, 7.0)]})
    dates = sorted(bars["date"].unique())
    res = Backtest(PanelDataHandler(bars, acts), ScriptedStrategy({dates[0]: {"AAA": 0.5}}),
                   Portfolio(1e6), SimulatedBroker(ZERO_COSTS)).run()
    q = res.fills["qty"].iloc[0]
    assert res.dividends["amount"].tolist() == [pytest.approx(q * 7.0)]
    assert res.dividends["ts"].iloc[0] == dates[25]
