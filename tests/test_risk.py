import pandas as pd
import pytest

from bt.costs import ZERO_COSTS
from bt.data import PanelDataHandler
from bt.engine import Backtest
from bt.execution import SimulatedBroker
from bt.portfolio import Portfolio
from bt.risk import FixedNotionalSizer, RiskManager, VolatilityTargetSizer

from .conftest import ScriptedStrategy, make_bars


def run(script, risk, symbols=("AAA", "BBB", "CCC"), sizer=None, n=60):
    bars, acts = make_bars(symbols, n=n, gapless=True)
    dates = sorted(bars["date"].unique())
    strat = ScriptedStrategy({dates[i]: v for i, v in script.items()})
    pf = Portfolio(1e6, risk=risk, sizer=sizer, fractional_shares=True)
    res = Backtest(PanelDataHandler(bars, acts), strat, pf, SimulatedBroker(ZERO_COSTS, fractional_shares=True)).run()
    return res, pf


def test_200pct_in_one_stock_is_capped():
    res, pf = run({30: {"AAA": 2.0}}, RiskManager(max_position_weight=0.25, max_gross_exposure=1.0))
    assert any(e.rule == "max_position_weight" and e.requested == 2.0 and e.allowed == 0.25 for e in res.risk_events)
    first_fill = res.fills.iloc[0]
    eq_before = res.equity["equity"].iloc[30]
    assert first_fill["notional"] / eq_before == pytest.approx(0.25, rel=0.03)  # sized at close, filled at open


def test_gross_exposure_cap():
    res, _ = run({30: {"AAA": 0.5, "BBB": 0.5, "CCC": 0.5}}, RiskManager(max_position_weight=1.0, max_gross_exposure=0.8))
    hits = [e for e in res.risk_events if e.rule == "max_gross_exposure"]
    assert [h.allowed for h in hits] == [pytest.approx(0.3), pytest.approx(0.0)]
    assert res.equity["gross_exposure"].iloc[32] == pytest.approx(0.8, rel=0.03)


def test_cash_check_prevents_leverage():
    # Risk limits allow 150%, but a cash account can't borrow: the broker cuts buys to available cash.
    res, _ = run({30: {"AAA": 0.5, "BBB": 0.5, "CCC": 0.5}}, RiskManager(max_position_weight=1.0, max_gross_exposure=1.5))
    assert not any(e.rule == "max_gross_exposure" for e in res.risk_events)
    assert any(u.reason == "insufficient cash" for u in res.unfilled)
    assert res.equity["gross_exposure"].max() <= 1.0 + 1e-9
    assert (res.equity["cash"] >= -1e-9).all()


def test_no_short_by_default():
    res, pf = run({30: {"AAA": -0.5}}, RiskManager())
    assert len(res.fills) == 0
    assert res.risk_events[0].rule == "no_short"


def test_short_allowed_when_enabled():
    res, pf = run({30: {"AAA": -0.5}}, RiskManager(allow_short=True))
    assert res.fills["qty"].iloc[0] < 0


def test_exits_free_capacity_before_entries():
    # A full book, then a rotation: the engine processes the 0-weight exit first so the new entry fits.
    res, _ = run({30: {"AAA": 1.0}, 40: {"BBB": 1.0, "AAA": 0.0}}, RiskManager(max_gross_exposure=1.0))
    assert not any(e.rule == "max_gross_exposure" for e in res.risk_events)
    day41 = res.fills[res.fills["ts"] == res.fills["ts"].max()]
    assert set(day41["symbol"]) == {"AAA", "BBB"}
    assert day41.iloc[0]["side"] == "SELL"  # sells execute first so their cash funds the buy


def test_fixed_notional_sizer():
    res, _ = run({30: {"AAA": 1.0}}, RiskManager(), sizer=FixedNotionalSizer(100_000))
    assert res.fills["notional"].iloc[0] == pytest.approx(100_000, rel=0.03)


def test_vol_target_sizer_scales_down_volatile_stock():
    res, _ = run({30: {"AAA": 1.0}}, RiskManager(), sizer=VolatilityTargetSizer(target_vol=0.05, lookback=20))
    # synthetic vol ~24% a year -> weight ~0.05/0.24 ≈ 0.2
    w = res.fills["notional"].iloc[0] / res.equity["equity"].iloc[30]
    assert 0.1 < w < 0.35


def test_liquidity_limited_exit_keeps_working_until_flat():
    """Regression: a sell cut by the participation cap used to be cancelled, leaving an orphan
    position the strategy believed it had sold (found on real data: ADANIGREEN, Sep 2019)."""
    from bt.slippage import VolumeImpactSlippage

    bars, acts = make_bars(("AAA",), n=60, gapless=True)
    bars["volume"] = 20_000.0  # 5% cap -> at most 1,000 shares a day
    dates = sorted(bars["date"].unique())
    strat = ScriptedStrategy({dates[0]: {"AAA": 0.5}, dates[20]: {"AAA": 0.0}})
    broker = SimulatedBroker(ZERO_COSTS, VolumeImpactSlippage(max_participation=0.05))
    res = Backtest(PanelDataHandler(bars, acts), strat, Portfolio(1e6), broker).run()

    buys, sells = res.fills[res.fills["qty"] > 0], res.fills[res.fills["qty"] < 0]
    assert len(buys) > 1 and (buys["qty"] <= 1_000).all()  # entry worked over several bars
    assert len(sells) > 1 and (sells["qty"] >= -1_000).all()  # so was the exit
    assert buys["qty"].sum() == -sells["qty"].sum()
    assert res.final_positions == {}  # no orphan
    assert any(u.reason == "participation cap (carried)" for u in res.unfilled)


def test_carry_over_gives_up_after_max_bars():
    from bt.slippage import VolumeImpactSlippage

    bars, acts = make_bars(("AAA",), n=40, gapless=True)
    bars["volume"] = 1_000.0  # 50 shares a day
    dates = sorted(bars["date"].unique())
    broker = SimulatedBroker(ZERO_COSTS, VolumeImpactSlippage(max_participation=0.05), max_carry_bars=3)
    res = Backtest(PanelDataHandler(bars, acts), ScriptedStrategy({dates[0]: {"AAA": 0.5}}), Portfolio(1e6), broker).run()
    assert len(res.fills) == 4  # first attempt + 3 carries
    assert res.unfilled[-1].reason == "participation cap"  # final, not carried
