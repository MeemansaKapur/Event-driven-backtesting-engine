import importlib.util

import pandas as pd
import pytest

from bt.costs import ZERO_COSTS
from bt.data import PanelDataHandler
from bt.engine import Backtest
from bt.execution import SimulatedBroker
from bt.portfolio import Portfolio

from .conftest import ROOT, ScriptedStrategy, make_bars

spec = importlib.util.spec_from_file_location("clean_data", ROOT / "scripts" / "clean_data.py")
clean_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clean_data)


def bars_with_gap(drop=0.6, at=30):
    bars, acts = make_bars(("AAA",), n=60, seed=2, gapless=True)
    bars["split_factor"] = 1.0
    bars.loc[at:, ["open", "high", "low", "close", "adj_close"]] *= 1 - drop
    return bars, acts


def test_scan_flags_unexplained_jump():
    bars, acts = bars_with_gap()
    flags = clean_data.scan(bars, acts)
    assert [f["date"] for f in flags] == [str(bars["date"].iloc[30].date())]


def test_spinoff_correction_removes_false_crash_and_pays_holder():
    bars, acts = bars_with_gap()
    d = bars["date"].iloc[30]
    clean, cacts, applied = clean_data.apply_corrections(bars, acts, [{"symbol": "AAA", "type": "spinoff", "date": d}])
    assert clean_data.scan(clean, cacts) == []  # adj_close no longer crashes
    value = applied[0]["value_per_share"]
    assert value == pytest.approx(bars["close"].iloc[29] - bars["open"].iloc[30], abs=1e-3)

    dates = sorted(clean["date"].unique())
    res = Backtest(PanelDataHandler(clean, cacts), ScriptedStrategy({dates[0]: {"AAA": 0.5}}),
                   Portfolio(1e6), SimulatedBroker(ZERO_COSTS)).run()
    q = res.fills["qty"].iloc[0]
    sp = res.dividends[res.dividends["kind"] == "spinoff"]
    assert sp["amount"].iloc[0] == pytest.approx(q * value, rel=1e-6)
    # no false 30% loss in equity on the ex-date
    assert abs(res.equity_series.pct_change().iloc[30]) < 0.05


def test_rescale_before_fixes_unapplied_split():
    bars, acts = bars_with_gap(drop=1 - 1 / 1.5)  # looks like a 1.5 split nobody applied
    d = bars["date"].iloc[30]
    clean, cacts, _ = clean_data.apply_corrections(bars, acts, [{"symbol": "AAA", "type": "rescale_before", "date": d, "factor": 1.5}])
    assert clean_data.scan(clean, cacts) == []
    assert clean["volume"].iloc[0] == pytest.approx(bars["volume"].iloc[0] * 1.5)


def test_drop_before():
    bars, acts = bars_with_gap()
    d = bars["date"].iloc[30]
    clean, cacts, applied = clean_data.apply_corrections(bars, acts, [{"symbol": "AAA", "type": "drop_before", "date": d}])
    assert clean["date"].min() == d and applied[0]["rows_dropped"] == 30
