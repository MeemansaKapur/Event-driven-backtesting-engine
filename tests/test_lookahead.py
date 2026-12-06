"""Look-ahead bias is prevented by construction. These tests try to cheat and fail."""
import numpy as np
import pandas as pd
import pytest

from bt.costs import ZERO_COSTS
from bt.data import LookAheadError, PanelDataHandler
from bt.engine import Backtest
from bt.execution import SimulatedBroker
from bt.portfolio import Portfolio
from bt.strategy import Strategy

from .conftest import make_bars


class CheatingStrategy(Strategy):
    """Tries every way a careless strategy might see the future, and records what it got."""

    def __init__(self):
        self.max_seen_ts = []
        self.future_errors = 0
        self.future_rows_seen = 0

    def on_bar(self, data):
        h = data.history("AAA", 10_000)  # "give me everything"
        self.max_seen_ts.append((data.now, h.index.max()))
        try:
            data.bar_at("AAA", data.now + pd.Timedelta(days=1))
        except LookAheadError:
            self.future_errors += 1
        # Even reaching past the public API, the store behind the view holds no future data:
        store = data._store
        future_rows = store._arr["close"][store.n_released:]
        self.future_rows_seen += int(np.isfinite(future_rows).sum())
        return []


def run(strategy, n=300):
    bars, acts = make_bars(("AAA",), n=n)
    data = PanelDataHandler(bars, acts)
    return Backtest(data, strategy, Portfolio(1e6), SimulatedBroker(ZERO_COSTS)).run()


def test_history_never_extends_past_current_bar():
    s = CheatingStrategy()
    run(s)
    assert len(s.max_seen_ts) == 300
    assert all(seen <= now for now, seen in s.max_seen_ts)
    assert all(seen == now for now, seen in s.max_seen_ts)


def test_asking_for_a_future_bar_raises():
    s = CheatingStrategy()
    run(s)
    assert s.future_errors == 300


def test_future_bars_do_not_exist_in_the_strategys_object_graph():
    s = CheatingStrategy()
    run(s)
    assert s.future_rows_seen == 0


def test_view_has_no_way_to_advance_time():
    bars, acts = make_bars(("AAA",), n=10)
    data = PanelDataHandler(bars, acts)
    data.advance()
    view = data.view()
    assert not hasattr(view, "advance")
    with pytest.raises(AttributeError):
        view.extra = 1  # __slots__: can't attach things to the view either


def test_history_arrays_are_read_only_copies():
    bars, acts = make_bars(("AAA",), n=10)
    data = PanelDataHandler(bars, acts)
    for _ in range(5):
        data.advance()
    arr = data.view().history_array("AAA", "close", 5)
    with pytest.raises(ValueError):
        arr[0] = 0.0


class PerfectForesightOnClose(Strategy):
    """Buys when today's close is above today's open: a 'signal' that only pays if you could trade
    at the open of the bar you used to compute it. With next-bar fills it can't capture that move."""

    def on_bar(self, data):
        b = data.current_bar("AAA")
        return [self.signal(data, "AAA", 1.0 if b.close > b.open else 0.0)]


def test_fills_are_always_on_a_later_bar_than_the_signal():
    res = run(PerfectForesightOnClose(), n=400)
    assert len(res.fills) > 0
    assert (res.fills["ts"] > res.fills["order_ts"]).all()


def test_end_date_truncates_source_data():
    bars, acts = make_bars(("AAA",), n=50)
    end = bars["date"].iloc[20]
    data = PanelDataHandler(bars, acts, end=end)
    n = 0
    while data.advance():
        n += 1
    assert n == 21 and data.now == end
