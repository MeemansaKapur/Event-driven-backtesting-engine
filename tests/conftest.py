from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bt.strategy import Strategy

ROOT = Path(__file__).resolve().parents[1]
REAL_BARS = ROOT / "data" / "bars.parquet"
REAL_ACTIONS = ROOT / "data" / "corporate_actions.parquet"


def make_bars(symbols=("AAA",), n=400, seed=0, splits=None, dividends=None, start="2020-01-01",
              gapless=False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic as-traded bars with real-looking corporate actions.

    splits    : {symbol: [(bar_index, ratio)]}
    dividends : {symbol: [(bar_index, amount_per_as_traded_share)]}
    gapless   : open_t == close_{t-1} (no overnight gaps)
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    rows, acts = [], []
    for s in symbols:
        r = rng.normal(0.0004, 0.015, n)
        P = 100 * np.exp(np.cumsum(r))  # split-adjusted, ex-dividend economic price
        gap = np.zeros(n) if gapless else rng.normal(0, 0.004, n)
        O = np.empty(n)
        O[0] = P[0]
        O[1:] = P[:-1] * np.exp(gap[1:])
        F = np.ones(n)
        for i, ratio in (splits or {}).get(s, []):
            F[:i] *= ratio
            acts.append({"date": dates[i], "symbol": s, "action": "split", "value": float(ratio)})
        adj = P.copy()
        for i, amt in (dividends or {}).get(s, []):
            acts.append({"date": dates[i], "symbol": s, "action": "dividend", "value": float(amt)})
            adj[:i] *= 1 - (amt / F[i]) / P[i - 1]
        vol = rng.integers(100_000, 1_000_000, n).astype(float)
        rows.append(pd.DataFrame({
            "date": dates, "symbol": s, "open": O * F, "high": np.maximum(O, P) * F * 1.005,
            "low": np.minimum(O, P) * F * 0.995, "close": P * F, "volume": vol / F, "adj_close": adj}))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(acts, columns=["date", "symbol", "action", "value"])


class ScriptedStrategy(Strategy):
    """Emits pre-set target weights on pre-set dates (for hand-calculated tests)."""

    name = "scripted"

    def __init__(self, script: dict):
        self._script = {pd.Timestamp(k): v for k, v in script.items()}

    def on_bar(self, data):
        return [self.signal(data, s, w) for s, w in self._script.get(data.now, {}).items()]


@pytest.fixture
def real_data_available():
    if not REAL_BARS.exists():
        pytest.skip("real data not downloaded (run scripts/fetch_data.py)")
    return REAL_BARS, REAL_ACTIONS
