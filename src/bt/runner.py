"""Build a backtest from a YAML config and run it over the in-sample, out-of-sample and full
periods, each with real costs and with zero costs (to measure cost drag).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from .analytics import compute_metrics, round_trips
from .costs import ZERO_COSTS, CostModel
from .data import ParquetDataHandler
from .engine import Backtest, BacktestResult
from .execution import FILL_RULES, SimulatedBroker
from .portfolio import Portfolio
from .risk import RiskManager, make_sizer
from .slippage import NoSlippage, make_slippage
from .strategies import STRATEGIES

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["_config_path"] = str(path)
    return cfg


def _p(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def build_cost_model(cfg: dict) -> CostModel:
    c = cfg["costs"]
    return CostModel.from_yaml(_p(c["file"]), c["profile"])


def build_backtest(cfg: dict, start, end, with_costs: bool = True, data: ParquetDataHandler | None = None) -> Backtest:
    d = cfg["data"]
    if data is None:
        data = ParquetDataHandler(_p(d["bars"]), _p(d["corporate_actions"]), start=start, end=end,
                                  warmup_start=d.get("warmup_start"), symbols=d.get("symbols"))
    s = cfg["strategy"]
    strategy = STRATEGIES[s["class"]](**s.get("params", {}))
    p = cfg.get("portfolio", {})
    fractional = p.get("fractional_shares", False)
    portfolio = Portfolio(p.get("initial_cash", 1e7), sizer=make_sizer(cfg.get("sizer")),
                          risk=RiskManager.from_config(cfg.get("risk")), fractional_shares=fractional,
                          min_trade_weight=p.get("min_trade_weight", 0.0))
    ex = cfg.get("execution", {})
    broker = SimulatedBroker(
        cost_model=build_cost_model(cfg) if with_costs else ZERO_COSTS,
        slippage=make_slippage(ex.get("slippage")) if with_costs else NoSlippage(),
        fill_rule=FILL_RULES[ex.get("fill_rule", "next_open")](),
        fractional_shares=fractional,
    )
    return Backtest(data, strategy, portfolio, broker,
                    config={"start": str(pd.Timestamp(start).date()), "end": str(pd.Timestamp(end).date()),
                            "with_costs": with_costs})


@dataclass
class Run:
    period: str
    with_costs: bool
    result: BacktestResult
    metrics: dict
    trades: pd.DataFrame
    strategy: object
    seconds: float


def run_one(cfg: dict, period: str, with_costs: bool) -> Run:
    start, end = cfg["periods"][period]
    bt = build_backtest(cfg, start, end, with_costs)
    t0 = time.perf_counter()
    res = bt.run()
    secs = time.perf_counter() - t0
    trades = round_trips(res.fills, res.splits)
    rf = cfg.get("metrics", {}).get("risk_free_rate", 0.0)
    m = compute_metrics(res.equity_series, res.fills, rf_annual=rf, trades=trades,
                        gross_exposure=res.equity["gross_exposure"])
    m["dividends_received"] = float(res.dividends["amount"].sum()) if len(res.dividends) else 0.0
    m["unfilled_orders"] = len(res.unfilled)
    m["risk_limit_hits"] = len(res.risk_events)
    m["runtime_s"] = secs
    m["bars"] = len(res.equity)
    return Run(period, with_costs, res, m, trades, bt.strategy, secs)


def run_experiment(cfg: dict, periods=("full", "in_sample", "out_of_sample")) -> dict[tuple[str, bool], Run]:
    runs = {}
    for period in periods:
        for wc in (True, False):
            r = run_one(copy.deepcopy(cfg), period, wc)
            runs[(period, wc)] = r
            print(f"  {period:>14} | costs={'on ' if wc else 'off'} | CAGR {r.metrics['cagr']:+.2%} | "
                  f"Sharpe {r.metrics['sharpe']:.2f} | MaxDD {r.metrics['max_drawdown']:.1%} | "
                  f"{r.metrics['bars']} bars in {r.seconds:.1f}s")
    return runs


def load_benchmark(cfg: dict) -> pd.Series | None:
    path = cfg["data"].get("benchmark")
    if not path or not _p(path).exists():
        return None
    b = pd.read_parquet(_p(path))
    return b.set_index(pd.to_datetime(b["date"]))["close"].sort_index()
