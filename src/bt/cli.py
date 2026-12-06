"""Command line.

  python -m bt run config/example_momentum.yaml     one report (6 runs: IS/OOS/full x costs on/off)
  python -m bt run-all                               every config/example_*.yaml
  python -m bt crosscheck [config/example_ma_cross.yaml]
                                                     event-driven vs vectorised on real data
"""
from __future__ import annotations

import argparse
import html
import sys
import time
from pathlib import Path

import pandas as pd

from .costs import ZERO_COSTS
from .slippage import FixedBpsSlippage, NoSlippage
from .runner import ROOT, _p, build_backtest, build_cost_model, load_config, run_experiment
from .vectorised import vectorised_ma_cross


def crosscheck(cfg: dict) -> dict:
    """Run the MA-cross config through both engines on real data and compare equity curves.

    Both engines use fractional shares and the PROPORTIONAL part of the real cost model (the
    flat ₹15.34 DP fee is excluded because the closed-form engine needs costs proportional to
    trade size). The event-driven run with integer shares and the full cost model is also
    compared, to show how much those two realism features move the result.
    """
    import duckdb

    sym = cfg["strategy"]["params"]["symbol"]
    fast, slow = cfg["strategy"]["params"]["fast"], cfg["strategy"]["params"]["slow"]
    start, end = cfg["periods"]["full"]
    slip = cfg["execution"]["slippage"]
    bps = slip.get("bps", 0.0) if slip.get("model") == "fixed_bps" else 0.0
    cash = cfg["portfolio"]["initial_cash"]
    real = build_cost_model(cfg)
    prop = real.without_flat_fees()

    con = duckdb.connect()
    bars = con.execute("SELECT * FROM read_parquet(?) WHERE symbol = ? AND date >= ? ORDER BY date",
                       [str(_p(cfg["data"]["bars"])), sym, pd.Timestamp(cfg["data"]["warmup_start"])]).df()
    acts = con.execute("SELECT * FROM read_parquet(?) WHERE symbol = ?",
                       [str(_p(cfg["data"]["corporate_actions"])), sym]).df()
    con.close()

    out = {}
    for label, cm, k in [("with proportional costs + slippage", prop, bps), ("zero costs", ZERO_COSTS, 0.0)]:
        c = dict(cfg)
        c["portfolio"] = {**cfg["portfolio"], "fractional_shares": True, "min_trade_weight": 0.0}
        bt = build_backtest(c, start, end, with_costs=True)
        bt.broker.cost_model = cm
        bt.broker.slippage = FixedBpsSlippage(k) if k else NoSlippage()
        ev = bt.run().equity_series
        vec = vectorised_ma_cross(bars, acts, fast, slow, start, end, cash, cm, slippage_bps=k)
        vec = vec.reindex(ev.index)
        rel = (ev / vec - 1).abs()
        out[label] = {"bars": len(ev), "max_rel_diff": float(rel.max()), "end_event": float(ev.iloc[-1]),
                      "end_vectorised": float(vec.iloc[-1]), "fills": len(bt.portfolio.fills)}
    # realism delta: integer shares + flat DP fee, same engine
    bt = build_backtest(cfg, start, end, with_costs=True)
    ev_int = bt.run().equity_series
    out["integer shares + full real costs (event engine only)"] = {
        "bars": len(ev_int), "end_event": float(ev_int.iloc[-1])}
    return out


def crosscheck_html(res: dict) -> str:
    rows = "".join(
        f"<tr><th>{html.escape(k)}</th><td>{v['bars']:,}</td><td>₹{v['end_event']:,.2f}</td>"
        f"<td>{'₹{:,.2f}'.format(v['end_vectorised']) if 'end_vectorised' in v else '–'}</td>"
        f"<td>{'{:.2e}'.format(v['max_rel_diff']) if 'max_rel_diff' in v else '–'}</td></tr>"
        for k, v in res.items())
    return ("<p class=note>The same strategy run through the event-driven engine and an independent closed-form "
            "vectorised engine (<code>bt/vectorised.py</code>) on real data, including real splits/bonuses and "
            "dividends. Matching curves mean signal timing, next-open fills, sizing, cash limits, costs, "
            "slippage and corporate actions agree.</p>"
            "<table><thead><tr><th>Case</th><th>Bars</th><th>End equity: event</th><th>End equity: vectorised</th>"
            f"<th>Max relative difference, any bar</th></tr></thead><tbody>{rows}</tbody></table>")


def extras_for(cfg: dict, runs: dict) -> list[tuple[str, str]]:
    cls = cfg["strategy"]["class"]
    full = runs[("full", True)]
    if cls == "MovingAverageCross":
        res = crosscheck(cfg)
        for k, v in res.items():
            print(f"  crosscheck {k}: {v}")
        return [("Cross-check: event-driven vs vectorised engine", crosscheck_html(res))]
    if cls == "CrossSectionalMomentum":
        log = pd.DataFrame(full.strategy.rebalance_log)
        if log.empty:
            return []
        sizes = log["universe_size"]
        counts = pd.Series([s for sel in log["selected"] for s in sel]).value_counts().head(15)
        last = log.iloc[-1]
        body = (f"<p class=note>{len(log)} monthly rebalances. Eligible universe (traded that day, ≥ "
                f"{cfg['strategy']['params']['lookback'] + 1} bars of history) ranged {sizes.min()}–{sizes.max()} "
                f"symbols, so it grows as newer listings (e.g. LICI, JIOFIN, ETERNAL) become eligible. "
                f"Latest selection ({pd.Timestamp(last['ts']).date()}): "
                f"<code>{', '.join(last['selected'])}</code>.</p><table><thead><tr><th>Most often held</th>"
                f"<th>Months selected</th></tr></thead><tbody>"
                + "".join(f"<tr><th>{s}</th><td>{n}</td></tr>" for s, n in counts.items()) + "</tbody></table>")
        return [("Universe and selections", body)]
    if cls == "MeanReversion":
        er = full.strategy.exit_reasons
        t = full.trades
        body = ("<table><thead><tr><th>Exit reason</th><th>Count</th></tr></thead><tbody>"
                + "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in er.items()) + "</tbody></table>")
        if len(t):
            by_sym = t.groupby("symbol")["pnl"].agg(["count", "sum"]).sort_values("sum")
            body += ("<p class=note>Worst and best symbols by total trade P&amp;L (with costs):</p><table><thead><tr>"
                     "<th>Symbol</th><th>Trades</th><th>P&amp;L</th></tr></thead><tbody>"
                     + "".join(f"<tr><th>{s}</th><td>{int(r['count'])}</td><td>₹{r['sum']:,.0f}</td></tr>"
                               for s, r in pd.concat([by_sym.head(5), by_sym.tail(5)]).iterrows())
                     + "</tbody></table>")
        return [("Path-dependent exits", body)]
    return []


def cmd_run(path: str) -> Path:
    from .report import write_report

    cfg = load_config(path)
    print(f"== {cfg['name']} ({path})")
    t0 = time.perf_counter()
    runs = run_experiment(cfg)
    extras = extras_for(cfg, runs)
    out = write_report(cfg, runs, ROOT / "reports" / cfg["name"], extras)
    print(f"  report: {out}  ({time.perf_counter() - t0:.0f}s)")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config")
    sub.add_parser("run-all")
    c = sub.add_parser("crosscheck")
    c.add_argument("config", nargs="?", default="config/example_ma_cross.yaml")
    a = ap.parse_args(argv)

    if a.cmd == "run":
        cmd_run(a.config)
    elif a.cmd == "run-all":
        for p in sorted((ROOT / "config").glob("example_*.yaml")):
            cmd_run(str(p))
    elif a.cmd == "crosscheck":
        res = crosscheck(load_config(_p(a.config)))
        for k, v in res.items():
            print(k, v)
        worst = max(v.get("max_rel_diff", 0) for v in res.values())
        print(f"worst relative difference: {worst:.2e}")
        return 0 if worst < 1e-9 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
