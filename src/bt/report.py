"""One self-contained HTML report per run, plus CSV/JSON artefacts.

Every report records: the config, cost rates and the date they were checked, the data range
and source, and the code version (git hash, or a SHA-256 of the source tree when the folder is
not a git repository), so "which code produced this number?" always has an answer.
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import html
import io
import json
import math
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from .analytics import cost_breakdown, drawdown, monthly_returns  # noqa: E402
from .runner import ROOT, build_cost_model, load_benchmark  # noqa: E402

# Reference palette (dataviz skill): categorical slots 1-3, chrome and ink.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RED = "#ec4647"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def code_version() -> dict:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        if h.returncode == 0:
            dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
            return {"kind": "git", "id": h.stdout.strip() + ("-dirty" if dirty.strip() else "")}
    except (OSError, subprocess.SubprocessError):
        pass
    sha = hashlib.sha256()
    for f in sorted((ROOT / "src").rglob("*.py")):
        sha.update(str(f.relative_to(ROOT)).encode())
        sha.update(f.read_bytes())
    return {"kind": "sha256(src/**/*.py)", "id": sha.hexdigest()[:16]}


# ------------------------------------------------------------------------------ charts
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=144, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def equity_chart(eq_cost: pd.Series, eq_free: pd.Series, bench: pd.Series | None, split_date, title: str) -> str:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    base = eq_cost.iloc[0]
    series = [(eq_free / eq_free.iloc[0] * 100, ORANGE, "No costs, no slippage"),
              (eq_cost / base * 100, BLUE, "With costs + slippage")]
    if bench is not None:
        b = bench.reindex(eq_cost.index).ffill().dropna()
        if len(b):
            series.append((b / b.iloc[0] * 100, AQUA, "NIFTY 50 (price index)"))
    for s, c, label in series:
        ax.plot(s.index, s.values, color=c, linewidth=1.6, label=label)
    ax.set_yscale("log")
    fig.canvas.draw()
    # End labels, nudged apart vertically so close values don't overprint.
    ends = sorted(((ax.transData.transform((matplotlib.dates.date2num(s.index[-1]), s.iloc[-1]))[1], s)
                   for s, _, _ in series), key=lambda t: t[0])
    min_gap_px = 11 * fig.dpi / 72
    placed = []
    for y_px, s in ends:
        y = max(y_px, placed[-1] + min_gap_px) if placed else y_px
        placed.append(y)
        ax.annotate(f"{s.iloc[-1]:.0f}", (s.index[-1], s.iloc[-1]), xytext=(4, (y - y_px) * 72 / fig.dpi),
                    textcoords="offset points", va="center", fontsize=8, color=INK2)
    if split_date is not None:
        ax.axvline(split_date, color=AXIS, linewidth=1, linestyle="--")
        ax.text(split_date, ax.get_ylim()[1], "  out-of-sample →", va="top", fontsize=8, color=INK2)
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("Growth of 100 (log scale)", color=INK2, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    _style(ax)
    return _png(fig)


def drawdown_chart(eq: pd.Series) -> str:
    dd = drawdown(eq) * 100
    fig, ax = plt.subplots(figsize=(10, 2.4))
    ax.fill_between(dd.index, dd.values, 0, color=BLUE, alpha=0.25, linewidth=0)
    ax.plot(dd.index, dd.values, color=BLUE, linewidth=1.2)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_ylabel("Drawdown %", color=INK2, fontsize=9)
    ax.set_title("Drawdown, with costs", loc="left", fontsize=11, color=INK)
    _style(ax)
    return _png(fig)


# ------------------------------------------------------------------------------ html pieces
def _fmt(v, kind):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "–"
    if kind == "pct":
        return f"{v:+.2%}" if abs(v) < 100 else f"{v:+.0%}"
    if kind == "pct0":
        return f"{v:.2%}"
    if kind == "num":
        return f"{v:.2f}"
    if kind == "int":
        return f"{int(v):,}"
    if kind == "inr":
        return f"₹{v:,.0f}"
    return html.escape(str(v))


METRIC_ROWS = [
    ("CAGR", "cagr", "pct"), ("Total return", "total_return", "pct"), ("Annualised volatility", "ann_vol", "pct0"),
    ("Sharpe", "sharpe", "num"), ("Sortino", "sortino", "num"), ("Max drawdown", "max_drawdown", "pct0"),
    ("Max DD peak → trough", None, "dd"), ("Longest underwater (bars)", "longest_underwater_days", "int"),
    ("Calmar", "calmar", "num"), ("Turnover / year (x)", "turnover_per_year", "num"),
    ("Avg gross exposure", "avg_gross_exposure", "pct0"), ("Total costs", "total_costs", "inr"),
    ("Costs / avg equity / year", "costs_pct_avg_equity_per_year", "pct0"),
    ("Dividends + spin-off cash", "dividends_received", "inr"), ("Fills", "n_fills", "int"),
    ("Round-trip trades", "n_round_trips", "int"), ("Hit rate", "hit_rate", "pct0"),
    ("Avg win / trade (unweighted)", "avg_win_pct", "pct"), ("Avg loss / trade (unweighted)", "avg_loss_pct", "pct"),
    ("Median trade return", "median_trade_return", "pct"),
    ("Size-weighted trade return", "weighted_trade_return", "pct"),
    ("Profit factor", "profit_factor", "num"), ("Avg holding (calendar days)", "avg_holding_days", "num"),
    ("Unfilled / cut orders", "unfilled_orders", "int"), ("Risk-limit hits", "risk_limit_hits", "int"),
    ("End equity", "end_equity", "inr"),
]


def metrics_table(runs, bench_metrics: dict) -> str:
    cols = [(p, wc) for p in ("in_sample", "out_of_sample", "full") for wc in (True, False)]
    head = "".join(f"<th>{p.replace('_', '-')}<br><span class=sub>{'costs' if wc else 'no costs'}</span></th>"
                   for p, wc in cols)
    head += "".join(f"<th>NIFTY 50<br><span class=sub>{p.replace('_', '-')}</span></th>" for p in bench_metrics)
    rows = []
    for label, key, kind in METRIC_ROWS:
        cells = []
        for c in cols:
            m = runs[c].metrics
            v = f"{m['max_dd_peak']}<br>→ {m['max_dd_trough']}" if kind == "dd" else _fmt(m.get(key), kind)
            cells.append(f"<td>{v}</td>")
        for p, bm in bench_metrics.items():
            if kind == "dd":
                v = f"{bm['max_dd_peak']}<br>→ {bm['max_dd_trough']}"
            elif key in ("cagr", "total_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar",
                         "longest_underwater_days"):
                v = _fmt(bm.get(key), kind)
            else:
                v = "–"
            cells.append(f"<td>{v}</td>")
        rows.append(f"<tr><th>{label}</th>{''.join(cells)}</tr>")
    return f"<table class=metrics><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _cell_color(v: float) -> str:
    if v is None or math.isnan(v):
        return "transparent"
    t = min(abs(v) / 0.10, 1.0)  # saturate at ±10% a month
    base = (0x25, 0x7d, 0xe0) if v > 0 else (0xec, 0x46, 0x47)
    mid = (0xef, 0xef, 0xef)
    rgb = tuple(round(m + (b - m) * t * 0.55) for m, b in zip(mid, base))
    return "#%02x%02x%02x" % rgb


def monthly_table(eq: pd.Series) -> str:
    t = monthly_returns(eq)
    head = "".join(f"<th>{c}</th>" for c in t.columns)
    body = []
    for y, row in t.iterrows():
        tds = "".join(
            f"<td style='background:{_cell_color(v)}'{' class=yr' if c == 'Year' else ''}>"
            f"{'' if pd.isna(v) else f'{v:+.1%}'}</td>" for c, v in row.items())
        body.append(f"<tr><th>{y}</th>{tds}</tr>")
    return f"<table class=monthly><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def cost_table(fills: pd.DataFrame, cost_model) -> str:
    cb = cost_breakdown(fills)
    if cb.empty:
        return "<p>No fills.</p>"
    total = cb["total"]
    turnover = fills["notional"].sum()
    labels = {"brokerage": "Brokerage", "stt": "STT", "exchange": "NSE transaction charges",
              "sebi": "SEBI turnover fee", "ipft": "NSE IPFT", "stamp": "Stamp duty (buy)",
              "gst": "GST (18%)", "dp": "DP charges (sell)", "total": "Total"}
    rows = "".join(
        f"<tr{' class=total' if k == 'total' else ''}><th>{labels[k]}</th><td>₹{v:,.0f}</td>"
        f"<td>{v / total:.1%}</td><td>{v / turnover * 1e4:.2f}</td></tr>" for k, v in cb.items())
    return (f"<table class=costs><thead><tr><th>Line</th><th>Amount</th><th>Share</th><th>bps of turnover</th>"
            f"</tr></thead><tbody>{rows}</tbody></table><p class=note>Traded value ₹{turnover:,.0f}. "
            f"Rates from <code>{html.escape(str(cost_model.source))}</code>, checked {cost_model.checked_on}.</p>")


CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;background:#f9f9f9;margin:0}
main{max-width:1180px;margin:0 auto;padding:32px 24px 64px}
h1{font-size:24px;margin:0 0 4px} h2{font-size:17px;margin:36px 0 10px;border-bottom:1px solid #e7e7e7;padding-bottom:6px}
.lede{color:#666;margin:0 0 20px;max-width:900px;line-height:1.5}
.card{background:#fff;border:1px solid rgba(11,11,11,.1);border-radius:8px;padding:16px;margin:12px 0;overflow-x:auto}
table{border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{padding:5px 9px;border-bottom:1px solid #eee;text-align:right;white-space:nowrap}
thead th{color:#666;font-weight:600;vertical-align:bottom} tbody th{text-align:left;font-weight:500;color:#333}
.sub{font-weight:400;color:#999;font-size:11px}
table.metrics td:nth-child(2n+1){background:#fbfbfb}
table.monthly td{min-width:46px} td.yr{font-weight:600}
tr.total th,tr.total td{font-weight:700;border-top:2px solid #c2c2c2}
.note{color:#666;font-size:12.5px;line-height:1.5} code{font-size:12px;background:#f1f1f1;padding:1px 4px;border-radius:3px}
.kpis{display:flex;gap:12px;flex-wrap:wrap}
.kpi{background:#fff;border:1px solid rgba(11,11,11,.1);border-radius:8px;padding:12px 16px;min-width:150px}
.kpi .v{font-size:22px;font-weight:600} .kpi .l{color:#666;font-size:12px}
img{max-width:100%} pre{font-size:11.5px;background:#fff;border:1px solid #eee;padding:12px;overflow-x:auto}
ul.caveats li{margin:4px 0;line-height:1.5;font-size:13.5px}
"""


def write_report(cfg: dict, runs: dict, out_dir: Path, extra_sections: list[tuple[str, str]] | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    full_c, full_f = runs[("full", True)], runs[("full", False)]
    is_c, is_f = runs[("in_sample", True)], runs[("in_sample", False)]
    oos_c, oos_f = runs[("out_of_sample", True)], runs[("out_of_sample", False)]
    cost_model = build_cost_model(cfg)
    version = code_version()
    bench = load_benchmark(cfg)
    fetch_log_p = ROOT / "data" / "fetch_log.json"
    fetch_log = json.loads(fetch_log_p.read_text()) if fetch_log_p.exists() else {}

    from .analytics import compute_metrics

    bench_metrics = {}
    if bench is not None:
        for p in ("in_sample", "out_of_sample", "full"):
            s, e = cfg["periods"][p]
            b = bench[(bench.index >= pd.Timestamp(s)) & (bench.index <= pd.Timestamp(e))]
            if len(b) > 2:
                bench_metrics[p] = compute_metrics(b)

    drag = {p: runs[(p, False)].metrics["cagr"] - runs[(p, True)].metrics["cagr"]
            for p in ("in_sample", "out_of_sample", "full")}

    # ---- artefacts
    full_c.result.fills.to_csv(out_dir / "fills.csv", index=False)
    full_c.trades.to_csv(out_dir / "trades.csv", index=False)
    full_c.result.equity.to_csv(out_dir / "equity_with_costs.csv")
    full_f.result.equity.to_csv(out_dir / "equity_no_costs.csv")
    metrics_json = {f"{p}|{'costs' if wc else 'no_costs'}": r.metrics for (p, wc), r in runs.items()}
    metrics_json["benchmark"] = bench_metrics
    metrics_json["cost_drag_cagr"] = drag
    metrics_json["code_version"] = version
    (out_dir / "metrics.json").write_text(json.dumps(metrics_json, indent=2, default=str))
    cfg_clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    (out_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg_clean, sort_keys=False))

    split = pd.Timestamp(cfg["periods"]["out_of_sample"][0])
    eq_png = equity_chart(full_c.result.equity_series, full_f.result.equity_series, bench, split,
                          "Equity, full period: with vs without costs")
    dd_png = drawdown_chart(full_c.result.equity_series)

    data_first = full_c.result.equity.index.min().date()
    data_last = full_c.result.equity.index.max().date()
    kp = full_c.metrics
    kpis = "".join(f"<div class=kpi><div class=v>{v}</div><div class=l>{l}</div></div>" for l, v in [
        ("CAGR, with costs (full)", f"{kp['cagr']:+.2%}"),
        ("Sharpe, with costs (full)", f"{kp['sharpe']:.2f}"),
        ("Max drawdown (full)", f"{kp['max_drawdown']:.1%}"),
        ("Out-of-sample CAGR, with costs", f"{oos_c.metrics['cagr']:+.2%}"),
        ("Cost + slippage drag (CAGR, full)", f"{drag['full']:.2%} / yr"),
    ])

    missing = fetch_log.get("missing", [])
    dq_p = ROOT / "data" / "data_quality.json"
    dq = json.loads(dq_p.read_text()) if dq_p.exists() else {}
    corr = "; ".join(f"{c['symbol']} {c['type']} {c['date']}" for c in dq.get("corrections_applied", []))
    caveats = [
        "<b>Survivorship bias is reduced, not removed.</b> The free data source (Yahoo Finance) drops delisted "
        f"symbols. Requested but unavailable: <code>{', '.join(missing) or 'none'}</code>. Former index members "
        "that are still listed (e.g. YESBANK, ZEEL, VEDL, IDEA) are included, and the universe is built per date "
        "from bars that exist on that date. Results for multi-stock strategies are still biased upward.",
        "<b>Corporate actions.</b> Fills and share counts use as-traded prices; splits/bonuses rescale positions "
        "and open orders on the ex-date; cash dividends are credited on the ex-date. Signals use the total-return "
        "adjusted close. Yahoo folds some non-split events (e.g. demergers) into its history, so for those "
        "names early 'as-traded' prices differ from the exchange print.",
        f"<b>Data corrections.</b> A scan for one-day moves over 30% with no corporate action on record found "
        f"source errors, fixed with cited sources in <code>config/data_corrections.yaml</code>: {corr or 'none'}. "
        f"{len(dq.get('large_moves_reviewed_as_real', []))} other flagged moves were reviewed and judged real "
        f"(e.g. YESBANK 2020); {len(dq.get('large_moves_unreviewed', []))} remain unreviewed.",
        f"<b>Costs</b> use today's rates (checked {cost_model.checked_on}) for the whole history. STT/stamp "
        "duty are not rounded to the rupee as on a real contract note.",
        "<b>Sharpe and Sortino use a risk-free rate of "
        f"{cfg.get('metrics', {}).get('risk_free_rate', 0.0):.1%}</b>. Indian T-bills yielded well above zero "
        "over this period, so these ratios flatter the strategy relative to holding cash.",
        "<b>The benchmark is the NIFTY 50 price index</b> (no dividends, no costs). A total-return index would "
        "be about 1–1.5 percentage points a year higher.",
        "<b>Out-of-sample means the parameters were fixed before looking at that period.</b> The bundled "
        "parameters are textbook defaults, not tuned on this data.",
    ]

    s_params = html.escape(json.dumps(cfg["strategy"].get("params", {})))
    run_meta = (f"<p class=note>Data {data_first} → {data_last} (trading starts {cfg['periods']['full'][0]}, warm-up "
                f"from {cfg['data'].get('warmup_start')}). Source: {html.escape(fetch_log.get('source', 'n/a'))}, "
                f"fetched {fetch_log.get('fetched_at', 'n/a')}. Code version ({version['kind']}): "
                f"<code>{version['id']}</code>. Generated {dt.datetime.now().isoformat(timespec='seconds')}. "
                f"Event-driven runtime, full period with costs: {full_c.seconds:.1f}s for "
                f"{full_c.metrics['bars']:,} bars.</p>")

    extra = "".join(f"<h2>{t}</h2><div class=card>{body}</div>" for t, body in (extra_sections or []))

    doc = f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>{html.escape(cfg['name'])}: backtest report</title><style>{CSS}</style></head><body><main>
<h1>{html.escape(cfg['name'])}</h1>
<p class=lede>{html.escape(cfg.get('description', ''))}<br>Strategy <code>{cfg['strategy']['class']}</code> {s_params}.
Real NSE daily data, next-open fills, Indian delivery costs line by line. This is a research tool's output, not a
claim that the strategy is worth trading.</p>
<div class=kpis>{kpis}</div>
{run_meta}
<h2>Equity curve</h2><div class=card><img alt="Equity curve with and without costs, log scale" src="data:image/png;base64,{eq_png}">
<img alt="Drawdown chart" src="data:image/png;base64,{dd_png}"></div>
<h2>Metrics: in-sample vs out-of-sample, with vs without costs</h2>
<div class=card>{metrics_table(runs, bench_metrics)}
<p class=note>"No costs" removes both transaction costs and slippage. Each period is a separate run starting from
₹{cfg['portfolio']['initial_cash']:,.0f} with warm-up history available, so in-sample and out-of-sample don't share
positions. CAGR uses 252 trading days per year. Cost + slippage drag on CAGR: in-sample {drag['in_sample']:.2%},
out-of-sample {drag['out_of_sample']:.2%}, full {drag['full']:.2%} per year.</p></div>
<h2>Transaction-cost breakdown (full period)</h2><div class=card>{cost_table(full_c.result.fills, cost_model)}</div>
<h2>Monthly returns, with costs (full period)</h2><div class=card>{monthly_table(full_c.result.equity_series)}</div>
{extra}
<h2>Data and method caveats</h2><div class=card><ul class=caveats>{''.join(f'<li>{c}</li>' for c in caveats)}</ul></div>
<h2>Config used</h2><div class=card><pre>{html.escape(yaml.safe_dump(cfg_clean, sort_keys=False))}</pre>
<p class=note>Artefacts in this folder: fills.csv (every fill with its cost lines), trades.csv (FIFO round trips),
equity_with_costs.csv, equity_no_costs.csv, metrics.json, config_used.yaml.</p></div>
</main></body></html>"""
    path = out_dir / "report.html"
    path.write_text(doc)
    return path
