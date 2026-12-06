"""Apply config/data_corrections.yaml to the raw download and run a data-quality scan.

  data/raw/bars.parquet, data/raw/corporate_actions.parquet   (written by fetch_data.py, never edited)
      -> data/bars.parquet, data/corporate_actions.parquet     (what the backtester reads)
      -> data/data_quality.json                                (corrections applied + remaining flags)

Usage: python scripts/clean_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRICE = ["open", "high", "low", "close"]


def apply_corrections(bars: pd.DataFrame, actions: pd.DataFrame, corrections: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    bars, actions = bars.copy(), actions.copy()
    applied = []
    for c in corrections:
        sym, date = c["symbol"], pd.Timestamp(c["date"])
        m = bars["symbol"] == sym
        if not m.any():
            continue
        if c["type"] == "rescale_before":
            sel = m & (bars["date"] < date)
            f = float(c["factor"])
            bars.loc[sel, PRICE + ["adj_close"]] /= f
            bars.loc[sel, "volume"] = (bars.loc[sel, "volume"] * f).round()
            bars.loc[sel, "split_factor"] /= f
            applied.append({**c, "rows_changed": int(sel.sum())})
        elif c["type"] == "spinoff":
            s = bars[m].sort_values("date").reset_index()
            i = s.index[s["date"] == date]
            if len(i) == 0:
                raise ValueError(f"{sym}: no bar on spin-off date {date.date()}")
            i = i[0]
            prev_close, ex_open = s.at[i - 1, "close"], s.at[i, "open"]
            value = prev_close - ex_open
            factor = ex_open / prev_close
            sel = m & (bars["date"] < date)
            bars.loc[sel, "adj_close"] *= factor
            actions = pd.concat([actions, pd.DataFrame([{"date": date, "symbol": sym, "action": "spinoff", "value": value}])],
                                ignore_index=True)
            applied.append({**c, "value_per_share": round(float(value), 4), "prev_close": float(prev_close),
                            "ex_open": float(ex_open), "adj_factor": float(factor)})
        elif c["type"] == "drop_before":
            sel = m & (bars["date"] < date)
            bars = bars[~sel]
            actions = actions[~((actions["symbol"] == sym) & (actions["date"] < date))]
            applied.append({**c, "rows_dropped": int(sel.sum())})
        else:
            raise ValueError(f"unknown correction type {c['type']}")
    return bars.reset_index(drop=True), actions.reset_index(drop=True), applied


def scan(bars: pd.DataFrame, actions: pd.DataFrame, threshold: float = 0.30) -> list[dict]:
    """One-day adjusted moves beyond `threshold` that no corporate action explains."""
    b = bars.sort_values(["symbol", "date"]).copy()
    b["ret"] = b.groupby("symbol")["adj_close"].pct_change()
    flagged = b[b["ret"].abs() > threshold]
    acts = set(zip(actions["symbol"], pd.to_datetime(actions["date"])))
    return [{"symbol": r.symbol, "date": str(r.date.date()), "adj_return": round(float(r.ret), 4)}
            for r in flagged.itertuples() if (r.symbol, r.date) not in acts]


def main() -> None:
    raw = DATA / "raw"
    bars = pd.read_parquet(raw / "bars.parquet")
    actions = pd.read_parquet(raw / "corporate_actions.parquet")
    bars["date"] = pd.to_datetime(bars["date"])
    actions["date"] = pd.to_datetime(actions["date"])
    cfg = yaml.safe_load((ROOT / "config" / "data_corrections.yaml").read_text())

    clean, clean_actions, applied = apply_corrections(bars, actions, cfg["corrections"])
    clean.to_parquet(DATA / "bars.parquet", index=False)
    clean_actions.to_parquet(DATA / "corporate_actions.parquet", index=False)

    reviewed = {(r["symbol"], str(pd.Timestamp(d).date())) for r in cfg.get("reviewed_real_moves", []) for d in r["dates"]}
    flags = scan(clean, clean_actions)
    report = {
        "corrections_applied": applied,
        "large_moves_reviewed_as_real": [f for f in flags if (f["symbol"], f["date"]) in reviewed],
        "large_moves_unreviewed": [f for f in flags if (f["symbol"], f["date"]) not in reviewed],
        "raw_flags_before_corrections": len(scan(bars, actions)),
    }
    (DATA / "data_quality.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"applied {len(applied)} corrections; {len(flags)} large moves remain "
          f"({len(report['large_moves_unreviewed'])} unreviewed)")
    for f in report["large_moves_unreviewed"]:
        print("  UNREVIEWED:", f)


if __name__ == "__main__":
    main()
