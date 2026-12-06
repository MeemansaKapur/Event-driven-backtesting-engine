# Event-Driven Backtesting Engine (NSE equities)

A research tool, not a strategy. A quant writes a strategy as a small Python class and gets
back a realistic simulation of how it would have traded on real NSE history. The simulation
fills orders on the next bar, charges Indian transaction costs line by line, handles splits,
bonuses, dividends and demergers, and produces a reproducible HTML report.

The goal is **honest numbers**:

- Future data cannot leak into a decision; the design makes it impossible.
- Costs come from a cited source, with the date they were checked.
- An independent vectorised engine reproduces the event-driven equity curve to 2 × 10⁻¹³.
- The reports say plainly when a strategy loses money.

```
python backtest.py run-all        # 3 strategies x {in-sample, out-of-sample, full} x {costs, no costs} -> reports/
python backtest.py crosscheck     # event-driven vs vectorised engine on real RELIANCE data
python -m pytest                  # 66 tests, ~1.3 s
```

---

## Results on real data (Jan 2015 – Dec 2026)

**Data:**
- 358,845 daily bars for 112 NSE symbols, 1 Jan 2013 – 4 Dec 2026, from Yahoo Finance. 2013–14 is warm-up history only.
- Trading runs from 1 Jan 2015 to 4 Dec 2026.
- In-sample is 2015–2021; out-of-sample is 2022 – Dec 2026.
- Each period is a separate run from fresh capital.

**Execution and costs:**
- Fills at the next open, in whole shares.
- Zerodha delivery charges.
- Slippage: 5 bps fixed for the MA cross; volume-based impact with a 5% participation cap for the multi-stock strategies.
- "No costs" removes both charges and slippage.

| Strategy | Period | CAGR with costs | CAGR no costs | **Cost drag** | Sharpe (rf 0) | Max DD | Turnover/yr |
|---|---|---|---|---|---|---|---|
| **MA cross 50/200**, RELIANCE | in-sample | +11.94% | +12.17% | 0.23%/yr | 0.57 | −45.7% | 1.3× |
| | out-of-sample | +1.10% | +1.37% | 0.27%/yr | 0.15 | −25.1% | 1.6× |
| **12-1 momentum**, top 10 of ~110 | in-sample | +24.88% | +25.81% | 0.92%/yr | 1.09 | −42.4% | 7.0× |
| | out-of-sample | +20.45% | +21.68% | 1.24%/yr | 0.92 | −36.8% | 7.0× |
| **Mean reversion** + vol filter | in-sample | **−5.03%** | −0.55% | **4.48%/yr** | −0.27 | −56.9% | 31× |
| | out-of-sample | **−2.35%** | +2.08% | **4.42%/yr** | −0.10 | −25.9% | 29× |
| NIFTY 50 price index (benchmark) | in-sample / out-of-sample | +11.23% / +8.14% | – | – | 0.69 / 0.63 | −38.4% / −16.5% | – |

How to read this honestly:

- **Mean reversion loses money once costs are counted.** Without costs it roughly breaks
  even. It trades about 30 times its capital a year, and at ~24 bps per round trip that costs
  3.4% of equity a year. This is the textbook case of a strategy that only works with zero
  costs. The cost model is what shows it.
- **The MA cross underperformed the index out-of-sample** (+1.1% vs +8.1% a year).
- **Momentum looks strong, but the number is biased upward by survivorship.** Yahoo has
  dropped every delisted name we asked for (see below). Momentum has also been in a ~30%
  drawdown since July 2024. Treat its Sharpe of ~1 as an upper bound, not a forecast.
- **STT is ~90% of all costs** for delivery trades: 10 bps a side out of ~11.9. Brokerage is ₹0
  at Zerodha. That is why turnover, not brokerage, decides cost drag in India.

Full reports, with equity and drawdown charts, monthly returns, the cost breakdown, trade lists
and the config, are in [reports/](reports/).

---

## Architecture

```
                      ┌──────────────────────────────────────────────┐
                      │                 Event queue                  │
                      └──────────────────────────────────────────────┘
                        ▲            ▲             ▲             ▲
            MarketEvent │  Signal    │  Order      │   Fill      │
 ┌──────────────┐   ┌───┴──────┐  ┌──┴────────┐  ┌─┴──────────┐  │
 │ DataHandler  │──►│ Strategy │─►│ Portfolio │─►│ Simulated  │──┘
 │ releases one │   │ (target  │  │ + Sizer   │  │ Broker     │
 │ bar at a time│   │ weights) │  │ + Risk    │  │ fill rule, │
 └──────────────┘   └──────────┘  └─────┬─────┘  │ slippage,  │
                                        │        │ costs      │
                                        ▼        └────────────┘
                              Analytics / HTML report
```

Per bar *t*, in this order ([src/bt/engine.py](src/bt/engine.py)):

1. **Corporate actions** with ex-date *t* are applied. Splits and bonuses rescale positions
   *and open orders*. Dividends and demerger value are credited as cash.
2. **Orders from earlier bars fill** at bar *t*'s open: sells first, so their cash funds the buys.
3. **Mark to market** at bar *t*'s close.
4. **`MarketEvent(t)`** goes to the Strategy, which emits `SignalEvent`s (target weights). The
   Portfolio sizes them, the RiskManager clips them, and the resulting `OrderEvent`s go to the
   broker's book. They can fill at *t+1* at the earliest.

| Module | Role |
|---|---|
| [events.py](src/bt/events.py) | Frozen event dataclasses; `CostBreakdown` |
| [data.py](src/bt/data.py) | `ParquetDataHandler` (reads Parquet via DuckDB), `BarStore`, read-only `MarketView` |
| [strategy.py](src/bt/strategy.py), [strategies/](src/bt/strategies/) | `Strategy` base class; MA cross, momentum, mean reversion |
| [portfolio.py](src/bt/portfolio.py) | Signals → orders, fills → cash/positions, corporate actions, MTM |
| [risk.py](src/bt/risk.py) | Sizers (target weight, fixed notional, volatility target); `RiskManager` |
| [execution.py](src/bt/execution.py) | `SimulatedBroker`, `NextOpen` / `NextClose` fill rules, carry-over of unfilled remainders |
| [costs.py](src/bt/costs.py), [slippage.py](src/bt/slippage.py) | Cost model; fixed-bps / spread / volume-impact slippage |
| [vectorised.py](src/bt/vectorised.py) | Independent closed-form engine used only for cross-checking |
| [analytics.py](src/bt/analytics.py), [report.py](src/bt/report.py) | Metrics, FIFO round trips, HTML report |

**Strategy vs Portfolio.** The strategy says *what* it wants ("10% in each of these 10
names"). The portfolio and risk manager decide *how much* (cash, whole shares, position and
gross limits). One strategy can be tested under different sizing rules without touching its
code, and risk rules apply to every strategy the same way.

| Pattern | Where | Why |
|---|---|---|
| Strategy pattern | `Strategy`, `SlippageModel`, `PositionSizer`, `FillRule` | Swap behaviour without changing the engine |
| Event bus | `Backtest._drain` | Components never call each other, so each is testable alone |
| Template method | `Strategy.on_bar` | The quant writes one method; the framework does the rest |
| Immutable value objects | Events, `CostModel`, `Bar` | Safe to log, replay and compare |
| Dependency injection | `Backtest.__init__` | Tests inject 5 hand-made bars and fake strategies |

---

## Avoiding the biases that make backtests lie

| Bias | How this design prevents it | Proven by |
|---|---|---|
| **Look-ahead** | Strategies get a `MarketView` over a `BarStore` that starts empty and is filled one row per `advance()`. Future bars aren't hidden; they don't exist anywhere the strategy can reach. Fills happen on a *later* bar than the signal. Month-end rebalancing uses the *first* bar of the new month, because "last trading day of the month" needs tomorrow's date. | [test_lookahead.py](tests/test_lookahead.py): a cheating strategy asks for all history, requests a future bar, and even reaches into the private store. It sees no future rows. |
| **Survivorship** | The universe is built per date from bars that exist that day. Former index members that are still listed are included (YESBANK, ZEEL, VEDL, IDEA, …), and delisted names are *requested* so the gap is measured, not assumed. | `data/fetch_log.json`: HDFC, TATAMOTORS (pre-demerger), DHFL, INFRATEL, MINDTREE, TATAMTRDVR, IBULHSGFIN, CAIRN and PEL are unavailable from Yahoo. **The bias is reduced, not removed.** |
| **Corporate actions** | Fills and share counts use **as-traded** prices, rebuilt from Yahoo's split-adjusted series. Splits are applied as events. Signals use the total-return adjusted close. | `test_split_*`, `test_dividend_*`, and the vectorised cross-check on real RELIANCE data, held through its Sep 2017 1:1 bonus and 9 dividends |
| **Unrealistic execution** | Next-open fills, slippage, participation cap, cash check including costs, whole shares | [test_mini_backtest.py](tests/test_mini_backtest.py): an order is cut from 100 to 97 shares because cash + costs didn't cover it |
| **Overfitting** | Bundled parameters are textbook defaults, not tuned. In-sample and out-of-sample are separate runs, reported side by side. | Reports |

### Data problems found and fixed

A scan for one-day moves over 30% with no corporate action on record
([scripts/clean_data.py](scripts/clean_data.py)) found three errors in the free data source.
Each was checked against news or exchange sources and fixed in
[config/data_corrections.yaml](config/data_corrections.yaml), with citations. The raw download
in `data/raw/` is never edited.

- **TRENT.** Yahoo records the 4 Jun 2026 1:2 bonus correctly, but its history before
  1 Jan 2026 was never adjusted for it. That produced a false −33% day on 1 Jan 2026.
- **VEDL.** The 30 Apr 2026 demerger appears as a −65% crash. It is now modelled as a spin-off:
  holders are credited the value discovered in the special pre-open session, ₹484.10 a share.
- **ADANIENT.** The June 2015 demerger is only partly adjusted, with a bad opening print of
  ₹312 against a close of ₹59.80. History before the demerger is dropped.

The other 20 flagged moves (YESBANK 2020, the PSU-bank recapitalisation rally of 25 Oct 2017,
and others) were reviewed one by one and judged real. They are listed by date in the same file.

---

## Transaction costs (India, delivery)

Every rate is in [config/costs_india_equity.yaml](config/costs_india_equity.yaml), as a
fraction (0.001 = 0.1%). The source is the [Zerodha charges page](https://zerodha.com/charges/),
**checked 7 Dec 2026**.

| Line | Rate | ₹1,00,000 buy | ₹1,00,000 sell |
|---|---|---|---|
| Brokerage (delivery) | ₹0 | 0.00 | 0.00 |
| STT | 0.1% buy and sell | 100.00 | 100.00 |
| NSE transaction charge | 0.00307% | 3.07 | 3.07 |
| SEBI turnover fee | ₹10 / crore | 0.10 | 0.10 |
| NSE IPFT | ₹0.01 / crore | 0.0001 | 0.0001 |
| Stamp duty | 0.015%, buy only | 15.00 | – |
| GST | 18% on brokerage + exchange + SEBI + IPFT | 0.57 | 0.57 |
| DP charge | ₹15.34 per scrip per sell day, GST included | – | 15.34 |
| **Total** | | **118.74** | **119.08** |

These hand calculations are asserted in [test_costs.py](tests/test_costs.py). A round trip
costs ~23.8 bps. Every fill in `reports/*/fills.csv` carries its own cost lines, so simulated
costs can be reconciled against a real contract note.

Known simplifications:
- Today's rates are applied to all history.
- STT and stamp duty are not rounded to the rupee.
- NSE circular NSE/FA/73061 (Feb 2026), which revised the transaction and IPFT charges, could
  not be downloaded, so the NSE rate is the one the broker publishes.

An intraday profile (brokerage capped at ₹20 per order, 0.025% STT on sells) is also included.

---

## Testing: 66 tests

| Test file | What it proves |
|---|---|
| [test_mini_backtest.py](tests/test_mini_backtest.py) | A 5-bar, 1-trade backtest worked out on paper (in the docstring) matches to 1e-9: cash cut, costs, equity path, trade P&L |
| [test_lookahead.py](tests/test_lookahead.py) | Strategies cannot see future bars; fills are always on a later bar than the signal |
| [test_vectorised_equality.py](tests/test_vectorised_equality.py) | **Differential test.** The event-driven engine equals an independent closed-form engine to rtol 1e-9. 18 combinations (3 seeds × 3 cost/slippage settings × 2 parameter pairs) on synthetic data with splits and dividends, plus real RELIANCE data |
| [test_costs.py](tests/test_costs.py) | Breakdowns match hand calculations; intraday brokerage cap; rates are fractions, not percent |
| [test_risk.py](tests/test_risk.py) | 200% in one stock is capped; gross cap; no shorting; a cash account can't borrow; exits free capacity before entries; **regression test for the orphan-position bug** |
| [test_determinism.py](tests/test_determinism.py) | Same config gives identical results. Conservation: cash and positions rebuilt from the fill log reproduce reported equity on every bar. Zero cost equals pure price return. Splits, mid-order splits, dividends |
| [test_data_cleaning.py](tests/test_data_cleaning.py) | The scan flags unexplained jumps; each correction type removes the false move; spin-off value is paid to holders |

### A bug the reconciliation mindset caught

The first momentum run showed **higher** returns *with* costs than without, which is impossible.
Isolating the pieces showed that charges reduced CAGR as they should, but the volume-slippage
model *added* 2.6 points a year.

The cause: in Sep 2019 a 45,814-share sell of ADANIGREEN hit the 5% participation cap. The
unfilled 32,511 shares were cancelled, while the strategy believed it had exited. The leftover
shares rode ADANIGREEN's 2019–20 rally as an unintended position.

The fix: liquidity-limited remainders (and orders on suspended symbols) keep working on later
bars, as a real execution desk would, for up to 20 bars. A regression test now covers it.

---

## Reproducing

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[data,dev]"
.venv/bin/python scripts/fetch_data.py       # Yahoo -> data/raw/*.parquet, then clean_data.py -> data/*.parquet
.venv/bin/python backtest.py run-all         # ~15 s; reports/<name>/report.html
.venv/bin/python -m pytest
```

Every report records:
- the config used;
- the cost rates and the date they were checked;
- the data range, source and fetch time;
- the **code version**: the git commit hash in a git repo, otherwise a SHA-256 of `src/`.

Every report folder also holds `fills.csv`, `trades.csv`, the equity curves, `metrics.json`
and `config_used.yaml`.

`backtest.py` puts `src/` on the import path itself. On macOS, Python 3.13+ ignores `.pth`
files that the OS has flagged hidden, which happens inside `.venv`, so `python -m bt` may not
find an editable install. `python backtest.py ...` always works.

Metric conventions:
- 252 trading days a year.
- Sharpe = mean(daily return − rf/252) / std(daily return) × √252, with **rf = 0**. Indian
  T-bills yielded well above zero over this period, so this flatters every strategy relative
  to cash.
- Sortino uses downside deviation.
- Turnover = traded value / average equity / years.
- Trade statistics use FIFO lot matching. Median and size-weighted trade returns are reported
  alongside the unweighted means, because a few small, long-held lots (+700%) dominate an
  unweighted average.

---

## Writing a strategy

```python
from bt.strategy import Strategy

class Breakout(Strategy):
    def __init__(self, symbol, n=55):
        self.symbol, self.n = symbol, n

    def on_bar(self, data):                     # data: MarketView, past and present only
        px = data.history_array(self.symbol, "adj_close", self.n + 1)
        if len(px) <= self.n:
            return []
        long = px[-1] > px[:-1].max()
        return [self.signal(data, self.symbol, 1.0 if long else 0.0)]
```

Register it in `bt/strategies/__init__.py` and point a YAML config at it. Sizing, limits,
costs, slippage, fill rule, periods and the report all come from the config.

---

## Speed

A full 12-year, ~110-symbol run takes 0.2 s (momentum) to 1.9 s (mean reversion, which scores
every symbol every bar). The data store is one NumPy array per field (dates × symbols). History
lookups are index slices with no per-bar pandas work. For 5,000 stocks × 20 years: profile
first, vectorise the cross-section inside each bar, run parameter sweeps in separate processes,
and keep the data in memory.

## Resume bullets (measured)

- Built an **event-driven backtester** (data → strategy → portfolio/risk → simulated broker)
  with **look-ahead-safe data access**, pluggable slippage and sizing models, and
  split/dividend/demerger handling on real NSE data.
- Modelled **Indian equity transaction costs** line by line (STT, exchange, SEBI, IPFT, stamp
  duty, GST, DP), showing **1.1%** annual cost drag on a monthly momentum strategy and **4.5%**
  on a mean-reversion strategy, which costs turned from break-even to −3.8% a year, over
  **112 stocks × 12 years**.
- Validated against an **independent vectorised engine** (equity curves equal to 2 × 10⁻¹³ on
  real data). A reconciliation of with-cost vs no-cost runs uncovered an order-handling bug
  (orphaned partial fills). Reports are reproducible, recording config, data provenance and
  code version.
