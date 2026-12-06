# Deep Dive: Event-Driven Backtesting Engine (NSE Equities)

A complete technical account of the project: what was built, how each part works, every
design decision and the reason for it, all measured numbers, and every error and problem hit
along the way, with how each was diagnosed and fixed.

Companion files: [README.md](README.md) (overview) and [reports/](reports/) (generated results).

---

## Contents

1. [Project at a glance](#1-project-at-a-glance)
2. [Goal and philosophy](#2-goal-and-philosophy)
3. [Build sequence](#3-build-sequence)
4. [Data pipeline](#4-data-pipeline)
5. [Architecture and the event loop](#5-architecture-and-the-event-loop)
6. [Look-ahead prevention, in detail](#6-look-ahead-prevention-in-detail)
7. [Design patterns implemented](#7-design-patterns-implemented)
8. [Execution model](#8-execution-model)
9. [Transaction-cost model](#9-transaction-cost-model)
10. [Sizing and risk](#10-sizing-and-risk)
11. [Building the strategies](#11-building-the-strategies)
12. [Results, in full](#12-results-in-full)
13. [The vectorised cross-check engine](#13-the-vectorised-cross-check-engine)
14. [Analytics: formulas used](#14-analytics-formulas-used)
15. [Reporting and reproducibility](#15-reporting-and-reproducibility)
16. [Testing](#16-testing)
17. [Errors and problems encountered](#17-errors-and-problems-encountered)
18. [Known limitations](#18-known-limitations)
19. [Interview questions, answered with this project](#19-interview-questions-answered-with-this-project)
20. [File map](#20-file-map)

---

## 1. Project at a glance

| Item | Value |
|---|---|
| Language / stack | Python 3.14, pandas 3.1.2, NumPy 2.5.5, DuckDB 2.0.1, PyArrow, matplotlib, PyYAML, pytest; yfinance 1.8.0 for download |
| Code size | 2,235 lines in `src/bt/`; 3,225 lines including scripts and tests |
| Market data | 358,252 daily bars (after cleaning; 358,845 raw), **112 NSE symbols**, 3,433 trading days, 1 Jan 2013 – 4 Dec 2026 |
| Corporate actions | 102 splits/bonuses across 63 symbols, 2,066 cash dividends across 107 symbols, 1 demerger modelled as a spin-off |
| Benchmark | NIFTY 50 price index, 3,422 daily closes |
| Backtest window | Trading 1 Jan 2015 – 4 Dec 2026 (2,942–2,943 bars); 2013–2014 is warm-up history only |
| Split | In-sample 2015–2021 (1,728 bars); out-of-sample 2022 – Dec 2026 (1,214–1,215 bars) |
| Runs per strategy | 6: {in-sample, out-of-sample, full} × {with costs, frictionless} |
| Tests | 66 passing, about 1.3 s |
| Event vs vectorised agreement | max relative difference **2.18 × 10⁻¹³** on 2,942 real RELIANCE bars |
| Runtime, full 12-year run | 0.06 s (MA cross, 1 symbol), 0.18 s (momentum, ~110 symbols), 1.9 s (mean reversion, ~110 symbols scored every bar) |
| Cost rates | Zerodha delivery schedule, checked 7 Dec 2026; round trip ≈ 23.8 bps |

Headline results, full period, with costs:

| Strategy | CAGR | Frictionless CAGR | Cost drag | Sharpe (rf 0) | Max DD |
|---|---|---|---|---|---|
| MA cross 50/200 on RELIANCE | +7.53% | +7.77% | 0.23%/yr | 0.43 | −45.7% |
| 12-1 momentum, top 10 | +23.18% | +24.31% | 1.13%/yr | 1.02 | −42.4% |
| Mean reversion + vol filter | **−3.80%** | +0.65% | **4.45%/yr** | −0.19 | −56.9% |
| NIFTY 50 price index | +10.09% | – | – | 0.68 | −38.4% |

---

## 2. Goal and philosophy

The brief was explicit: **build the tool, not a profitable strategy.** A trading firm cares
that a backtester produces *honest* numbers. That rested on four commitments, each traceable
to code and tests:

1. **No future data can leak.** This is enforced by the architecture, not by discipline
   (section 6).
2. **Realistic costs, with a source.** Every rate is in a config file with the URL and the date
   checked (section 9).
3. **Reproducible results.** Each report records the config, data provenance and code version
   (section 15).
4. **Independent verification.** A second engine, written differently, must reproduce the
   first engine's equity curve (section 13).

A fifth commitment emerged during the build: **treat surprising numbers as bugs until proven
otherwise.** That habit found a real order-handling bug and three errors in the market data
(section 17).

---

## 3. Build sequence

The order the project was built in, which is also a sensible order to explain it in:

1. **Read the brief** and decided on event-driven as the main engine, plus a vectorised engine
   for cross-checking.
2. **Environment.** Created a virtual environment (Python 3.14.2) and confirmed network access
   to Yahoo Finance.
3. **Probed the data source.** Fetched RELIANCE, checked splits and dividends, and confirmed
   that delisted names (HDFC, TATAMOTORS and others) return nothing.
4. **Researched costs.** Secondary sources disagreed, so I read Zerodha's official charges page
   directly. The NSE circular could not be retrieved.
5. **Wrote the download script** and ran it in the background (121 symbols requested, 112
   received).
6. **Wrote the core modules** in dependency order: events, costs, slippage, data, strategy,
   risk, portfolio, execution, engine, strategies, vectorised, analytics, runner, report, CLI.
7. **Ran the cross-check on real data first.** It agreed to 2.2 × 10⁻¹³ on the first run, and
   I verified it wasn't trivially passing (16 fills, a real split, 9 dividends).
8. **Wrote the tests.** One failed, and the test was wrong, not the engine (problem 17.7).
9. **Ran all three strategies on real data.** The momentum numbers were impossible (costs
   *raised* returns), which uncovered the orphaned-position bug (17.8).
10. **Scanned the data for anomalies.** Found and fixed three source errors (TRENT, VEDL,
    ADANIENT) with cited corrections (17.9).
11. **Reconciled trade statistics.** A suspicious average-win figure turned out to be correct
    but misleading, so I added median and size-weighted measures (17.11).
12. **Rendered the reports and inspected them visually.** Fixed overlapping labels and a sparse
    log axis (17.12).
13. **Wrote the README.** A later audit for this document found and fixed two overstated
    claims in it (17.13).

---

## 4. Data pipeline

### 4.1 Source and universe

**Source:** Yahoo Finance via `yfinance` 1.8.0, `.NS` tickers, fetched 2026-12-07 00:08.
This stands in for the brief's "Project 1" market-data pipeline: it writes Parquet files that
the backtester reads through DuckDB.

**Universe** ([config/universe_nse.yaml](config/universe_nse.yaml)), 121 symbols requested:

| Group | Count | Purpose |
|---|---|---|
| Current large caps (NIFTY 100-type) | 95 | The main investable universe |
| Former index members still listed | 18 | Reduce survivorship bias: YESBANK, ZEEL, VEDL, UPL, LUPIN, AUROPHARMA, BHEL, IDEA, ACC, SAMMAANCAP, INDUSTOWER, BIOCON, PEL, LICHSGFIN, NMDC, SAIL, TATACHEM, IDFCFIRSTB |
| Known delisted / merged names | 8 | Attempted so the gap is **measured**: HDFC, TATAMOTORS, DHFL, INFRATEL, MINDTREE, TATAMTRDVR, IBULHSGFIN, CAIRN |

**Received:** 112 symbols. **Missing:** 9. All 8 delisted names came back empty, plus PEL,
which also merged out of the market. The missing names are the survivorship bias, and they are
printed in every report.

### 4.2 Price conventions

A backtester that gets this wrong produces fake crashes on every split.

| Field | What it is | Used for |
|---|---|---|
| `open, high, low, close, volume` | **As-traded** prices, rebuilt from Yahoo | Fills, share counts, mark-to-market |
| `adj_close` | Yahoo's split- and dividend-adjusted close (a total-return series) | **Signals only** |
| `split_factor` | F_t, used for the rebuild | Audit trail |

Yahoo's `Close` is already split-adjusted, not as-traded. The rebuild is:

```
raw_t = yahoo_close_t × F_t,     F_t = product of split ratios with ex-date > t
raw_volume_t = yahoo_volume_t / F_t
raw_dividend = yahoo_dividend × F_(ex-date)
```

**Verification.** After the rebuild, every as-traded one-day drop larger than 35% lines up
with a recorded split. Examples: NESTLEIND −90.2% on 5 Jan 2024 (1:10 split), JSWSTEEL −90.1%
on 4 Jan 2017, ASIANPAINT, EICHERMOT, SBIN, TRENT, TATASTEEL, BEL (all 10-for-1), and
SHRIRAMFIN, SRF, UNITDSPR, KOTAKBANK, CHOLAFIN, NAUKRI, BANKBARODA (all 5-for-1). The adjusted
series moves only −5% to +5% on those days.

**Why signals use adjusted prices but fills use as-traded prices:**
- An adjusted price is not a price anyone could trade at, and computing share counts from it
  gives wrong quantities.
- An as-traded series contains split discontinuities that would trigger false signals.

Each is therefore used only where it is correct. The adjusted series also cannot leak future
information: later dividends rescale all earlier prices by the same constant, so ratios
between two past dates are unchanged.

### 4.3 Cleaning: [scripts/clean_data.py](scripts/clean_data.py)

`data/raw/` holds the untouched download. The cleaning script applies
[config/data_corrections.yaml](config/data_corrections.yaml) and writes `data/bars.parquet`,
`data/corporate_actions.parquet` and `data/data_quality.json`.

Rows are dropped when they have missing prices, non-positive open or close, or zero volume.
Yahoo sometimes emits placeholder rows on exchange holidays.

**The quality scan** flags one-day moves in `adj_close` larger than 30% that no corporate
action explains:
- 23 flags before corrections, 20 after.
- All 20 remaining flags were reviewed individually and are listed by exact date as real
  events.
- 0 remain unreviewed.

The three corrections are covered in problem 17.9.

---

## 5. Architecture and the event loop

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

### 5.1 The per-bar sequence: [engine.py](src/bt/engine.py)

For every bar *t*, in this exact order:

| Step | What happens | Why this order |
|---|---|---|
| 0 | `data.fast_forward()` once, before the loop: release warm-up bars before `start` | Indicators need history; nothing trades on warm-up bars |
| 1 | **Corporate actions** with ex-date *t*: splits multiply positions *and open orders* by the ratio; dividends and spin-off value are credited as cash | Holders on the ex-date open are entitled; a buyer at that open is not |
| 2 | **Fill orders** created on bars before *t*, at *t*'s open by default, sells before buys | Sells free the cash that buys need |
| 3 | **Mark to market** at *t*'s close | Sizing in step 4 needs today's equity |
| 4 | **`MarketEvent(t)`** → Strategy → `SignalEvent`s → Portfolio (sizer + risk) → `OrderEvent`s → broker book | These orders cannot fill before *t*+1 |

### 5.2 Dispatch

`Backtest._drain()` pops events from a `deque` and routes each to one handler. No component
calls another directly:

- `MarketEvent` → `strategy.on_bar(view)`. Signals are **sorted by |target weight|
  ascending**, so exits (weight 0) are processed before entries. Risk limits then see the
  capacity being freed.
- `SignalEvent` → `portfolio.on_signal()` → zero or more `OrderEvent`s.
- `OrderEvent` → `broker.submit()`.
- `FillEvent` → `portfolio.on_fill()`.

Event counts for the full-period runs with costs:

| Strategy | Market | Signal | Order | Fill |
|---|---|---|---|---|
| MA cross | 2,942 | 16 | 16 | 16 |
| Momentum | 2,943 | 1,829 | 1,048 | 1,064 |
| Mean reversion | 2,943 | 3,520 | 3,520 | 3,548 |

Momentum turns 1,829 signals into only 1,048 orders. The 781-signal gap is the
`min_trade_weight` filter: names that stay in the top 10 are re-signalled every month, but
drift smaller than 1% of equity is not traded. Fills exceed orders in momentum and mean
reversion because carried-over remainders fill on later bars.

### 5.3 Portfolio accounting: [portfolio.py](src/bt/portfolio.py)

- **State:** cash, positions (symbol → qty), last price, **pending qty** (orders not yet
  resolved), and target weights.
- **Signal → order:**
  1. sizer weight → risk-clipped weight;
  2. `target_qty = w × equity / close_t`, truncated to whole shares;
  3. `delta = target − (position + pending)`.
  
  The order is skipped if `|delta| × price < min_trade_weight × equity`, unless it is a full
  exit.
- **Fill:** `cash −= qty × price + costs`. The code asserts `costs ≥ 0`, so costs can only
  reduce equity.
- **Identity checked by test:** `equity = cash + Σ qty × last_close` on every bar.
- **Suspensions:** if a held symbol has no bar today, its last known price is kept.

---

## 6. Look-ahead prevention, in detail

The brief's standard was: *the strategy object physically cannot access a bar that hasn't been
released.* Here is how that holds.

**Two stores.**
- `PanelDataHandler._source` holds every bar as one wide NumPy array per field (dates ×
  symbols). It is private to the handler.
- `BarStore` (`_released`) starts as **all NaN**. `advance()` copies exactly one row from the
  source into it.

**Strategies never see the handler.** They receive a `MarketView`, which uses `__slots__` and
holds a reference to the `BarStore` only. The handler and its `_source` are not reachable from
the strategy's object graph. Future rows are not hidden behind a check: in the only store the
strategy can reach, they are NaN.

**Fast, exact history lookups.** `_rowpos[k, j]` stores the calendar row of symbol *j*'s
*k*-th valid bar, and `_count[j]` counts the bars released so far. `history_array(sym, field,
n)` is then a slice of `_rowpos[count−n:count, j]` followed by one fancy-index read. This gives:
- the last *n* bars that actually traded (gaps from suspensions are skipped);
- no pandas work per bar;
- a **read-only copy** (`setflags(write=False)`), so a strategy cannot corrupt the store.

**Other guards:**
- `bar_at(sym, ts)` raises `LookAheadError` for any `ts` after the current bar.
- `end` truncates the source when it is loaded, so bars after the end date never enter memory.
- The broker only fills orders where `order.ts < current bar`.
- **Calendar look-ahead is avoided too.** Knowing whether today is the last trading day of the
  month requires tomorrow's date, so momentum rebalances on the **first** bar of each new
  month instead.

**What the tests prove** ([test_lookahead.py](tests/test_lookahead.py)): a `CheatingStrategy`
attempts three things on each of 300 bars.
- It asks for 10,000 bars of history: the latest date returned always equals `now`.
- It requests tomorrow's bar: `LookAheadError` is raised all 300 times.
- It reaches past the public API into `view._store._arr["close"][n_released:]`: it finds
  **0** finite values.

A "perfect foresight on close" strategy (buy if today's close is above today's open) also
shows that every fill happens on a later bar than its signal.

**Honest caveat.** Python has no true private memory, so deliberate tricks via `gc` could
reach the handler. The guarantee is that no *accidental* leak is possible through the object
graph or the API.

---

## 7. Design patterns implemented

| Pattern | Where | What it buys |
|---|---|---|
| **Strategy pattern** | `Strategy` (3 implementations), `SlippageModel` (4: `NoSlippage`, `FixedBpsSlippage`, `SpreadSlippage`, `VolumeImpactSlippage`), `PositionSizer` (3: `TargetWeightSizer`, `FixedNotionalSizer`, `VolatilityTargetSizer`), `FillRule` (2: `NextOpen`, `NextClose`) | Behaviour is swapped from config without touching the engine. With-cost and frictionless runs differ only in the injected cost and slippage objects. |
| **Event bus / Observer** | `Backtest._drain`, a `deque` with type-based dispatch | Components are decoupled, so each can be unit-tested with fakes |
| **Template method** | `Strategy.on_bar(data)` | The quant writes one method; the framework handles everything else. The `signal()` helper stamps the timestamp. |
| **Immutable value objects** | Frozen dataclasses: all events, `CostBreakdown`, `CostModel`, `Bar` (with `slots`), `CorporateAction` | Safe to log, replay and compare. Splits create a new order with `OrderEvent.scaled()` instead of mutating the old one; carry-overs use `OrderEvent.carried()`. |
| **Dependency injection** | `Backtest(data, strategy, portfolio, broker, config)`; `SimulatedBroker(cost_model, slippage, fill_rule)`; `Portfolio(sizer, risk)` | Tests inject 5 hand-made bars, scripted strategies and zero-cost models |
| **Read-only proxy** | `MarketView` over `BarStore` | Strategies get a restricted interface with no `advance` and no way to attach attributes. This is the look-ahead guarantee. |
| **Factory / registry** | `make_slippage(cfg)`, `make_sizer(cfg)`, `STRATEGIES` dict, `FILL_RULES` dict, `CostModel.from_yaml` | YAML config maps to objects in one place |
| **Value-object arithmetic** | `CostBreakdown.__add__`, `.as_dict()` | Costs can be summed line by line for reconciliation |
| **Separation of research and portfolio construction** | Strategy emits weights; Portfolio, Sizer and Risk decide quantities | Mirrors how funds split research from risk; one strategy can be run under many sizing rules |
| **Differential testing / reference implementation** | `vectorised.py` versus the event engine | Two independent implementations must agree; any bug in either shows up |

---

## 8. Execution model

### 8.1 Fill rules

- **`NextOpen`** (default): fill at the open of the bar after the signal, like a market-on-open
  order.
- **`NextClose`**: fill at the close of the bar after the signal. This is more conservative for
  slow signals.

**Never** at the signal bar's own close. That is the most common way backtests leak.

### 8.2 Slippage models: [slippage.py](src/bt/slippage.py)

| Model | Fill price (buy; mirrored for sells) | Quantity limit | Used by |
|---|---|---|---|
| `NoSlippage` | ref | none | Frictionless runs |
| `FixedBpsSlippage(k)` | ref × (1 + k/10⁴) | none | MA cross, k = 5 bps |
| `SpreadSlippage(s)` | ref × (1 + s/2/10⁴) | none | Available when spread data exists |
| `VolumeImpactSlippage(base, coeff, cap)` | ref × (1 + (base + coeff·√(qty/volume))/10⁴) | cap × bar volume | Momentum and mean reversion: base 3 bps, coeff 50 bps, cap 5% |

The volume model uses square-root market impact, the standard empirical form: cost grows with
the square root of participation.

### 8.3 Order pipeline: [execution.py](src/bt/execution.py)

For each order due on bar *t*, the broker does the following.

1. **No bar for the symbol today** (suspended or delisted): the order is carried to the next
   bar.
2. **Reference price** comes from the fill rule.
3. **Participation cap:** quantity is cut to `cap × volume`, rounded down to whole shares. The
   remainder is **carried over** (see 8.4).
4. **Fill price** = slippage model applied to the reference price.
5. **Cash check for buys.** The broker computes the maximum affordable quantity *including
   costs*:
   ```
   rate = cost(BUY, cash) / cash
   q    = floor(cash / (price × (1 + rate)))
   while q·price + cost(q·price) > cash:  q -= 1     (or shrink by 1e-12 when fractional)
   ```
   This is exact for proportional costs and safe with flat fees or caps. A remainder cut for
   lack of cash is **cancelled**, not carried: the target was simply too large.
6. **Costs** come from the cost model's line-by-line breakdown.

Due orders are sorted **sells first**, so sale proceeds fund that bar's buys.

### 8.4 Carry-over of unfilled remainders

Remainders cut for liquidity (participation cap) or a missing bar keep working on later bars,
up to `max_carry_bars = 20`. Each carry creates a new immutable order with `attempt + 1`.

Pending quantities are tracked so the portfolio does not double-order: `order_resolved(order,
carried_qty)` releases only the part that is no longer pending.

This feature exists because of a real bug (17.8). In the final full-period runs:
- momentum carried 16 remainders;
- mean reversion carried 32.

### 8.5 Corporate actions mid-flight

- A split between order and fill rescales the open order: quantity × ratio, reference price ÷
  ratio. This is tested with a 5-for-1 split landing on the fill day; the filled notional still
  matches the intended weight within 1%.
- Pending quantities in the portfolio are rescaled too.

---

## 9. Transaction-cost model

### 9.1 Rates: [config/costs_india_equity.yaml](config/costs_india_equity.yaml)

Rates are stored as **fractions** (0.001 = 0.1%), never percentages, to rule out a 100× unit
bug. A test asserts that STT on ₹1 lakh is under ₹1,000.

**Source:** Zerodha charges page, https://zerodha.com/charges/, read on 2026-12-07.

| Line | Delivery | Intraday |
|---|---|---|
| Brokerage | ₹0 | 0.03% or ₹20 per executed order, whichever is lower |
| STT | 0.1% buy and sell | 0.025% sell only |
| NSE transaction charge | 0.00307% | 0.00307% |
| SEBI turnover fee | ₹10 / crore (0.0001%) | same |
| NSE IPFT | ₹0.01 / crore | same |
| Stamp duty | 0.015%, buy only | 0.003%, buy only |
| GST | 18% × (brokerage + exchange + SEBI + IPFT) | same |
| DP charge | ₹15.34 per scrip per sell day (₹3.5 CDSL + ₹9.5 Zerodha + ₹2.34 GST) | none |

### 9.2 Worked example (asserted in [test_costs.py](tests/test_costs.py))

| Line | ₹1,00,000 BUY | ₹1,00,000 SELL |
|---|---|---|
| STT | 100.0000 | 100.0000 |
| NSE | 3.0700 | 3.0700 |
| SEBI | 0.1000 | 0.1000 |
| IPFT | 0.0001 | 0.0001 |
| Stamp | 15.0000 | – |
| GST | 0.570618 | 0.570618 |
| DP | – | 15.34 |
| **Total** | **118.740718** | **119.080718** |

The round trip is **₹237.82 per ₹1 lakh ≈ 23.78 bps**, and STT alone is 20 bps of that.

Intraday check: a ₹1 lakh buy has brokerage capped at ₹20 (0.03% would be ₹30), stamp ₹3, and
GST 0.18 × 23.1701. A ₹10,000 sell has brokerage ₹3 (below the cap) and STT ₹2.50.

### 9.3 Why a breakdown, not one number

An operations team reconciles simulated costs against real contract notes, and that needs each
line separately. Every fill in `reports/*/fills.csv` carries `cost_brokerage`, `cost_stt`,
`cost_exchange`, `cost_sebi`, `cost_ipft`, `cost_stamp`, `cost_gst`, `cost_dp` and
`cost_total`.

### 9.4 Actual cost breakdowns from the runs (full period, with costs)

| Line | MA cross | Momentum | Mean reversion |
|---|---|---|---|
| Traded value | ₹2.95 cr (₹29,483,181) | ₹431.8 cr (₹4,318,299,121) | ₹265.1 cr (₹2,651,136,943) |
| STT | ₹29,483 | ₹43,18,299 | ₹26,51,137 |
| NSE transaction | ₹905 | ₹1,32,572 | ₹81,390 |
| SEBI | ₹29 | ₹4,318 | ₹2,651 |
| IPFT | ₹0.03 | ₹4.32 | ₹2.65 |
| Stamp duty | ₹2,115 | ₹3,25,252 | ₹1,99,028 |
| GST | ₹168 | ₹24,641 | ₹15,128 |
| DP | ₹123 | ₹8,176 | ₹27,152 |
| **Total** | **₹32,824** | **₹48,13,263** | **₹29,76,488** |
| Costs ÷ traded value | 11.13 bps | 11.15 bps | 11.23 bps |
| Costs ÷ avg equity ÷ year | 0.15% | 0.77% | 3.40% |

STT is ~90% of every total, which is why **turnover, not brokerage, decides cost drag in
Indian delivery trading.**

### 9.5 Cost simplifications (documented in config and reports)

- Today's rates are applied to all history. NSE charges have been revised several times, and
  stamp duty was set by each state before July 2020.
- STT and stamp duty are not rounded to the rupee as they are on a real contract note.
- NSE circular NSE/FA/73061 (27 Feb 2026, effective 1 Mar 2026), which revised transaction
  charges and the IPFT contribution, could not be downloaded, so the broker-published NSE rate
  is used.

---

## 10. Sizing and risk

### 10.1 Sizers: [risk.py](src/bt/risk.py)

Each sizer returns a **weight**, not a quantity. That lets the risk manager clip one common
unit before the portfolio converts it to shares.

| Sizer | Formula |
|---|---|
| `TargetWeightSizer` | w (the strategy's own weight; strategies emitting 1/N get equal weight) |
| `FixedNotionalSizer(N)` | sign(w) × N / equity |
| `VolatilityTargetSizer(σ*, L, max)` | w × min(max, σ* / σ̂), with σ̂ = stdev of L daily log returns × √252 |

### 10.2 `RiskManager`

Rules are applied in this order to every signal, identically for every strategy:

1. **No shorting** (default). Indian cash-segment delivery positions cannot be held short
   overnight, so a negative weight becomes 0.
2. **Max position weight** caps |w|.
3. **Max gross exposure.** The room left is `max_gross − Σ|other targets|`, and |w| is capped
   to it.

The cash check happens later, at fill time in the broker, because the fill price is not known
when the signal is generated.

Every limit hit is recorded as a `RiskEvent(ts, symbol, rule, requested, allowed)`. The
bundled configs produced 0 risk-limit hits.

### 10.3 Exits before entries

The engine sorts each bar's signals by |weight|, so exits are processed first. A test verifies
this: in a full-book rotation, exiting AAA and entering BBB, no gross-exposure hit occurs, and
on the fill bar the SELL executes before the BUY.

---

## 11. Building the strategies

All three are demonstrations of the framework, not investment ideas. Each is a short class
that implements `on_bar(data)` and returns target weights.

### 11.1 Moving-average crossover: [strategies/ma_cross.py](src/bt/strategies/ma_cross.py)

- **Logic:** long (weight 1.0) when the 50-day mean of `adj_close` exceeds the 200-day mean,
  otherwise flat.
- **Signals are sent only on state changes** (`_state`). Re-sending weight 1.0 daily would make
  the portfolio re-size daily, because equity and price drift every day, generating needless
  trades and costs.
- **Why it exists:** it is the simplest strategy that is non-trivial to cross-check: entries,
  exits, cash cuts, splits and dividends all occur.
- **Config:** RELIANCE, ₹10 lakh capital, whole shares, 5 bps fixed slippage, delivery costs.

Every trade in the full-period run with costs:

| Fill date | Side | Qty | Price | Costs |
|---|---|---|---|---|
| 2015-07-02 | BUY | 1,082 | 923.02 | 1,185.88 |
| 2015-10-13 | SELL | 1,082 | 808.83 | 923.23 |
| 2015-11-26 | BUY | 983 | 888.26 | 1,036.80 |
| 2017-09-07 | *1:1 bonus: 983 → 1,966 shares* | | | |
| 2019-09-09 | SELL | 1,966 | 1,115.52 | 2,290.49 |
| 2019-10-23 | BUY | 1,723 | 1,295.62 | 2,650.71 |
| 2020-03-25 | SELL | 1,723 | 880.79 | 1,589.72 |
| 2020-06-15 | BUY | 1,034 | 1,445.22 | 1,774.41 |
| 2021-04-08 | SELL | 1,034 | 1,855.22 | 2,005.40 |
| 2021-06-28 | BUY | 990 | 1,959.58 | 2,303.56 |
| 2022-10-28 | SELL | 990 | 2,274.06 | 2,350.87 |
| 2022-12-13 | BUY | 934 | 2,413.10 | 2,676.22 |
| 2023-02-06 | SELL | 934 | 2,135.68 | 2,084.68 |
| 2023-06-27 | BUY | 864 | 2,305.47 | 2,365.22 |
| 2024-10-24 | SELL | 864 | 2,669.21 | 2,407.81 |
| 2025-05-30 | BUY | 1,633 | 1,418.71 | 2,750.93 |
| 2026-03-11 | SELL | 1,633 | 1,424.19 | 2,428.04 |

Notes on the table:
- The 2015-11-26 buy of 983 shares became 1,966 shares at the 7 Sep 2017 bonus, which is why
  the 2019 sale is twice the size of the purchase.
- The October 2024 bonus happened while the strategy was flat (it sold on 24 Oct 2024; the
  ex-date was 28 Oct), so it did not affect the position.
- The position received 9 dividends totalling ₹85,319.
- 7 orders were cut by the cash check ("insufficient cash"). Each entry is sized to 100% of
  equity at the signal-day close. Unless the next open is lower by more than buy costs plus
  slippage (about 0.17%), that order doesn't fit in the cash, so the broker trims it by a few
  shares.

### 11.2 Cross-sectional momentum (12-1): [strategies/momentum.py](src/bt/strategies/momentum.py)

- **Logic:** on the first bar of each month, score every eligible symbol by
  `adj_close[t − skip] / adj_close[t − lookback] − 1`, with lookback = 252 and skip = 21. This is
  the classic 12-month return excluding the most recent month, which avoids short-term reversal.
- **Portfolio:** hold the top 10, each at weight 0.98 / 10. The 2% cash buffer absorbs costs
  and overnight gaps.
- **Eligibility per date:** the symbol traded today and has at least 253 bars of history. This
  is the per-date universe the brief asked for.
- **Determinism:** ties are broken by symbol name.
- **Exits first:** names leaving the top 10 get weight-0 signals before the entries.
- **Edge case handled:** a held name with no bar on rebalance day (suspended) stays on the exit
  list, so it is sold when it trades again and cannot be orphaned.
- **Config:** ₹1 crore capital, max position 15%, `min_trade_weight` 1%, volume-impact slippage
  (3 bps base, 50 bps × √participation, 5% cap).

**Selection statistics (full period):**
- 144 monthly rebalances.
- The eligible universe grew from 95 to 111 symbols as newer listings (LICI, JIOFIN, ETERNAL
  and others) built up enough history.
- Most-held names (months selected): BAJFINANCE 58, VEDL 48, ADANIENT 48, ADANIPOWER 44,
  CGPOWER 39, SRF 38, DIVISLAB 38, TVSMOTOR 37, BEL 35, BAJAJFINSV 33.
- Latest selection (1 Dec 2026): DIVISLAB, MOTHERSON, BHEL, AUROPHARMA, BOSCHLTD, ABB,
  ZYDUSLIFE, VEDL, ADANIPOWER, ADANIPORTS.

**Corporate actions while holding:** 12 splits applied, 175 dividends (₹76.98 lakh) and the VEDL
demerger spin-off (₹78.28 lakh).

### 11.3 Mean reversion with a volatility filter: [strategies/mean_reversion.py](src/bt/strategies/mean_reversion.py)

- **Entry:**
  - z = (price − 20-day mean) / 20-day standard deviation, on `adj_close`, is below −2.0, **and**
  - the stock is in a calm regime: realised volatility over 20 days is below its realised
    volatility over 252 days.
  - Candidates are ranked by most negative z.
  - Up to 10 positions at once, each at 1/10 of equity.
- **Exits** are checked in this order:
  1. **Stop-loss:** price falls 10% below the entry reference price.
  2. **Reverted:** z ≥ 0.
  3. **Max hold:** 20 bars.
- **Why it exists:** it is path-dependent. Each decision depends on the entry price, a holding
  counter and the number of free slots, state that is awkward to vectorise. This is the
  argument for the event-driven design.
- **Performance choice:** the cheap 20-bar z-score is computed for every symbol; the more
  expensive 253-bar volatility check runs only for candidates that pass the z test. The result
  is 1.9 s for 12 years × ~110 symbols.
- **Exit reasons (full period):** reverted 1,282, stop-loss 263, max-hold 212.
- **Worst symbols by total trade P&L:** BANKBARODA −₹6.81 lakh, IDEA −₹6.14 lakh, BHEL
  −₹5.27 lakh.
- **Best:** ADANIPORTS +₹3.72 lakh, DIVISLAB +₹3.53 lakh, BAJFINANCE +₹2.74 lakh.

The losers are stocks in structural decline. A falling knife looks "statistically cheap"
repeatedly, which is the known failure mode of mean reversion.

### 11.4 Writing a new strategy

```python
class Breakout(Strategy):
    def __init__(self, symbol, n=55):
        self.symbol, self.n = symbol, n
    def on_bar(self, data):
        px = data.history_array(self.symbol, "adj_close", self.n + 1)
        if len(px) <= self.n:
            return []
        return [self.signal(data, self.symbol, 1.0 if px[-1] > px[:-1].max() else 0.0)]
```

Register it in `strategies/__init__.py` and reference it from YAML.

---

## 12. Results, in full

Each period is a **separate run from fresh capital**, with warm-up history available. "No
costs" removes both charges and slippage. Sharpe uses rf = 0.

### 12.1 MA cross (RELIANCE, ₹10 lakh)

| | IS costs | IS free | OOS costs | OOS free | Full costs | Full free |
|---|---|---|---|---|---|---|
| CAGR | +11.94% | +12.17% | +1.10% | +1.37% | +7.53% | +7.77% |
| Annual volatility | 25.8% | 25.8% | 17.6% | 17.6% | 22.8% | 22.8% |
| Sharpe | 0.57 | 0.57 | 0.15 | 0.17 | 0.43 | 0.44 |
| Max drawdown | −45.7% | −45.5% | −25.1% | −24.6% | −45.7% | −45.5% |
| Turnover/yr | 1.26× | 1.26× | 1.59× | 1.59× | 1.32× | 1.32× |
| Costs/avg equity/yr | 0.14% | – | 0.18% | – | 0.15% | – |
| Round trips / hit rate | 4 / 50% | 4 / 50% | 4 / 75% | 4 / 75% | 8 / 62.5% | 8 / 62.5% |

Full period with costs, in more detail:
- End equity ₹23,33,537 (total return +133.4%).
- Max drawdown −45.66%, from peak 2019-05-03 to trough 2020-03-23; the longest stretch below
  a prior peak lasted 739 bars.
- Average gross exposure 74.4%; average holding 406 days.
- Profit factor 2.13; median trade +7.85%; size-weighted trade return +8.85%.

**Verdict:** in-sample the strategy beat NIFTY (11.94% vs 11.23%), but out-of-sample it badly
underperformed (1.10% vs 8.14%). This is the textbook illustration of why out-of-sample results
must be reported.

### 12.2 Momentum (₹1 crore)

| | IS costs | IS free | OOS costs | OOS free | Full costs | Full free |
|---|---|---|---|---|---|---|
| CAGR | +24.88% | +25.81% | +20.45% | +21.68% | +23.18% | +24.31% |
| Annual volatility | 22.7% | 22.8% | 23.3% | 23.3% | 23.0% | 23.0% |
| Sharpe | 1.09 | 1.12 | 0.92 | 0.96 | 1.02 | 1.06 |
| Max drawdown | −42.4% | −42.4% | −36.8% | −35.0% | −42.4% | −42.4% |
| Turnover/yr | 7.00× | 7.02× | 6.96× | 6.96× | 6.94× | 6.94× |
| Costs/avg equity/yr | 0.78% | – | 0.78% | – | 0.77% | – |
| Round trips / hit rate | 402 / 63.7% | 385 / 65.5% | 253 / 56.5% | 254 / 56.7% | 663 / 60.9% | 646 / 61.9% |

Full period with costs, in more detail:
- End equity ₹11,40,47,121 (+1,040%).
- Max drawdown −42.38%, from peak 2020-02-07 to trough 2020-03-23 (the Covid crash).
- Sortino 1.41, Calmar 0.55, average gross exposure 97.8%, profit factor 1.81.
- Unweighted average win +48.2% and loss −9.5%; median trade +4.57%; size-weighted +4.28%
  (see 17.11 for why these differ so much).
- Average holding 115 days.
- Unfilled or cut orders: 29 (16 carried, 13 insufficient cash).

**Verdict:** the strongest numbers, but they are **biased upward by survivorship** (9 delisted
names unavailable), and the strategy has been in drawdown since July 2024, about 30% below its
peak at the end of the data. Treat these figures as an upper bound.

### 12.3 Mean reversion (₹1 crore)

| | IS costs | IS free | OOS costs | OOS free | Full costs | Full free |
|---|---|---|---|---|---|---|
| CAGR | **−5.03%** | −0.55% | **−2.35%** | +2.08% | **−3.80%** | +0.65% |
| Annual volatility | 15.0% | 15.0% | 13.7% | 13.7% | 14.5% | 14.5% |
| Sharpe | −0.27 | 0.04 | −0.10 | 0.22 | −0.19 | 0.12 |
| Max drawdown | −56.9% | −45.1% | −25.9% | −22.1% | −56.9% | −45.1% |
| Turnover/yr | 31.1× | 31.1× | 28.7× | 28.8× | 30.2× | 30.1× |
| Costs/avg equity/yr | 3.48% | – | 3.22% | – | 3.40% | – |
| Round trips / hit rate | 1,090 / 61.4% | 1,058 / 63.5% | 693 / 59.7% | 693 / 61.3% | 1,789 / 60.8% | 1,757 / 62.8% |

Full period with costs, in more detail:
- End equity ₹63,63,358 (−36.4%).
- Max drawdown −56.86%, from peak 2015-04-09 to trough 2020-05-19; the longest stretch below a
  prior peak lasted 2,877 bars (almost the whole run).
- Profit factor 0.88; size-weighted trade return −0.32%, even though the median trade is +1.58%
  and the hit rate is 60.8%.
- Average holding 16 days.
- Unfilled or cut orders: 123 (91 insufficient cash, 32 carried).

**Verdict:** costs turn break-even into a loss. A 61% hit rate is not enough when losses
(average −7.0%) are larger than wins (average +4.0%) and turnover is 30×. Cost math:
30 × 2 sides × ~11.9 bps ≈ 3.6%/yr, which matches the measured 3.40%.

### 12.4 Benchmark: NIFTY 50 price index

| | In-sample | Out-of-sample | Full |
|---|---|---|---|
| CAGR | +11.23% | +8.14% | +10.09% |
| Sharpe | 0.69 | 0.63 | 0.68 |
| Max drawdown | −38.4% | −16.5% | −38.4% |

This is the price index, excluding dividends. A total-return index would be roughly 1–1.5
percentage points a year higher.

### 12.5 Cost drag summary (frictionless CAGR − with-cost CAGR)

| Strategy | In-sample | Out-of-sample | Full |
|---|---|---|---|
| MA cross | 0.23% | 0.27% | 0.23% |
| Momentum | 0.92% | 1.24% | 1.13% |
| Mean reversion | 4.48% | 4.42% | 4.45% |

---

## 13. The vectorised cross-check engine

### 13.1 Why

If two independent implementations of the same strategy produce the same equity curve, a bug
would have to exist identically in both. This is the same reconciliation idea as a parity
service.

### 13.2 What makes it independent

[vectorised.py](src/bt/vectorised.py) differs from the event engine in four ways:
- it shares no code with the event path except the cost rates;
- it has **no per-bar Python loop**: only pandas operations, `cumsum`, `cumprod` and
  `groupby().cumsum()`;
- it works in **split-adjusted** prices, which it rebuilds itself from the split events, while
  the event engine uses as-traded prices with explicit split events;
- it uses a closed-form equity formula.

### 13.3 Derivation

The check runs under these assumptions: fractional shares, proportional costs only (buy and
sell rates r_b and r_s), fixed slippage k, next-open fills, weight 1 or 0.

For an episode entered at the open of day *d* and exited at the open of day *e*:

```
E    = equity at close of d−1 (all cash)
q    = E·a,   a = min( 1/C[d−1],  1/(O[d](1+k)(1+r_b)) )        sized at close, cut to cash
r    = E·b,   b = 1 − a·O[d](1+k)(1+r_b)                          cash left after the buy
equity[t] = E·(b + a·(C[t] + D[t]))              for d ≤ t < e,  D = dividends with ex-date in (d, t]
equity[e] = E·(b + a·(D[e] + O[e](1−k)(1−r_s)))
```

Everything is linear in E, so equity across episodes is E₀ × the cumulative product of
per-episode exit multipliers. The engine computes:
- episode ids with `entry.cumsum()`;
- `a` and `b` forward-filled from entry days;
- dividends accumulated per episode with `groupby(episode).cumsum()`;
- the equity at each entry with a shifted `cumprod`.

**Edge semantics that must match:**
- A dividend on the entry day is *not* received, because corporate actions are applied before
  that day's fill.
- A dividend on the exit day *is* received.

### 13.4 Why proportional costs only

A flat fee (the ₹15.34 DP charge) breaks the linearity in E. The vectorised engine therefore
refuses a non-proportional cost model and raises `ValueError` (this is tested). The cross-check
uses `CostModel.without_flat_fees()`, which keeps every real rate except the flat fee.

### 13.5 Measured agreement on real RELIANCE data (2,942 bars, 16 fills)

| Case | Event engine end equity | Vectorised end equity | Max relative difference, any bar |
|---|---|---|---|
| Real proportional costs + 5 bps slippage | ₹23,33,689.6067115185 | ₹23,33,689.6067115087 | 2.18 × 10⁻¹³ |
| Zero costs | ₹23,93,558.5330903544 | ₹23,93,558.533090019 | 2.16 × 10⁻¹³ |
| Whole shares + full costs incl. DP (event engine only) | ₹23,33,536.60 | – | – |

The last row shows the cost of realism: whole shares plus the flat DP fee changed the final
equity by only ₹153 on ₹23.3 lakh.

On synthetic data, 18 parametrised combinations (3 seeds × 3 cost/slippage settings × 2
parameter pairs) with two splits (2:1 and 5:1) and three dividends each all agree to
rtol 1e-9.

---

## 14. Analytics: formulas used

[analytics.py](src/bt/analytics.py), with 252 trading days a year:

| Metric | Formula |
|---|---|
| Daily return | r_t = equity_t / equity_(t−1) − 1 (close-to-close, total equity) |
| CAGR | (end / start)^(252 / n) − 1, where n = number of daily returns |
| Annualised volatility | std(r, ddof=1) × √252 |
| Sharpe | mean(r − rf/252) / std(r) × √252, with rf = 0 (stated in every report) |
| Sortino | mean(r − rf/252) / √mean(min(r − rf/252, 0)²) × √252 |
| Max drawdown | min(equity / cummax(equity) − 1), plus the peak and trough dates |
| Longest underwater | longest run of bars with drawdown < 0 |
| Calmar | CAGR / |max drawdown| |
| Turnover | Σ fill notional / mean equity / years |
| Costs ÷ equity | Σ costs / mean equity / years |
| Cost drag | CAGR(frictionless) − CAGR(with costs) |
| Round trips | FIFO lot matching per symbol; splits rescale open lots; both sides' costs allocated per share; dividends excluded (reported separately) |
| Hit rate, avg win/loss, profit factor | per round trip |
| Median and size-weighted trade return | added after problem 17.11 |
| Monthly returns | month-end resample; year column |

---

## 15. Reporting and reproducibility

`python backtest.py run <config>` runs 6 backtests and writes `reports/<name>/`:

| File | Contents |
|---|---|
| `report.html` | Self-contained page (charts embedded as base64 PNG): KPI tiles; equity curve (log scale, with costs vs frictionless vs NIFTY, with an out-of-sample marker); drawdown chart; metrics table (6 runs + 3 benchmark columns); cost breakdown; monthly returns heatmap; a strategy-specific section; data caveats; the full config |
| `fills.csv` | Every fill with all cost lines |
| `trades.csv` | FIFO round trips |
| `equity_with_costs.csv`, `equity_no_costs.csv` | Daily equity, cash, positions value, gross exposure, position count |
| `metrics.json` | All metrics for all runs, benchmark metrics, cost drag, code version |
| `config_used.yaml` | Exact config snapshot |

Each report also records:
- the cost source and the date it was checked;
- the data source, fetch time and range;
- the warm-up start date;
- the runtime;
- the **code version**: the git commit hash (with `-dirty` when there are uncommitted changes)
  inside a git repository, otherwise a SHA-256 of all `src/**/*.py`. This folder is not yet a
  git repository, so reports show the SHA-256.

**Chart design** follows a validated palette:
- the same three categorical colours for with costs, frictionless and benchmark;
- 1.6 pt lines and a recessive grid;
- a legend plus value labels at the line ends, which are nudged apart when they would overlap;
- log-scale ticks at 1, 2 and 5 × 10ⁿ;
- monthly cells shaded on a diverging blue/red scale around a neutral grey, with values printed
  so colour never carries meaning on its own.

---

## 16. Testing

**66 tests in about 1.3 s.** Synthetic data comes from a seeded generator,
`tests/conftest.py::make_bars`. It produces geometric random-walk prices, optional overnight
gaps, real-style splits and dividends, and a matching adjusted series. A `ScriptedStrategy`
emits preset weights on preset dates for hand-calculated tests.

| File | Tests | What it proves |
|---|---|---|
| [test_mini_backtest.py](tests/test_mini_backtest.py) | 5 | A 5-bar, 1-trade backtest worked out on paper. Target 100 shares at close 100 → cut to 97 at open 102 (10,210.20 needed vs 10,000 cash) → brokerage 9.894 → equity path 10,000 / 10,184.106 / 10,087.106 / 9,883.309 / 9,883.309 → trade P&L −116.691, which equals the equity change. Matches to 1e-9. |
| [test_lookahead.py](tests/test_lookahead.py) | 7 | History never extends past now; future bar requests raise; 0 future rows reachable; the view has no `advance` and no attribute injection; arrays are read-only; fills come after signals; `end` truncates the source |
| [test_vectorised_equality.py](tests/test_vectorised_equality.py) | 23 | 18 parametrised equality cases; corporate actions are actually exercised; costs only ever reduce equity (bar by bar); real RELIANCE equality; flat fees refused; proportional rate formula |
| [test_costs.py](tests/test_costs.py) | 8 | Delivery buy and sell breakdowns; round trip ₹237.821436 / 23.78 bps; intraday cap; fraction-not-percent guard; no negative costs; provenance recorded; breakdown addition |
| [test_risk.py](tests/test_risk.py) | 10 | 200% capped to 25%; gross cap (allowed 0.3 then 0.0); a cash account can't borrow; no shorting by default; shorting when enabled; exits before entries; fixed-notional and vol-target sizers; **orphan regression test**; carry-over gives up after max bars |
| [test_determinism.py](tests/test_determinism.py) | 9 | Identical results on re-run (momentum and mean reversion); **conservation: cash and positions rebuilt independently from the fill, dividend and split logs reproduce equity on every bar to 1e-10**; cash never negative; costs recorded; zero cost = pure price return to 1e-12; split keeps equity continuous; split between order and fill; dividend on the ex-date |
| [test_data_cleaning.py](tests/test_data_cleaning.py) | 4 | The scan flags an unexplained jump; the spin-off correction removes the false crash and pays holders; the rescale correction; drop-before |

---

## 17. Errors and problems encountered

Listed in the order they happened, each with symptom, cause, fix, and what it shows.

### 17.1 Yahoo rate-limited the first network probe

- **Symptom:** `curl https://query1.finance.yahoo.com/` returned HTTP **429** (Too Many
  Requests).
- **Cause:** Yahoo throttles anonymous requests; the root URL is not a real API endpoint.
- **Fix:** I tested through `yfinance` instead, which worked. The fetch script retries up to 3
  times with back-off (3 s, 6 s, 9 s) and sleeps 0.3 s between symbols. The full download of
  121 symbols completed without failures.

### 17.2 Delisted symbols are simply gone from the free source

- **Symptom:** `$HDFC.NS: possibly delisted; no timezone found`, and for TATAMOTORS
  `HTTP Error 404 ... Quote not found`. INFRATEL, LTIM, DHFL and others were also empty.
- **Cause:** Yahoo deletes symbols after delisting or merger. This is survivorship bias built
  into free data.
- **Fix:** it cannot be fully fixed without a paid point-in-time database. I reduced it by
  including 18 former index members still trading (several are big losers: YESBANK, IDEA, ZEEL),
  building the universe per date, and attempting 8 known delisted names so the gap is measured:
  9 symbols missing in total. The limitation is stated in every report.
- **What it shows:** knowing the limits of your data, and quantifying a bias instead of
  ignoring it.

### 17.3 Cost rates in secondary sources contradicted each other

- **Symptom:** blogs and calculators gave the NSE transaction charge as 0.00297%, 0.00307% or
  0.00322%. DP charges were quoted as "₹13.5 + GST" or "₹15.34". Some sources claimed 2026
  Budget changes to STT on derivatives.
- **Fix:** I read the primary source, Zerodha's charges page, directly and quoted its exact
  figures into the config with the date (2026-12-07): NSE 0.00307%, DP ₹15.34 including GST.
- **Unresolved:** the NSE circular NSE/FA/73061 (Feb 2026) timed out twice ("No data for 30s"),
  so its revised charges couldn't be checked. This is documented as an open cross-check.
- **What it shows:** the brief said "do NOT hard-code numbers from a blog", and the
  disagreement proved why.

### 17.4 Yahoo's "Close" is not the as-traded price

- **Symptom:** RELIANCE's close on 1 Jan 2015 came back as ~₹202, a small fraction of the
  ~₹880–900 the stock traded at then.
- **Cause:** Yahoo's `Close` (with `auto_adjust=False`) is still **split-adjusted**. RELIANCE
  had two 1:1 bonuses (2017 and 2024), a factor of 4. Yahoo also silently folds other events
  into history, such as the 2023 Jio Financial demerger.
- **Fix:** I rebuilt as-traded prices as close × F_t (section 4.2), stored F_t, and verified
  that every rebuilt drop larger than 35% coincides with a recorded split. Signals use the
  adjusted series. Non-split events folded into history are documented as a known limitation.
- **What it shows:** the brief's warning about adjusted prices for fills was real, and the free
  source made it harder than expected.

### 17.5 A latent crash: `math.floor(inf)`

- **Symptom (caught while writing, before any run):** the broker rounded the slippage model's
  participation cap with `math.floor`. For models without a cap, `max_fill_qty()` returns
  `inf`, and `math.floor(inf)` raises `OverflowError`.
- **Fix:** round only when the cap is finite (`math.isfinite(cap)`).

### 17.6 The package wouldn't import: macOS hides `.pth` files in `.venv`

- **Symptom:** after `pip install -e .`, running `python -m bt` gave `No module named bt`.
- **Diagnosis:** `ls -lO` showed the editable-install file `__editable__.bt-0.1.0.pth` carried
  the macOS **`hidden`** flag. Python 3.13+ skips hidden `.pth` files, so `src/` was never added
  to `sys.path`.
- **First fix attempt:** `chflags nohidden` worked for one run, then macOS re-applied the flag
  shortly afterwards.
- **Final fix:** a root-level launcher, [backtest.py](backtest.py), puts `src/` on the path
  itself, and pytest uses `pythonpath = ["src"]`. Both work regardless of the flag. This is
  documented in the README.
- **What it shows:** diagnosing environment problems at the OS level instead of reinstalling
  blindly.

### 17.7 A failing risk test, where the test was wrong

- **Symptom:** `test_gross_exposure_cap` expected gross exposure 1.2 after requesting
  3 × 50% with a 1.2× gross cap. It got 1.0.
- **Cause:** the engine was right. The risk manager allowed 120%, but the fill-time cash check
  correctly stopped a cash account from borrowing.
- **Fix:** I split it into two tests. One checks the gross cap at 0.8 (allowed weights 0.5,
  0.3, 0.0). The other checks that a cash account cannot exceed 100% exposure even when risk
  limits would allow 150%.
- **What it shows:** when a test fails, first establish whether the code or the test's
  assumption is wrong.

### 17.8 The big one: costs *increased* momentum returns (orphaned partial fills)

**Symptom.** The first real momentum run showed, impossibly:

| Period | With costs | Without costs |
|---|---|---|
| Full | +24.10% | +23.71% |
| In-sample | +27.49% | +25.72% |

**Diagnosis**, isolating each friction (in-sample):

| Variant | CAGR | Fills | Unfilled |
|---|---|---|---|
| Frictionless | 25.72% | 625 | 4 insufficient cash |
| Charges only, no slippage | 24.68% | – | 6 insufficient cash |
| **Slippage only** (volume model) | **28.34%** | – | 50 insufficient cash, 10 participation cap |
| Both | 27.49% | 631 | 50 insufficient cash, 9 participation cap |

Charges behaved correctly. The **slippage model added 2.6 percentage points a year**, so the
participation cap was the suspect. Listing every capped order showed 9 events, including:

```
2019-09-04 ADANIGREEN  order -45,814  unfilled 32,511
2016-11-02 TRENT       order  -3,838  unfilled  2,625
2015-07-02 CHOLAFIN    order  -1,499  unfilled    994
```

**Root cause.** Orders were day orders, so the unfilled part of a capped **sell** was
cancelled. The strategy had already removed the name from its holdings, so it never sent
another exit. The 32,511 ADANIGREEN shares became an **orphaned position**, never sold, and
rode ADANIGREEN's huge 2019–20 rally. That windfall is what made "slippage" add return.

**Fix.**
- Remainders cut for liquidity (or for a missing bar) now **carry over** and keep working on
  later bars, up to 20, as an execution desk would work a large order over several days.
- The broker returns `ExecutionResult(fill, carried_qty)`, and `Portfolio.order_resolved()`
  releases only the non-carried quantity.
- Orders gained an `attempt` counter.

**Result after the fix:**

| Period | With costs | Without costs |
|---|---|---|
| Full | +22.46% | +23.71% |
| In-sample | +24.62% | +25.72% |
| Out-of-sample | +19.12% | +20.37% |

So the bug had been adding 2.87 points a year to in-sample momentum (27.49% → 24.62%) and
1.64 points to the full period (24.10% → 22.46%). The same bug had also flattered mean reversion: in-sample with costs moved from −2.47% to
−5.02%.

**Regression tests:** `test_liquidity_limited_exit_keeps_working_until_flat` (entry and exit
both worked over several bars, ≤ 1,000 shares a day, buys = sells, no orphan) and
`test_carry_over_gives_up_after_max_bars`.

**What it shows:** the reconciliation mindset ("costs can only reduce equity") turned an
impossible number into a found bug. It is also the best answer to "your backtest looks great,
what do you check first?"

### 17.9 Three errors in the market data

A scan for one-day adjusted moves over 30% with no corporate action found 23 flags. Three were
data errors, each checked against news or exchange sources:

| Symbol | What the data showed | Reality | Fix |
|---|---|---|---|
| **TRENT** | Rebuilt close 6,418.50 on 31 Dec 2025 → 4,297.40 on 1 Jan 2026 (−33%) | A 1:2 bonus on 4 Jun 2026 (Yahoo's ratio 1.5 is correct), but Yahoo never adjusted history before 2026, so pre-2026 rebuilt prices were 1.5× too high. News confirms ~₹4,000–4,400 in early January 2026. | `rescale_before 2026-01-01, factor 1.5`: 3,205 rows divided by 1.5 (volume × 1.5). 31 Dec 2025 becomes 4,279.0. |
| **VEDL** | Close 773.60 on 29 Apr 2026 → open 289.50, close 271.55 on 30 Apr (−65%) | Demerger into separately listed businesses, ex-date 30 Apr 2026 (record date 1 May, a holiday) | `spinoff`: holders credited ₹484.10 a share (29 Apr close − 30 Apr open, the price set in NSE's special pre-open session); `adj_close` before that date × 0.3742 |
| **ADANIENT** | 3 Jun 2015 opening print 312.39 vs close 59.80 vs prior close 97.64; drop only partly adjusted | Demerger of ports, power and transmission businesses, record date 4 Jun 2015 | `drop_before 2015-06-04`: 593 rows removed; ADANIENT joins the universe once it has enough post-demerger history |

**Impact:** momentum out-of-sample CAGR moved from 19.12% to 20.45%. The strategy held VEDL
through the demerger and is now correctly credited ₹78.28 lakh, where before it took a fake
−65% loss.

**The other 20 flags were reviewed and judged real:**
- YESBANK: 6 days in Oct 2019 – Mar 2020 (moratorium and reconstruction);
- PNB, CANBK, BANKBARODA: 25 Oct 2017 (PSU-bank recapitalisation);
- INDUSINDBK: 26 Mar 2020;
- IDEA: 4 days (AGR dues);
- ZEEL: 3 days (Invesco/Sony merger news; Sony deal terminated);
- SAMMAANCAP: 3 days.

**Design choice:** corrections live in a cited YAML file, applied by a script, while the raw
download stays untouched. Every fix is reviewable and reversible.

### 17.10 The data-quality review matched too loosely

- **Symptom:** the first version marked a flagged move as "reviewed" if its *symbol* was in the
  reviewed list. A new bad tick on YESBANK in 2027 would have been waved through silently.
- **Fix:** the review list now has exact `(symbol, date)` pairs, and matching is date-exact. A
  test-style check confirms 20 reviewed and 0 unreviewed.

### 17.11 A suspicious trade statistic: average win +48%

- **Symptom:** momentum showed a 61% hit rate, +48% average win and −9.5% average loss. A
  back-of-envelope estimate (~55 trades a year at ~10% of equity each) implied returns far
  above the measured 23% CAGR.
- **Investigation:** I reconciled trade-level P&L with the equity curve:
  ```
  realised trade P&L  ₹8,80,24,931
  + dividends/spinoff ₹1,55,25,540
  + open positions    ₹4,96,650
  = total P&L         ₹10,40,47,121   ✓ (exactly end − start equity)
  ```
  Accounting was correct. The back-of-envelope was wrong: FIFO round trips are lot *slices* of
  very different sizes (median notional ₹14.6 lakh, up to ₹1.51 crore, down to ₹18,317). A few
  small, long-held lots returned +700–860% (ADANIGREEN bought December 2019; CGPOWER bought
  November 2020), and they dominate an unweighted mean.
- **Fix:** I added a **median trade return** (+4.57%) and a **size-weighted trade return**
  (+4.28%) to the metrics and report, and labelled the averages "(unweighted)".
- **What it shows:** some statistics are correct but misleading, and a report should present
  the honest version alongside them.

### 17.12 Chart defects found by looking at the rendered output

Rendering the reports in headless Chrome and inspecting them showed two problems:
- In the MA-cross equity chart, the end labels "239" and "233" overprinted each other. **Fix:**
  labels are placed in pixel space with a minimum 11 pt gap.
- The log-scale y-axis showed a single tick label ("100") across a 70–300 range. **Fix:** a
  `LogLocator` with ticks at 1, 2 and 5 × 10ⁿ.

### 17.13 Overstated claims in my own documentation

An audit for this deep dive, re-deriving every number from the code, found two claims in the
README that were wrong:
- *"36 combinations"* of parameters in the equality test. pytest collection shows **18**
  (3 × 3 × 2). Corrected.
- The RELIANCE cross-check covering *"two bonus issues"*. The strategy held through only
  **one** (Sep 2017); it had sold on 24 Oct 2024, four days before the Oct 2024 bonus.
  Corrected.

**What it shows:** documentation needs the same verification as code.

### Summary

| # | Problem | Type | Impact if missed |
|---|---|---|---|
| 17.1 | HTTP 429 | Environment | None |
| 17.2 | Delisted names missing | Data / bias | Inflated multi-stock results (documented) |
| 17.3 | Conflicting cost sources | Research | Wrong costs |
| 17.4 | Yahoo Close is split-adjusted | Data semantics | Wrong share counts, fake crashes |
| 17.5 | `floor(inf)` | Code | Crash |
| 17.6 | Hidden `.pth` on macOS | Environment | Unrunnable package |
| 17.7 | Wrong test assumption | Test | None (the engine was right) |
| 17.8 | **Orphaned partial fills** | **Engine bug** | **+1.6 to +2.9 percentage points/yr fake momentum return** |
| 17.9 | TRENT / VEDL / ADANIENT data errors | Data | Fake crashes; −1.3 points/yr out-of-sample for momentum |
| 17.10 | Loose review matching | Data QA | Future bad ticks missed |
| 17.11 | Misleading trade average | Reporting | Wrong impression of the edge |
| 17.12 | Overlapping labels, sparse axis | Presentation | Unreadable chart |
| 17.13 | Overstated README claims | Documentation | Credibility |

---

## 18. Known limitations

1. **Survivorship bias remains**: 9 delisted names are unavailable from the free source. A paid
   point-in-time database with historical index membership would fix this.
2. **Index membership is not point-in-time.** The universe is "names that are large today plus
   former members still listed", not the actual NIFTY 100 on each date.
3. **Cost rates are today's**, applied to all history; STT and stamp duty are not rounded.
4. **Some non-split events are folded into Yahoo history** (for example the RELIANCE/Jio
   Financial demerger in 2023), so early as-traded prices for those names differ from exchange
   prints. Returns stay consistent.
5. **Demergers are modelled as cash** at the pre-open discovered value, not as holdings of the
   new shares.
6. **Sharpe uses rf = 0**, which flatters every strategy relative to Indian T-bills.
7. **The benchmark is a price index**, not total return.
8. **Daily bars only**: no intraday modelling, and no auction or circuit-limit logic (a stock at
   its upper circuit cannot actually be bought).
9. **Delisted holdings** would be marked at their last price forever; carry-over gives up after
   20 bars.
10. **No parameter sweep or walk-forward** yet; bundled parameters are textbook defaults.

Natural next steps:
- walk-forward optimisation with out-of-sample decay reporting;
- a T-bill risk-free series;
- the NIFTY total-return index;
- circuit-limit-aware fills;
- point-in-time membership;
- parallel parameter sweeps.

---

## 19. Interview questions, answered with this project

**What is look-ahead bias and how did you prevent it?**
Using information that was not available at decision time. Here it is structural: strategies
get a `MarketView` over a store that starts empty and is filled one bar per `advance()`. Future
rows are NaN in the only store they can reach. Fills happen on the next bar, and month-end
rebalancing uses the first bar of the new month to avoid calendar look-ahead. A test strategy
that tries to cheat three different ways finds nothing.

**What is survivorship bias, and did you have it?**
Testing only on today's survivors. Yes, partly: Yahoo has deleted HDFC, DHFL, TATAMOTORS and
6 others. I measured it by requesting them, reduced it by including former members such as
YESBANK and IDEA, built the universe per date, and flagged the momentum result as an upper
bound.

**Why event-driven when vectorised is faster?**
Realism (cash limits, whole shares, participation caps, corporate actions mid-order) and path
dependence (the mean-reversion stop-loss and holding counters), and the same strategy code
could run live. I kept a vectorised engine to cross-check: it agrees to 2 × 10⁻¹³ on real data.

**How do you compute Sharpe, and why √252?**
Mean daily excess return divided by the standard deviation of daily returns, times √252. If
daily returns are roughly independent, the annual mean scales with 252 and the annual standard
deviation with √252, so the ratio scales with √252. I used rf = 0 and say so; with Indian
T-bills well above zero, that flatters every strategy.

**Your strategy has a Sharpe of 3. What do you check first?**
Look-ahead, costs, survivorship, data errors, overfitting, then out-of-sample. I can point to
a real case: momentum earned *more* with costs than without. That was an order-handling bug
(orphaned partial fills) worth 1.6–2.9 points a year. Then there were three data errors
(TRENT, VEDL, ADANIENT) that created fake crashes.

**What is the cost drag, and why does it matter in India?**
About 23.8 bps per delivery round trip, of which STT is 20 bps; brokerage is zero. Drag is
therefore turnover × ~0.12% a side: 0.23%/yr for MA cross, 1.13%/yr for momentum and 4.45%/yr
for mean reversion. The last one turned break-even into −3.8% a year.

**How would you speed it up for 5,000 stocks × 20 years?**
The store is already NumPy arrays (dates × symbols) with index-based history and no per-bar
pandas work: 110 symbols × 12 years runs in 0.2–1.9 s. Next steps: profile first, vectorise
the cross-section inside each bar (score all symbols in one array operation), run parameter
sweeps across processes, and use memory-mapped Parquet or Arrow.

**How would Operations use this?**
Every fill carries a line-by-line cost breakdown (STT, exchange, SEBI, IPFT, stamp, GST, DP)
that reconciles against a contract note. Every report records the config, cost-rate date, data
provenance and code version.

**Tell me about a bug you found.**
Section 17.8. Use the table: symptom (costs raised returns), isolation (charges only vs
slippage only), root cause (ADANIGREEN, 32,511 unsold shares in Sep 2019), fix (carry-over),
regression test.

---

## 20. File map

```
Event Driven Backtesting Engine/
├── README.md                          overview and results
├── DEEP_DIVE_Event_Driven_Backtesting_Engine.md   this document
├── backtest.py                        entry point (run | run-all | crosscheck)
├── pyproject.toml                     package, dependencies, pytest config
├── config/
│   ├── costs_india_equity.yaml        delivery + intraday rates, source, date checked
│   ├── data_corrections.yaml          TRENT / VEDL / ADANIENT fixes + 20 reviewed real moves
│   ├── universe_nse.yaml              121 requested symbols in 3 groups
│   ├── example_ma_cross.yaml
│   ├── example_momentum.yaml
│   └── example_mean_reversion.yaml
├── scripts/
│   ├── fetch_data.py                  Yahoo → data/raw/*.parquet (+ as-traded rebuild), then cleans
│   └── clean_data.py                  corrections + quality scan → data/*.parquet, data_quality.json
├── src/bt/
│   ├── events.py      MarketEvent, SignalEvent, OrderEvent, FillEvent, CostBreakdown
│   ├── data.py        BarStore, MarketView, PanelDataHandler, ParquetDataHandler (DuckDB), CSVDataHandler
│   ├── strategy.py    Strategy base class (template method)
│   ├── strategies/    ma_cross.py, momentum.py, mean_reversion.py
│   ├── risk.py        sizers + RiskManager
│   ├── portfolio.py   signals→orders, fills, corporate actions, MTM
│   ├── execution.py   SimulatedBroker, fill rules, carry-over
│   ├── costs.py       CostModel
│   ├── slippage.py    4 slippage models
│   ├── engine.py      Backtest event loop
│   ├── vectorised.py  closed-form reference engine
│   ├── analytics.py   metrics, FIFO round trips, monthly table
│   ├── runner.py      config → objects; 6-run experiment
│   ├── report.py      HTML report + artefacts + code version
│   └── cli.py         commands, cross-check, strategy-specific report sections
├── tests/             66 tests across 7 files + conftest (synthetic data, scripted strategy)
├── data/              raw/ (untouched download), cleaned Parquet, fetch_log.json, data_quality.json
└── reports/           one folder per strategy: report.html, fills.csv, trades.csv, equity CSVs, metrics.json, config_used.yaml
```
