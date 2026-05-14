# ES Micro Futures Backtest Engine

Complete, modular backtest engine for testing a tick-data trading strategy on
ES (E-mini S&P 500 Micro Futures). Built per the user-provided 10-section
specification:

* **Section 1** — Parse Databento TBBO ticks into 5-pt (20-tick) range bars
  with full per-tick-level footprint (bid/ask vol per price).
* **Section 1.3** — Tick-pure (not bar-resampled) volume profile per RTH
  session, with VAL/VAH/POC and a 70% value area.
* **Section 1.4 / 2** — Virgin levels over the last 7 RTH sessions + OVN
  high/low + sweep tracking + previous-session VAH/VAL/POC, all combined
  into one sorted active key-level set.
* **Section 3** — Absorption (top/bottom-5 ticks delta ≥ 100) and
  acceptance/rejection (volume at level vs 100) detectors.
* **Sections 4 & 5** — General TP logic with distance buckets, plus
  stochastic slippage SL.
* **Section 6** — Five entry scenarios (1–5) with LONG and SHORT mirrors;
  full state machines (acceptance → wait-for-absorption → optional sweep
  → entry).
* **Section 7** — One position at a time, $5/pt P&L (per spec formula),
  EOD market-close.
* **Section 8** — Prop-firm account simulator: $250-trail daily lock,
  $1k daily drawdown floor, $500 daily profit cap, EVAL ($25 k →
  $26.5 k) → FUNDED reset, winning-day tracking + withdrawal estimator.
* **Section 9** — Full report: summary stats (PF, Sharpe, Calmar,
  expectancy …), per-scenario, per-month, equity curve, distributions,
  walk-forward analysis, slippage sensitivity, threshold sensitivity.

## Quick start

```bash
# Run on a sample window (e.g. 2020):
python main.py \
    --data-root data/tbbo \
    --start 2020-05-13 \
    --end 2020-12-31 \
    --out artifacts/sample_2020 \
    --no-robustness

# Full 5-year run with robustness:
python main.py --out artifacts/full_5y
```

## Repository layout

```
backtest_es/
├── engine/                # tick parsing, profile, key levels, signals, TP/SL, scenarios
├── account/               # prop-firm account simulator
├── backtest/              # orchestrator that glues modules together
├── reports/               # report + robustness sweeps
├── tests/                 # unit tests (20 + smoke)
├── scripts/               # Section-10 validation script
├── data/tbbo/             # parquet ticks (gitignored)
├── artifacts/             # report outputs (only sample_2020 committed)
└── main.py                # CLI entry point
```

## Tests

```bash
python -m pytest tests/ -v
python scripts/section10_validation.py   # spec Section 10 checklist
```

## Data

The Databento TBBO ES dataset is 5 years × ~400 k ticks/day = ~500 M ticks
(2.27 GB extracted).  It is **not** committed to git.  The expected layout
is:

```
data/tbbo/
├── 2020/05/tbbo_2020-05-13.parquet
├── 2020/05/tbbo_2020-05-14.parquet
├── …
└── 2025/05/tbbo_2025-05-12.parquet
```

Each file has columns: `ts, session_date, bid_px, bid_sz, ask_px, ask_sz,
price, size, side, action`.

> **Note on OVN data.** The dataset shipped by the user only covers RTH
> hours (≈ 09:30–16:00 ET).  The engine fully implements OVN High/Low,
> Sweep High/Low and OVN-based scenario triggers, but those features are
> dormant when no OVN data is fed in.  If the OVN feed is added later
> (e.g. by fetching `GLBX.MDP3` data via the Databento API), no code
> changes are needed — just pass the OVN `pd.DataFrame` to
> `backtest_runner.run_backtest` via the orchestrator hook.

## Sample run

`artifacts/sample_2020/` contains the report for the first 8 months of
data (May–Dec 2020) for quick validation. The full 5-year report will be
added once the long run completes.
