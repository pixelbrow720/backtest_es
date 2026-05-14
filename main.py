"""CLI entry point for the ES Micro Futures backtest engine.

Usage:
    python main.py --data-root data/tbbo --out artifacts/run1
    python main.py --start 2020-05-13 --end 2020-12-31
    python main.py --no-robustness        # skip slippage/threshold sweeps
"""

from __future__ import annotations

import argparse
import datetime as _dt
import logging
import sys
from pathlib import Path

from backtest.backtest_runner import BacktestConfig, run_backtest
from engine.scenario_engine import ScenarioEngineConfig
from reports.report_generator import generate_full_report
from reports.robustness import slippage_sensitivity, threshold_sensitivity


def _parse_date(s: str) -> _dt.date:
    return _dt.date.fromisoformat(s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ES Micro Futures backtest")
    parser.add_argument("--data-root", default="data/tbbo", help="Root dir with RTH TBBO parquet files")
    parser.add_argument(
        "--eth-data-root",
        default="data/eth",
        help="Root dir with ETH 1m OHLCV parquet files (empty string disables OVN)",
    )
    parser.add_argument("--start", type=_parse_date, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=_parse_date, default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument("--out", default="artifacts/run", help="Output directory for the report")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--starting-equity", type=float, default=25_000.0)
    parser.add_argument(
        "--phase",
        choices=["EVAL", "FUNDED"],
        default="EVAL",
    )
    parser.add_argument(
        "--no-robustness",
        action="store_true",
        help="Skip the slippage + threshold sensitivity sweeps",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("main")

    eth_root = args.eth_data_root if args.eth_data_root else None
    base_config = BacktestConfig(
        data_root=args.data_root,
        eth_data_root=eth_root,
        start_date=args.start,
        end_date=args.end,
        starting_equity=args.starting_equity,
        starting_phase=args.phase,
        seed=args.seed,
        scenario_config=ScenarioEngineConfig(),
    )

    log.info("Running base backtest")
    result = run_backtest(base_config)
    log.info(
        "Base run: days=%d no_trade=%d trades=%d eq=$%.2f phase=%s",
        result.days_processed,
        result.no_trade_days,
        len(result.trades),
        result.account.state.equity,
        result.account.state.phase,
    )

    slippage_df = None
    thresh_df = None
    if not args.no_robustness:
        log.info("Running slippage sensitivity")
        slippage_df = slippage_sensitivity(base_config)
        log.info("Running threshold sensitivity")
        thresh_df = threshold_sensitivity(base_config)

    out = Path(args.out)
    log.info("Writing report to %s", out)
    generate_full_report(
        result,
        out_dir=out,
        slippage_sens=slippage_df,
        thresh_sens=thresh_df,
    )
    log.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
