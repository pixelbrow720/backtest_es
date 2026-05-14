"""Slippage- and threshold-sensitivity sweeps (Section 9.6)."""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable

import pandas as pd

from backtest.backtest_runner import BacktestConfig, run_backtest


def _summary_for_trades(trades: pd.DataFrame, label: str) -> dict:
    if trades.empty:
        return {
            "label": label,
            "n_trades": 0,
            "net_pnl": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
        }
    wins = trades[trades["pnl_dollars"] > 0]
    losses = trades[trades["pnl_dollars"] < 0]
    total_w = wins["pnl_dollars"].sum()
    total_l = -losses["pnl_dollars"].sum()
    return {
        "label": label,
        "n_trades": int(len(trades)),
        "net_pnl": float(trades["pnl_dollars"].sum()),
        "win_rate": float(len(wins) / len(trades)),
        "profit_factor": float(total_w / total_l) if total_l else 0.0,
        "expectancy": float(trades["pnl_dollars"].mean()),
    }


def slippage_sensitivity(
    base_config: BacktestConfig,
) -> pd.DataFrame:
    """Run the engine with three slippage regimes (Section 9.6 #2)."""
    rows: list[dict] = []
    # a) slippage always 0
    cfg_a = replace(base_config, scenario_config=replace(base_config.scenario_config, forced_slippage=0.0))
    res_a = run_backtest(cfg_a)
    rows.append(_summary_for_trades(res_a.trades_df(), "slippage=0"))
    # b) distribution (default)
    cfg_b = replace(base_config, scenario_config=replace(base_config.scenario_config, forced_slippage=None))
    res_b = run_backtest(cfg_b)
    rows.append(_summary_for_trades(res_b.trades_df(), "slippage=distribution"))
    # c) slippage always 4 ticks (1.0 pt) - worst case
    cfg_c = replace(base_config, scenario_config=replace(base_config.scenario_config, forced_slippage=1.0))
    res_c = run_backtest(cfg_c)
    rows.append(_summary_for_trades(res_c.trades_df(), "slippage=1.00pt"))
    return pd.DataFrame(rows)


def threshold_sensitivity(
    base_config: BacktestConfig,
    absorption_grid: Iterable[int] = (50, 100, 150, 200),
    acceptance_grid: Iterable[int] = (50, 100, 150),
) -> pd.DataFrame:
    """Sweep absorption + acceptance thresholds independently."""
    rows: list[dict] = []
    # Sweep absorption (acceptance fixed at base).
    for thr in absorption_grid:
        cfg = replace(
            base_config,
            scenario_config=replace(
                base_config.scenario_config,
                absorption_threshold=thr,
            ),
        )
        res = run_backtest(cfg)
        s = _summary_for_trades(res.trades_df(), f"abs_thr={thr}")
        s["param"] = "absorption_threshold"
        s["value"] = thr
        rows.append(s)
    # Sweep acceptance (absorption fixed at base).
    for thr in acceptance_grid:
        cfg = replace(
            base_config,
            scenario_config=replace(
                base_config.scenario_config,
                acceptance_threshold=thr,
            ),
        )
        res = run_backtest(cfg)
        s = _summary_for_trades(res.trades_df(), f"acc_thr={thr}")
        s["param"] = "acceptance_threshold"
        s["value"] = thr
        rows.append(s)
    return pd.DataFrame(rows)
