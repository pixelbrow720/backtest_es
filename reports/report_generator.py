"""Comprehensive report generator (Section 9).

Produces:
    9.1 overall summary stats
    9.2 per-scenario breakdown
    9.3 yearly + monthly tables
    9.4 prop-firm account simulation summary + equity curve
    9.5 trade distributions (P&L histogram, duration, hour heatmap, day-of-week)
    9.6 robustness (walk-forward, slippage sensitivity, threshold sensitivity)
The output is a directory containing:
    summary.json        - canonical summary numbers
    trades.csv          - every closed trade
    *.png / *.html      - charts
    report.md           - human-readable markdown report
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from account.account_simulator import AccountSimulator
from backtest.backtest_runner import BacktestResult


# --------------------------------------------------------------------------
# Summary statistics
# --------------------------------------------------------------------------
def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def summary_stats(trades: pd.DataFrame, account: AccountSimulator) -> dict[str, Any]:
    if trades.empty:
        out = dict.fromkeys(
            [
                "total_trading_days",
                "total_trades",
                "win_rate",
                "profit_factor",
                "net_pnl",
                "max_drawdown_intraday",
                "max_drawdown_daily",
                "average_win",
                "average_loss",
                "largest_win",
                "largest_loss",
                "average_trade_duration_min",
                "sharpe_ratio",
                "calmar_ratio",
                "expectancy",
            ],
            0.0,
        )
        return out

    wins = trades[trades["pnl_dollars"] > 0]
    losses = trades[trades["pnl_dollars"] < 0]
    total_win = wins["pnl_dollars"].sum()
    total_loss = -losses["pnl_dollars"].sum()
    net = trades["pnl_dollars"].sum()
    durations = trades["duration_seconds"].dropna() / 60.0

    # Daily P&L and equity curve.
    daily_pnl = trades.groupby("session_date")["pnl_dollars"].sum().sort_index()
    # Intraday drawdown approximated as min(cum_pnl_within_day) per day.
    intraday_dd = 0.0
    for _, group in trades.groupby("session_date"):
        running = 0.0
        local_min = 0.0
        for v in group["pnl_dollars"]:
            running += v
            if running < local_min:
                local_min = running
        if local_min < intraday_dd:
            intraday_dd = local_min

    # Daily drawdown from equity curve.
    eq = pd.Series([eq for _, eq in account.equity_curve])
    if len(eq) > 1:
        running_max = eq.cummax()
        max_dd_dollars = float((eq - running_max).min())
    else:
        max_dd_dollars = 0.0

    # Sharpe + Calmar based on DAILY returns (since most days hold 0..N trades).
    if len(daily_pnl) > 1:
        rets = daily_pnl / max(account.state.starting_equity, 1.0)
        sharpe = _safe_div(rets.mean(), rets.std()) * math.sqrt(252)
    else:
        sharpe = 0.0
    if abs(max_dd_dollars) > 0:
        calmar = _safe_div(net, abs(max_dd_dollars))
    else:
        calmar = float("nan")

    return {
        "total_trading_days": int(trades["session_date"].nunique()),
        "total_trades": int(len(trades)),
        "win_rate": float(len(wins) / len(trades)),
        "profit_factor": _safe_div(total_win, total_loss),
        "net_pnl": float(net),
        "max_drawdown_daily": float(max_dd_dollars),
        "max_drawdown_intraday": float(intraday_dd),
        "average_win": float(wins["pnl_dollars"].mean()) if len(wins) else 0.0,
        "average_loss": float(losses["pnl_dollars"].mean()) if len(losses) else 0.0,
        "largest_win": float(trades["pnl_dollars"].max()),
        "largest_loss": float(trades["pnl_dollars"].min()),
        "average_trade_duration_min": float(durations.mean()) if len(durations) else 0.0,
        "sharpe_ratio": float(sharpe),
        "calmar_ratio": float(calmar) if not math.isnan(calmar) else None,
        "expectancy": _safe_div(net, len(trades)),
    }


def per_scenario_stats(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(
            columns=["scenario", "n_trades", "win_rate", "avg_pnl", "profit_factor", "net_pnl"]
        )
    rows = []
    for sc, group in trades.groupby("scenario"):
        wins = group[group["pnl_dollars"] > 0]
        losses = group[group["pnl_dollars"] < 0]
        rows.append(
            {
                "scenario": int(sc),
                "n_trades": int(len(group)),
                "win_rate": float(len(wins) / len(group)),
                "avg_pnl": float(group["pnl_dollars"].mean()),
                "profit_factor": _safe_div(
                    wins["pnl_dollars"].sum(), -losses["pnl_dollars"].sum()
                ),
                "net_pnl": float(group["pnl_dollars"].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("scenario").reset_index(drop=True)


def monthly_table(trades: pd.DataFrame, account: AccountSimulator) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["session_date"] = pd.to_datetime(t["session_date"])
    t["year_month"] = t["session_date"].dt.to_period("M")
    rows = []
    days = pd.DataFrame(
        {
            "date": [d for d, _ in account.equity_curve],
            "equity": [eq for _, eq in account.equity_curve],
        }
    )
    days["year_month"] = pd.to_datetime(days["date"]).dt.to_period("M")
    for ym, group in t.groupby("year_month"):
        wins = group[group["pnl_dollars"] > 0]
        day_recs = [
            account.days[d]
            for d in group["session_date"].dt.date.unique()
            if d in account.days
        ]
        rows.append(
            {
                "year_month": str(ym),
                "trades": int(len(group)),
                "wins": int(len(wins)),
                "win_rate": float(len(wins) / len(group)) if len(group) else 0.0,
                "net_pnl": float(group["pnl_dollars"].sum()),
                "locked_days": int(sum(1 for d in day_recs if d.locked)),
                "cap_days": int(sum(1 for d in day_recs if d.cap_hit)),
            }
        )
    return pd.DataFrame(rows)


def hour_of_day_breakdown(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["entry_ts"] = pd.to_datetime(t["entry_ts"], utc=True)
    t["hour_et"] = t["entry_ts"].dt.tz_convert("US/Eastern").dt.hour
    rows = []
    for h, group in t.groupby("hour_et"):
        wins = group[group["pnl_dollars"] > 0]
        rows.append(
            {
                "hour_et": int(h),
                "n_trades": int(len(group)),
                "wins": int(len(wins)),
                "win_rate": float(len(wins) / len(group)) if len(group) else 0.0,
                "net_pnl": float(group["pnl_dollars"].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("hour_et").reset_index(drop=True)


def dow_breakdown(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["session_date"] = pd.to_datetime(t["session_date"])
    t["dow"] = t["session_date"].dt.day_name()
    rows = []
    for d, group in t.groupby("dow"):
        wins = group[group["pnl_dollars"] > 0]
        rows.append(
            {
                "day_of_week": d,
                "n_trades": int(len(group)),
                "wins": int(len(wins)),
                "win_rate": float(len(wins) / len(group)) if len(group) else 0.0,
                "net_pnl": float(group["pnl_dollars"].sum()),
            }
        )
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    df = pd.DataFrame(rows)
    df["__order"] = df["day_of_week"].map({d: i for i, d in enumerate(order)}).fillna(99)
    return df.sort_values("__order").drop(columns="__order").reset_index(drop=True)


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def _save_equity_curve(account: AccountSimulator, out: Path) -> None:
    if not account.equity_curve:
        return
    dates = [d for d, _ in account.equity_curve]
    eq = [v for _, v in account.equity_curve]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(dates, eq, lw=1.2)
    if account.state.eval_pass_date is not None:
        ax.axvline(account.state.eval_pass_date, color="green", ls="--", alpha=0.7, label="EVAL passed")
    if account.state.breach_date is not None:
        ax.axvline(account.state.breach_date, color="red", ls="--", alpha=0.7, label="Breach")
    ax.set_title("Account equity curve")
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity ($)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "equity_curve.png", dpi=120)
    plt.close(fig)


def _save_monthly_pnl(trades: pd.DataFrame, out: Path) -> None:
    if trades.empty:
        return
    t = trades.copy()
    t["session_date"] = pd.to_datetime(t["session_date"])
    monthly = (
        t.set_index("session_date")["pnl_dollars"].resample("ME").sum().reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in monthly["pnl_dollars"]]
    ax.bar(monthly["session_date"], monthly["pnl_dollars"], width=20, color=colors)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_title("Monthly net P&L")
    ax.set_xlabel("Month")
    ax.set_ylabel("Net P&L ($)")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "monthly_pnl.png", dpi=120)
    plt.close(fig)


def _save_pnl_histogram(trades: pd.DataFrame, out: Path) -> None:
    if trades.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(trades["pnl_dollars"].values, bins=40, color="#1f77b4", edgecolor="white")
    ax.axvline(0, color="black", lw=0.5)
    ax.set_title("Per-trade P&L distribution")
    ax.set_xlabel("P&L ($)")
    ax.set_ylabel("Trade count")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "pnl_histogram.png", dpi=120)
    plt.close(fig)


def _save_duration_histogram(trades: pd.DataFrame, out: Path) -> None:
    if trades.empty:
        return
    dur = (trades["duration_seconds"].dropna() / 60.0).clip(upper=120)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(dur.values, bins=30, color="#9467bd", edgecolor="white")
    ax.set_title("Trade duration distribution (clipped at 120 min)")
    ax.set_xlabel("Duration (min)")
    ax.set_ylabel("Trade count")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "duration_histogram.png", dpi=120)
    plt.close(fig)


def _save_hour_heatmap(trades: pd.DataFrame, out: Path) -> None:
    if trades.empty:
        return
    h = hour_of_day_breakdown(trades)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(h["hour_et"], h["net_pnl"], color="#1f77b4")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_title("Net P&L by entry hour (ET)")
    ax.set_xlabel("Hour (ET)")
    ax.set_ylabel("Net P&L ($)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "hour_net_pnl.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------
# Robustness
# --------------------------------------------------------------------------
def walk_forward_split(
    trades: pd.DataFrame, account: AccountSimulator, n_periods: int = 5
) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["session_date"] = pd.to_datetime(t["session_date"])
    dates = sorted(t["session_date"].dt.date.unique())
    if not dates:
        return pd.DataFrame()
    chunks = np.array_split(dates, n_periods)
    rows = []
    for i, chunk in enumerate(chunks, start=1):
        if len(chunk) == 0:
            continue
        start, end = chunk[0], chunk[-1]
        mask = (t["session_date"].dt.date >= start) & (t["session_date"].dt.date <= end)
        sub = t.loc[mask]
        if sub.empty:
            continue
        wins = sub[sub["pnl_dollars"] > 0]
        losses = sub[sub["pnl_dollars"] < 0]
        rows.append(
            {
                "period": i,
                "start": str(start),
                "end": str(end),
                "n_days": len(chunk),
                "n_trades": int(len(sub)),
                "win_rate": float(len(wins) / len(sub)),
                "net_pnl": float(sub["pnl_dollars"].sum()),
                "profit_factor": _safe_div(
                    wins["pnl_dollars"].sum(), -losses["pnl_dollars"].sum()
                ),
                "expectancy": _safe_div(sub["pnl_dollars"].sum(), len(sub)),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Markdown report
# --------------------------------------------------------------------------
def write_markdown_report(
    out_dir: Path,
    summary: dict[str, Any],
    per_scenario: pd.DataFrame,
    monthly: pd.DataFrame,
    walk_fwd: pd.DataFrame | None,
    slippage_sens: pd.DataFrame | None,
    thresh_sens: pd.DataFrame | None,
    account: AccountSimulator,
    config: Mapping[str, Any] | None = None,
) -> None:
    lines: list[str] = []
    lines.append("# ES Micro Futures Backtest Report")
    lines.append("")
    lines.append("## 9.1 Summary statistics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    for k, v in summary.items():
        if isinstance(v, float):
            lines.append(f"| {k} | {v:,.4f} |")
        else:
            lines.append(f"| {k} | {v} |")
    lines.append("")

    lines.append("## 9.2 Per-scenario statistics")
    lines.append("")
    if not per_scenario.empty:
        lines.append(per_scenario.to_markdown(index=False))
    else:
        lines.append("_No trades._")
    lines.append("")

    lines.append("## 9.3 Monthly statistics")
    lines.append("")
    if not monthly.empty:
        lines.append(monthly.to_markdown(index=False))
    else:
        lines.append("_No trades._")
    lines.append("")

    lines.append("## 9.4 Prop-firm account simulation")
    lines.append("")
    lines.append(f"- Starting equity: ${account.state.starting_equity:,.2f}")
    lines.append(f"- Final equity: ${account.state.equity:,.2f}")
    lines.append(f"- Phase: {account.state.phase}")
    if account.state.eval_pass_date is not None:
        lines.append(f"- EVAL passed: {account.state.eval_pass_date}")
    if account.state.breach_date is not None:
        lines.append(f"- Breach date: {account.state.breach_date}")
    lines.append(f"- Cumulative funded profit: ${account.state.cumulative_profit:,.2f}")
    lines.append(f"- Total withdrawn: ${account.state.total_withdrawn:,.2f}")
    lines.append(f"- Withdrawal count: {account.state.withdrawal_count}")
    lines.append(f"- Winning days: {account.state.winning_days}")
    lines.append("")
    lines.append("![Equity curve](equity_curve.png)")
    lines.append("")

    lines.append("## 9.5 Distributions")
    lines.append("")
    lines.append("![P&L histogram](pnl_histogram.png)")
    lines.append("")
    lines.append("![Duration histogram](duration_histogram.png)")
    lines.append("")
    lines.append("![Hourly net P&L](hour_net_pnl.png)")
    lines.append("")
    lines.append("![Monthly P&L](monthly_pnl.png)")
    lines.append("")

    if walk_fwd is not None or slippage_sens is not None or thresh_sens is not None:
        lines.append("## 9.6 Robustness")
        lines.append("")
        if walk_fwd is not None and not walk_fwd.empty:
            lines.append("### Walk-forward analysis (5 periods)")
            lines.append("")
            lines.append(walk_fwd.to_markdown(index=False))
            lines.append("")
        if slippage_sens is not None and not slippage_sens.empty:
            lines.append("### Slippage sensitivity")
            lines.append("")
            lines.append(slippage_sens.to_markdown(index=False))
            lines.append("")
        if thresh_sens is not None and not thresh_sens.empty:
            lines.append("### Threshold sensitivity")
            lines.append("")
            lines.append(thresh_sens.to_markdown(index=False))
            lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines))


# --------------------------------------------------------------------------
# Public entry-point
# --------------------------------------------------------------------------
def generate_full_report(
    result: BacktestResult,
    out_dir: str | os.PathLike,
    slippage_sens: pd.DataFrame | None = None,
    thresh_sens: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Write the full report set to ``out_dir`` and return summary dict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    trades = result.trades_df()
    trades.to_csv(out / "trades.csv", index=False)

    summary = summary_stats(trades, result.account)
    per_scenario = per_scenario_stats(trades)
    monthly = monthly_table(trades, result.account)
    walk_fwd = walk_forward_split(trades, result.account, n_periods=5)

    # Charts
    _save_equity_curve(result.account, out)
    _save_monthly_pnl(trades, out)
    _save_pnl_histogram(trades, out)
    _save_duration_histogram(trades, out)
    _save_hour_heatmap(trades, out)

    # Save tables.
    per_scenario.to_csv(out / "per_scenario.csv", index=False)
    monthly.to_csv(out / "monthly.csv", index=False)
    walk_fwd.to_csv(out / "walk_forward.csv", index=False)
    if slippage_sens is not None:
        slippage_sens.to_csv(out / "slippage_sensitivity.csv", index=False)
    if thresh_sens is not None:
        thresh_sens.to_csv(out / "threshold_sensitivity.csv", index=False)

    payload: dict[str, Any] = {
        "summary": summary,
        "per_scenario": per_scenario.to_dict(orient="records"),
        "monthly": monthly.to_dict(orient="records"),
        "walk_forward": walk_fwd.to_dict(orient="records"),
        "account": {
            "starting_equity": result.account.state.starting_equity,
            "final_equity": result.account.state.equity,
            "phase": result.account.state.phase,
            "eval_pass_date": str(result.account.state.eval_pass_date)
            if result.account.state.eval_pass_date
            else None,
            "breach_date": str(result.account.state.breach_date)
            if result.account.state.breach_date
            else None,
            "winning_days": result.account.state.winning_days,
            "withdrawal_count": result.account.state.withdrawal_count,
            "total_withdrawn": result.account.state.total_withdrawn,
        },
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2, default=str))

    write_markdown_report(
        out_dir=out,
        summary=summary,
        per_scenario=per_scenario,
        monthly=monthly,
        walk_fwd=walk_fwd,
        slippage_sens=slippage_sens,
        thresh_sens=thresh_sens,
        account=result.account,
    )

    return payload
