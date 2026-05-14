"""Orchestrator: glues all engine modules together.

Iterates parquet files in chronological order, reconstructs range bars,
computes volume profile, builds key levels, runs scenario engine, and
applies the resulting trades through the account simulator.  Produces a
list of :class:`Trade` records plus the :class:`AccountSimulator` state.
"""

from __future__ import annotations

import datetime as _dt
import logging
import random
from dataclasses import dataclass, field

import pandas as pd

from account.account_simulator import AccountSimulator
from engine.data_parser import (
    build_range_bars,
    iter_session_files,
    load_ticks,
    session_date_from_filename,
)
from engine.key_levels import (
    KeyLevelSet,
    OvnSession,
    VirginLevelTracker,
    build_key_level_set,
)
from engine.ovn_loader import build_ovn_sessions, load_eth_1m_data
from engine.scenario_engine import ScenarioEngine, ScenarioEngineConfig, Trade
from engine.volume_profile import VolumeProfile, build_profile_from_ticks


log = logging.getLogger("backtest_runner")


@dataclass
class BacktestConfig:
    data_root: str = "data/tbbo"
    eth_data_root: str | None = "data/eth"   # set to None to disable OVN
    start_date: _dt.date | None = None
    end_date: _dt.date | None = None
    starting_equity: float = 25_000.0
    starting_phase: str = "EVAL"
    seed: int = 42
    scenario_config: ScenarioEngineConfig = field(default_factory=ScenarioEngineConfig)


@dataclass
class BacktestResult:
    config: BacktestConfig
    trades: list[Trade] = field(default_factory=list)
    profiles: dict[_dt.date, VolumeProfile] = field(default_factory=dict)
    key_levels: dict[_dt.date, KeyLevelSet] = field(default_factory=dict)
    account: AccountSimulator | None = None
    days_processed: int = 0
    no_trade_days: int = 0

    def trades_df(self) -> pd.DataFrame:
        rows = []
        for t in self.trades:
            rows.append(
                {
                    "session_date": t.session_date,
                    "scenario": t.scenario,
                    "direction": t.direction,
                    "entry_bar_id": t.entry_bar_id,
                    "entry_ts": t.entry_ts,
                    "entry_price": t.entry_price,
                    "sl_price": t.sl_price,
                    "sl_distance": t.sl_distance,
                    "tp_price": t.initial_tp_price,
                    "tp_method": t.tp_method,
                    "tp_primary_level": t.tp_primary_level,
                    "tp_secondary_level": t.tp_secondary_level,
                    "exit_bar_id": t.exit_bar_id,
                    "exit_ts": t.exit_ts,
                    "exit_price": t.exit_price,
                    "exit_reason": t.exit_reason,
                    "pnl_points": t.pnl_points,
                    "pnl_dollars": t.pnl_dollars,
                    "bars_held": t.bars_held,
                    "duration_seconds": t.duration_seconds,
                }
            )
        return pd.DataFrame(rows)


def run_backtest(config: BacktestConfig) -> BacktestResult:
    """Run a full backtest over all parquet files under ``data_root``."""
    rng = random.Random(config.seed)
    account = AccountSimulator(
        starting_equity=config.starting_equity,
        starting_phase=config.starting_phase,
    )
    result = BacktestResult(config=config, account=account)

    virgin = VirginLevelTracker(lookback=7)
    prev_profile: VolumeProfile | None = None

    # Pre-load OVN sessions (one map for the entire run).  Loading the
    # 5-year ETH parquet takes ~1s; doing it here keeps the per-day loop
    # cheap.
    ovn_sessions: dict[_dt.date, OvnSession] = {}
    if config.eth_data_root is not None:
        eth_df = load_eth_1m_data(config.eth_data_root)
        all_dates: list[_dt.date] = []
        for path in iter_session_files(config.data_root):
            try:
                all_dates.append(session_date_from_filename(path))
            except ValueError:
                continue
        ovn_sessions = build_ovn_sessions(eth_df, all_dates)
        log.info("Loaded %d OVN sessions from %s", len(ovn_sessions), config.eth_data_root)

    for path in iter_session_files(config.data_root):
        try:
            sd = session_date_from_filename(path)
        except ValueError:
            continue
        if config.start_date is not None and sd < config.start_date:
            continue
        if config.end_date is not None and sd > config.end_date:
            continue

        # Begin account day.
        account.begin_day(sd)
        if not account.can_take_new_trade() and account.state.phase == "BREACHED":
            # Account dead.  Still record the day but skip processing.
            account.end_day(sd)
            result.days_processed += 1
            continue

        # Load + parse.
        ticks = load_ticks(path)
        if ticks.empty:
            account.end_day(sd)
            result.days_processed += 1
            result.no_trade_days += 1
            continue
        bars = build_range_bars(ticks, session_date=sd)

        # Volume profile for THIS session (used by virgin tracker after day ends).
        profile = build_profile_from_ticks(ticks, sd)

        # Build key levels using *previous* session's profile + virgin levels.
        ovn = ovn_sessions.get(sd)
        key_levels = build_key_level_set(
            session_date=sd,
            prev_profile=prev_profile,
            virgin_tracker=virgin,
            ovn=ovn,
        )
        result.key_levels[sd] = key_levels

        # Run scenarios.
        engine = ScenarioEngine(
            session_date=sd,
            bars=bars,
            key_levels=key_levels,
            prev_profile=prev_profile,
            config=config.scenario_config,
            rng=rng,
            ovn=ovn,
        )
        candidate_trades = engine.run()

        if not candidate_trades:
            result.no_trade_days += 1

        # Apply trades through the account simulator in order.  Stop on first
        # trade that pushes the account into a locked / capped / breached state.
        for t in candidate_trades:
            if not account.can_take_new_trade():
                break
            action = account.apply_trade(t.pnl_dollars)
            result.trades.append(t)
            if action in ("LOCK", "CAP", "BREACH"):
                break

        # End account day.
        account.end_day(sd)
        result.days_processed += 1

        # Update profile / virgin tracker for the NEXT session.
        if profile is not None:
            session_high = float(ticks["price"].max())
            session_low = float(ticks["price"].min())
            virgin.on_session_close(sd, profile, session_high, session_low)
            result.profiles[sd] = profile
            prev_profile = profile

    return result
