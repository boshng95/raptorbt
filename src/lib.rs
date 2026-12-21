// Suppress warning from PyO3 macro expansion (fixed in newer PyO3 versions)
#![allow(non_local_definitions)]

//! RaptorBT - High-performance Rust backtesting engine.
//!
//! This crate provides a complete backtesting solution with:
//! - Technical indicators (SMA, EMA, RSI, MACD, etc.)
//! - Portfolio simulation engine
//! - Multiple strategy types (single, basket, options, pairs, multi)
//! - Stop-loss and take-profit mechanisms
//! - Streaming metrics calculation

use pyo3::prelude::*;

pub mod accounts;
pub mod core;
pub mod data;
pub mod execution;
pub mod indicators;
pub mod instruments;
pub mod lean;
pub mod metrics;
pub mod portfolio;
pub mod python;
pub mod signals;
pub mod stops;
pub mod strategies;
pub mod twins;

/// Python module entry point
#[pymodule]
fn _raptorbt(py: Python<'_>, m: &PyModule) -> PyResult<()> {
    // Session lengths in minutes, for BacktestConfig(session_minutes=...).
    // Intraday annualization scales with session length, so using the NSE
    // default on MCX data understates Sharpe by ~1.5x.
    m.add("SESSION_NSE", 375.0)?; // 09:15-15:30 equity / F&O
    m.add("SESSION_MCX", 870.0)?; // 09:00-23:30 commodity
    m.add("SESSION_CDS", 480.0)?; // 09:00-17:00 currency
    m.add("SESSION_CONTINUOUS", 0.0)?; // 24x7, annualize on calendar time

    // Timezone offset (ns) for session-aligned day/week/month/year bars.
    m.add("IST_OFFSET_NS", crate::data::IST_OFFSET_NS)?;

    // Register config classes
    m.add_class::<python::bindings::PyBacktestConfig>()?;
    m.add_class::<python::bindings::PyInstrumentConfig>()?;
    m.add_class::<python::bindings::PyStopConfig>()?;
    m.add_class::<python::bindings::PyTargetConfig>()?;

    // Register result classes
    m.add_class::<python::bindings::PyBacktestResult>()?;
    m.add_class::<python::bindings::PyBacktestMetrics>()?;
    m.add_class::<python::bindings::PyTrade>()?;
    m.add_class::<python::bindings::PyOrder>()?;
    m.add_class::<python::bindings::PyPortfolioResult>()?;
    m.add_class::<python::bindings::PyInstrumentSummary>()?;

    // Register backtest functions
    m.add_function(wrap_pyfunction!(python::bindings::run_single_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::run_basket_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::run_portfolio_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::run_options_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::run_pairs_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::run_multi_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::run_spread_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::run_tick_backtest, m)?)?;

    // Register instrument market definitions
    m.add_class::<python::instrument_bindings::PyInstrumentSpec>()?;

    // Register streaming indicators
    m.add_class::<python::indicator_bindings::PyIndicator>()?;

    // Register bar aggregation
    m.add_class::<python::data_bindings::PyBarAggregator>()?;
    m.add_function(wrap_pyfunction!(python::data_bindings::aggregate_bars, m)?)?;
    m.add_function(wrap_pyfunction!(python::data_bindings::bars_from_ticks, m)?)?;

    // Register the per-bar strategy session (class-based strategy contract)
    m.add_class::<python::strategy_bindings::PyKernelSession>()?;
    m.add_class::<python::session_bindings::PyPortfolioSession>()?;
    m.add_class::<python::session_bindings::PyBarStore>()?;
    m.add_class::<python::strategy_bindings::PyEngineEvent>()?;
    m.add_class::<python::strategy_bindings::PyPositionSnapshot>()?;
    m.add_class::<python::rule_session::PyCrossoverRuleSession>()?;
    m.add_class::<python::money::PyMoneyModel>()?;
    m.add_class::<python::fill_ledger::PyReplayLedger>()?;
    m.add("ReplayDeclined", py.get_type::<python::replay_session::ReplayDeclined>())?;
    m.add_class::<python::lean_bindings::PyLeanMarket>()?;
    m.add_class::<python::lean_bindings::PyLeanFrame>()?;
    m.add_function(wrap_pyfunction!(python::lean_bindings::lean_replay, m)?)?;
    m.add_function(wrap_pyfunction!(python::lean_bindings::lean_replay_many, m)?)?;
    m.add_function(wrap_pyfunction!(python::decide_bindings::lean_decide_series, m)?)?;
    m.add_function(wrap_pyfunction!(python::decide_bindings::lean_decide_rank, m)?)?;
    m.add("LeanDeclined", py.get_type::<python::lean_bindings::LeanDeclined>())?;
    m.add_class::<python::portfolio_replay::PyPortfolioReplay>()?;
    // 2: the lean replay takes a short node's terms (`shorts`, `financing`).
    // 3: it works crossings out each bar (`each_bar`).
    // 4: level rules read more than one of the symbol's streams
    // (`LeanFrame.of_legs`, `legs`). 5: risk exits -- the trade, ATR and
    // time exits and the borrow they charge (`policies`, `borrow`). 6: a
    // loan's clock names the bar a composite contests it on, which the
    // replay declines (`loan`'s `contest_bars`). 7: a leg the rules read and
    // never decide on -- a reference leg (`LeanFrame.of_legs`' `decides`).
    // 8: a long-only cash pair, basket or rank on complete instants, many
    // cells at once (`PortfolioReplay`). 9: a spec over the primary bars
    // alone, its one leg the primary stream (`LeanFrame.of_primary`), a time
    // exit counting those bars. 10: an exit, stop or loan cover drops a
    // short target it trades against, and a target's expansion is offered
    // at the end of the bar's step, after its decisions. 11: the bar's own
    // sale on a shut venue latches no target; and a frame whose leg 0 is the
    // primary stream may hold resample or reference legs beside it
    // (`LeanFrame.of_primary_legs`): 1m rules under a filter. 12: a long
    // close a gap left resting is canceled for drift on the next bar and
    // re-sent once (`resting`), as `StrategyBase._check_stale_day_orders`
    // does. 13: one within the drift is waited on until a bar's range fills
    // it, as there. 14: an entry an event decided from flat is read as held
    // by the later events of its instant without risk exits too, as the rule
    // session reads it from its `VERSION` 8. 15: an entry the money model
    // sizes holds at most the venue's largest order (`MoneyModel`'s
    // `max_quantity`), where cash that bought more had its order refused
    // whole.
    m.add("LEAN_REPLAY_VERSION", 15_u32)?;
    m.add_function(wrap_pyfunction!(python::strategy_bindings::resolve_atr_period, m)?)?;

    // Register the canonical report of a replay and its exact-arithmetic probes
    m.add_function(wrap_pyfunction!(python::report_bindings::canonical_report, m)?)?;
    // 2: `canonical_report` charges a short's borrow (`financing`) and
    // answers the fee with the report.
    m.add("CANONICAL_REPORT_VERSION", 2_u32)?;
    m.add_function(wrap_pyfunction!(python::report_bindings::exact_fsum, m)?)?;
    m.add_function(wrap_pyfunction!(python::report_bindings::exact_sum, m)?)?;
    m.add_function(wrap_pyfunction!(python::report_bindings::exact_np_sum, m)?)?;
    m.add_function(wrap_pyfunction!(python::report_bindings::exact_stdev, m)?)?;
    m.add_function(wrap_pyfunction!(python::report_bindings::exact_median, m)?)?;
    m.add_function(wrap_pyfunction!(python::report_bindings::exact_pow, m)?)?;

    // Register the exact twins of the engine's indicator walks
    m.add_function(wrap_pyfunction!(python::twin_bindings::indicator_twin, m)?)?;

    // Register batch spread backtest
    m.add_class::<python::bindings::PyBatchSpreadItem>()?;
    m.add_function(wrap_pyfunction!(python::bindings::batch_spread_backtest, m)?)?;
    m.add_class::<python::bindings::PyBatchSingleItem>()?;
    m.add_function(wrap_pyfunction!(python::bindings::batch_single_backtest, m)?)?;

    // Register Monte Carlo simulation
    m.add_function(wrap_pyfunction!(python::bindings::simulate_portfolio_mc, m)?)?;

    // Register portfolio math (covariance, optimizer, factor panels, risk
    // contributions, rebalance simulation, cost schedule export)
    m.add_class::<python::portfolio_bindings::PyRiskModel>()?;
    m.add_class::<python::portfolio_bindings::PyOptimizerConfig>()?;
    m.add_class::<python::portfolio_bindings::PyOptimizationResult>()?;
    m.add_class::<python::portfolio_bindings::PyRiskContributions>()?;
    m.add_class::<python::portfolio_bindings::PyOptimizeItem>()?;
    m.add_class::<python::portfolio_bindings::PyRebalanceSimResult>()?;
    m.add_class::<python::portfolio_bindings::PyRankIc>()?;
    m.add_function(wrap_pyfunction!(python::portfolio_bindings::estimate_covariance, m)?)?;
    m.add_function(wrap_pyfunction!(python::portfolio_bindings::optimize_portfolio, m)?)?;
    m.add_function(wrap_pyfunction!(python::portfolio_bindings::batch_optimize_portfolios, m)?)?;
    m.add_function(wrap_pyfunction!(python::portfolio_bindings::compute_risk_contributions, m)?)?;
    m.add_function(wrap_pyfunction!(python::portfolio_bindings::winsorize_panel, m)?)?;
    m.add_function(wrap_pyfunction!(python::portfolio_bindings::zscore_panel, m)?)?;
    m.add_function(wrap_pyfunction!(python::portfolio_bindings::rank_panel, m)?)?;
    m.add_function(wrap_pyfunction!(python::portfolio_bindings::momentum_panel, m)?)?;
    m.add_function(wrap_pyfunction!(python::portfolio_bindings::composite_scores, m)?)?;
    m.add_function(wrap_pyfunction!(python::portfolio_bindings::rank_ic, m)?)?;
    m.add_function(wrap_pyfunction!(python::portfolio_bindings::simulate_rebalance_policy, m)?)?;
    m.add_function(wrap_pyfunction!(python::portfolio_bindings::indian_cost_schedule, m)?)?;

    // Register tick signal functions
    m.add_function(wrap_pyfunction!(python::bindings::compute_tick_entry_signals, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::compute_tick_exit_signals, m)?)?;

    // Register tick feature functions
    m.add_function(wrap_pyfunction!(python::bindings::tick_spread_pct, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::buy_sell_imbalance_delta, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::return_window, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::realized_vol_rolling, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::oi_position_pct, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::tick_velocity, m)?)?;

    // Register indicator functions
    m.add_function(wrap_pyfunction!(python::bindings::sma, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::ema, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::rsi, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::macd, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::stochastic, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::atr, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::bollinger_bands, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::adx, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::vwap, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::supertrend, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::rolling_min, m)?)?;
    m.add_function(wrap_pyfunction!(python::bindings::rolling_max, m)?)?;

    Ok(())
}
