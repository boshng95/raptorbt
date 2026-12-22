"""Type stubs for the raptorbt Rust extension module.

Covers the surface callers integrate against: configuration, results, and the
backtest runners. Indicator and tick helpers are declared with their array
signatures at the bottom.
"""

from typing import Any, Callable, Sequence

import numpy as np
import numpy.typing as npt

_F64 = npt.NDArray[np.float64]
_I64 = npt.NDArray[np.int64]
_I32 = npt.NDArray[np.int32]
_Bool = npt.NDArray[np.bool_]
_I8 = npt.NDArray[np.int8]

# Trading minutes per session, for BacktestConfig(session_minutes=...).
SESSION_NSE: float
SESSION_MCX: float
SESSION_CDS: float
SESSION_CONTINUOUS: float
IST_OFFSET_NS: int

# An instrument for the basket/portfolio runners:
# (timestamps, open, high, low, close, volume, entries, exits, direction, weight, symbol)
_Instrument = tuple[_I64, _F64, _F64, _F64, _F64, _F64, _Bool, _Bool, int, float, str]

class BacktestConfig:
    retain_curves: bool
    # Off: metrics carry only start_value, end_value and total_return_pct, and
    # the per-instant curves are not stored unless retain_curves asks for them.
    compute_metrics: bool
    retain_daily_performance: bool
    performance_tz_transitions: list[tuple[int, int]]
    initial_capital: float
    fees: float
    fee_per_share: float
    fee_minimum: float
    fee_max_pct: float
    slippage: float
    # Deprecated in favor of fill_timing: True maps to "same_bar_close",
    # False to "next_bar_open". An explicit fill_timing wins over this flag.
    upon_bar_close: bool
    # Execution-timing policy: "same_bar_close" (decide and fill at bar i's
    # close), "next_bar_open" (decide at bar i's close, fill at bar i+1's
    # open; a last-bar decision never trades), or "same_bar_open_lookahead"
    # (pre-0.11 behavior — fills at a price from before the signal existed;
    # not causally valid, for reproducing old results only). None derives
    # the policy from upon_bar_close. Read-only; set via the constructor.
    fill_timing: str | None
    apply_slippage: bool
    periods_per_year: float | None
    risk_free_rate: float
    session_minutes: float | None
    fee_segment: str | None
    max_positions: int | None
    max_drawdown_pct: float | None
    fill_prob_limit: float
    fill_prob_slippage: float
    queue_fill_model: bool
    partial_fills: bool
    order_latency_ns: int
    session_tz_offset_ns: int
    limit_slippage: float
    bar_volume_slices: float
    liquidate_on_margin_call: bool
    fill_seed: int
    bar_path_adaptive: bool
    same_bar_marketable_limit_on_close: bool
    legacy_annualization: bool
    squareoff_time_minutes: int | None

    def __init__(
        self,
        initial_capital: float = ...,
        fees: float = ...,
        slippage: float = ...,
        upon_bar_close: bool = ...,
        apply_slippage: bool = ...,
        periods_per_year: float | None = ...,
        risk_free_rate: float = ...,
        session_minutes: float | None = ...,
        fee_segment: str | None = ...,
        max_positions: int | None = ...,
        max_drawdown_pct: float | None = ...,
        legacy_annualization: bool = ...,
        fill_prob_limit: float = ...,
        fill_prob_slippage: float = ...,
        fill_seed: int = ...,
        bar_path_adaptive: bool = ...,
        queue_fill_model: bool = ...,
        partial_fills: bool = ...,
        order_latency_ns: int = ...,
        session_tz_offset_ns: int = ...,
        limit_slippage: float = ...,
        bar_volume_slices: float = ...,
        liquidate_on_margin_call: bool = ...,
        squareoff_time: str | None = ...,
        fill_timing: str | None = ...,
        same_bar_marketable_limit_on_close: bool = ...,
        fee_per_share: float = ...,
        fee_minimum: float = ...,
        fee_max_pct: float = ...,
        retain_curves: bool = ...,
        retain_daily_performance: bool = ...,
        performance_tz_transitions: Sequence[tuple[int, int]] = ...,
        compute_metrics: bool = ...,
    ) -> None: ...
    def set_fixed_stop(self, percent: float) -> None: ...
    def set_atr_stop(self, multiplier: float, period: int) -> None: ...
    def set_trailing_stop(self, percent: float) -> None: ...
    def set_fixed_target(self, percent: float) -> None: ...
    def set_atr_target(self, multiplier: float, period: int) -> None: ...
    def set_risk_reward_target(self, ratio: float) -> None: ...

class InstrumentConfig:
    lot_size: float | None
    alloted_capital: float | None
    existing_qty: float | None
    avg_price: float | None
    max_quantity: float | None
    currency_precision: int | None
    price_increment: float | None

    def __init__(
        self,
        lot_size: float | None = ...,
        alloted_capital: float | None = ...,
        existing_qty: float | None = ...,
        avg_price: float | None = ...,
        max_quantity: float | None = ...,
        currency_precision: int | None = ...,
        price_increment: float | None = ...,
    ) -> None: ...
    def set_fixed_stop(self, percent: float) -> None: ...
    def set_atr_stop(self, multiplier: float, period: int) -> None: ...
    def set_trailing_stop(self, percent: float) -> None: ...
    def set_fixed_target(self, percent: float) -> None: ...
    def set_atr_target(self, multiplier: float, period: int) -> None: ...
    def set_risk_reward_target(self, ratio: float) -> None: ...

class StopConfig:
    stop_type: str
    percent: float | None
    multiplier: float | None
    period: int | None
    @staticmethod
    def fixed(percent: float) -> StopConfig: ...
    @staticmethod
    def atr(multiplier: float, period: int) -> StopConfig: ...
    @staticmethod
    def trailing(percent: float) -> StopConfig: ...

class TargetConfig:
    target_type: str
    percent: float | None
    multiplier: float | None
    period: int | None
    ratio: float | None
    @staticmethod
    def fixed(percent: float) -> TargetConfig: ...
    @staticmethod
    def atr(multiplier: float, period: int) -> TargetConfig: ...
    @staticmethod
    def risk_reward(ratio: float) -> TargetConfig: ...

class Trade:
    id: int
    symbol: str
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    size: float
    direction: int
    pnl: float
    return_pct: float
    entry_time: int
    exit_time: int
    # Total costs over the round trip: entry_fees + exit_fees.
    fees: float
    entry_fees: float
    # Zero when the exit was not a trade-out, e.g. an option left to expire.
    exit_fees: float
    # Present only when config.fee_segment selects an itemized schedule.
    # Keys: brokerage, stt, exchange_txn, sebi_fee, stamp_duty, gst, total.
    fee_breakdown: dict[str, float] | None
    exit_reason: str
    # Intra-trade extremes, measured bar by bar while the position was open.
    # None on paths that synthesise a trade instead of closing a tracked
    # position (spreads, baskets, pairs, options rollups): "not measured",
    # never a zero excursion. Resolution is the bar, not the tick.
    mae_price: float | None
    mfe_price: float | None
    # Maximum Adverse Excursion: unrealised loss at the worst point, in money,
    # before costs. Never positive.
    mae_pnl: float | None
    # Maximum Favourable Excursion: unrealised profit at the best point, in
    # money, before costs. Never negative.
    mfe_pnl: float | None

class BacktestMetrics:
    total_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    max_drawdown_duration: int
    max_drawdown_duration_secs: float | None
    # Root mean square of the drawdown curve, in the same percentage points as
    # max_drawdown_pct. Weights a long shallow drawdown more heavily than a
    # brief deep one, which max_drawdown_pct cannot distinguish. Computed from
    # the same curve drawdown_curve() returns. Added in 0.13.2.
    ulcer_index: float
    # Share of equity samples strictly below the running high-water mark. The
    # companion to exposure_pct: how much of the run you were behind rather
    # than how much of it you were invested. Added in 0.13.2.
    time_under_water_pct: float
    win_rate_pct: float
    expectancy: float
    sqn: float
    total_trades: int
    total_closed_trades: int
    total_open_trades: int
    open_trade_pnl: float
    winning_trades: int
    losing_trades: int
    start_value: float
    end_value: float
    total_fees_paid: float
    best_trade_pct: float
    worst_trade_pct: float
    avg_trade_return_pct: float
    # None when the population is empty -- no trade won, or none lost. An
    # average over an empty set is undefined; 0.0 there would read as "the
    # losers broke even", a claim about trades that do not exist.
    avg_win_pct: float | None
    avg_loss_pct: float | None
    avg_winning_duration: float | None
    avg_losing_duration: float | None
    max_consecutive_wins: int
    max_consecutive_losses: int
    avg_holding_period: float
    avg_holding_period_secs: float | None
    exposure_pct: float

    # None when the denominator is zero -- e.g. profit factor with no losing
    # trades. Previously these were float('inf'), which is not JSON-serializable.
    sortino_ratio: float | None
    calmar_ratio: float | None
    omega_ratio: float | None
    profit_factor: float | None
    payoff_ratio: float | None
    recovery_factor: float | None
    # Total traded notional, both sides counted (a buy and its sell-back are
    # two legs), at the same price*|size| base the fee models charge on.
    # Exit legs that never traded (EndOfData, Settlement) contribute nothing.
    # 0.0 on result paths that carry no trade list. Added in 0.10.0.
    total_turnover: float
    # Diagnostics, added in 0.13.2. None means "not measured on this path",
    # never a measured zero -- most of these have 0.0 as a legitimate value.
    # Shape of the per-bar return distribution. Kurtosis is EXCESS (Gaussian
    # 0.0, not 3.0); both are sample bias-corrected, as scipy's bias=False.
    return_skew: float | None
    return_kurtosis: float | None
    tail_ratio: float | None
    # Cost pressure: what share of gross profit went to costs, and how many
    # times current costs the run could absorb before net P&L reaches zero.
    cost_to_gross_profit_pct: float | None
    breakeven_cost_multiple: float | None
    # Share of moving bars that moved up -- the equity curve's batting average,
    # which is a different question from win_rate_pct over trades.
    return_consistency_pct: float | None
    # Mean drawdown across underwater samples only, in max_drawdown_pct's units.
    avg_drawdown_pct: float | None
    # Read mae_mfe_coverage_pct BEFORE the two below it: excursions are not
    # measured on synthesized trades (spread, basket and pairs legs), and this
    # says how much of the trade list the aggregates actually describe.
    mae_mfe_coverage_pct: float | None
    avg_mae_pnl: float | None
    mfe_capture_ratio: float | None

    def to_dict(self) -> dict[str, Any]: ...

class Order:
    """What became of one order the run placed, including one that never
    filled. A backtest reports the trades it made; this reports the ones it
    tried to make and could not."""

    id: int
    client_id: str
    symbol: str
    # "buy" | "sell"
    side: str
    # "market", "limit", "stop_market", ... — the shape, not its prices.
    kind: str
    # "gtc", "day", "ioc", ...
    tif: str
    # "filled", "canceled", "expired", "rejected", ...
    status: str
    submitted_idx: int
    submitted_ts: int
    # Units asked for; None when the request named a capital fraction rather
    # than a number — "not stated", never a zero request.
    requested_qty: float | None
    # Units filled, summed across slices. 0.0 for an order that never filled,
    # which is a measurement and not a gap.
    filled_qty: float
    avg_fill_price: float | None
    last_fill_idx: int | None
    # More than one means a partial-fill sequence.
    fill_slices: int
    limit_price: float | None
    trigger_price: float | None
    # Stable snake_case identifier ("insufficient_margin", "max_positions",
    # ...). None when the order was not rejected.
    reject_reason: str | None
    parent_id: int | None
    oco_group: int | None

class BacktestResult:
    metrics: BacktestMetrics

    # These three return numpy arrays, not lists: `+` concatenates a list and
    # adds elementwise on an array, so the declared type decides what the
    # caller's code means.
    def equity_curve(self) -> npt.NDArray[np.float64]: ...
    def drawdown_curve(self) -> npt.NDArray[np.float64]: ...
    def trades(self) -> list[Trade]: ...
    # Every order placed, in submission order, including ones that never
    # filled. Empty for a run that placed no typed orders.
    def orders(self) -> list[Order]: ...
    def returns(self) -> npt.NDArray[np.float64]: ...
    def timestamps(self) -> _I64: ...
    def daily_performance_timestamps(self) -> _I64: ...
    def daily_performance_equity(self) -> _F64: ...

class InstrumentSummary:
    symbol: str
    trades: int
    pnl: float
    rejected_entries: int

class PortfolioResult:
    result: BacktestResult
    per_instrument: list[InstrumentSummary]
    rejected_entries: int
    halted: bool
    # Bar index in array runs; a schedule-event ordinal in session runs
    # (``run_portfolio_strategy``), which interleaves N instrument streams.
    halted_at: int | None
    metrics: BacktestMetrics

class BatchSpreadItem:
    strategy_id: str
    spread_type: str
    max_loss: float | None
    target_profit: float | None
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...

class BatchSingleItem:
    item_id: str
    direction: int
    weight: float
    symbol: str
    def __init__(
        self,
        item_id: str,
        entries: _Bool,
        exits: _Bool,
        direction: int = ...,
        weight: float = ...,
        symbol: str = ...,
        config: BacktestConfig | None = ...,
        position_sizes: _F64 | None = ...,
        instrument_config: InstrumentConfig | None = ...,
    ) -> None: ...

def run_single_backtest(
    timestamps: _I64,
    open: _F64,
    high: _F64,
    low: _F64,
    close: _F64,
    volume: _F64,
    entries: _Bool,
    exits: _Bool,
    direction: int = ...,
    weight: float = ...,
    symbol: str = ...,
    config: BacktestConfig | None = ...,
    position_sizes: _F64 | None = ...,
    instrument_config: InstrumentConfig | None = ...,
    entry_directions: _I8 | None = ...,
) -> BacktestResult: ...
def run_basket_backtest(
    instruments: Sequence[_Instrument],
    config: BacktestConfig | None = ...,
    sync_mode: str = ...,
    instrument_configs: dict[str, InstrumentConfig] | None = ...,
) -> BacktestResult: ...
def run_portfolio_backtest(
    instruments: Sequence[_Instrument],
    config: BacktestConfig | None = ...,
    allocation: str = ...,
    instrument_configs: dict[str, InstrumentConfig] | None = ...,
) -> PortfolioResult:
    """Simulate instruments against one shared capital pool.

    Unlike summing independent per-symbol runs, capital is shared, so
    `max_positions` and the drawdown kill-switch on `config` are enforceable.
    `allocation` is "equal_weight" or "full".
    """

def run_options_backtest(
    timestamps: _I64,
    open: _F64,
    high: _F64,
    low: _F64,
    close: _F64,
    volume: _F64,
    option_prices: _F64,
    entries: _Bool,
    exits: _Bool,
    direction: int = ...,
    symbol: str = ...,
    config: BacktestConfig | None = ...,
    option_type: str = ...,
    strike_selection: str = ...,
    size_type: str = ...,
    size_value: float = ...,
    # Contracts per lot. Costs and P&L both scale by lots * lot_size, so this
    # is the difference between a 50-contract position and a single one.
    lot_size: int = ...,
    strike_interval: float = ...,
    # Opening premiums, parallel to option_prices. Used only under
    # fill_timing="next_bar_open": a signal fill then prices at the fill
    # bar's OPEN premium instead of the bar's settled value. Must match
    # option_prices in length; ValueError otherwise. Nothing is synthesized
    # when absent -- the next bar's value is the fill.
    option_open_prices: _F64 | None = ...,
) -> BacktestResult:
    """Backtest a single-leg option against its underlying.

    `option_type` is "call" or "put"; `strike_selection` is one of "atm",
    "otm1", "otm2", "itm1", "itm2"; `size_type` is "contracts", "percent",
    "notional" or "risk_percent", read together with `size_value`. Unknown
    values raise ValueError rather than falling back to a default.

    Set `fee_segment` on `config` (e.g. "NFO-OPT") to charge the itemized
    regulatory schedule, including per-order brokerage, instead of the flat
    `fees` rate.
    """

def run_pairs_backtest(*args: Any, **kwargs: Any) -> BacktestResult: ...
def run_multi_backtest(*args: Any, **kwargs: Any) -> BacktestResult: ...
def run_spread_backtest(
    timestamps: _I64,
    underlying_close: _F64,
    legs_premiums: list[_F64],
    # (option_type, strike, quantity, lot_size) per leg. `option_type` is
    # CE/CALL/C or PE/PUT/P, case-insensitive; anything else raises ValueError
    # rather than pricing a put as a call. `quantity` is signed: +1 long, -1
    # short.
    leg_configs: list[tuple[str, float, int, int]],
    entries: _Bool,
    exits: _Bool,
    config: BacktestConfig | None = ...,
    spread_type: str = ...,
    max_loss: float | None = ...,
    target_profit: float | None = ...,
    # One expiry per leg, in nanoseconds, matched to `leg_configs` by position;
    # a different length raises ValueError. Each leg settles on its own date
    # and the survivors keep marking, so calendars and diagonals run to the far
    # expiry. The premium series must carry the leg's settlement value at and
    # after its expiry -- the engine freezes the leg there and never invents a
    # price.
    leg_expiry_timestamps: list[int] | None = ...,
    # Opening premiums per leg, mirroring legs_premiums exactly (same legs,
    # same bars; ValueError otherwise). Used only under
    # fill_timing="next_bar_open", and only for SIGNAL entries and exits --
    # expiry settlement, squareoff, max-loss and target-profit closes keep
    # pricing at the current marks. Nothing is synthesized when absent.
    legs_open_premiums: list[_F64] | None = ...,
) -> BacktestResult: ...
def run_tick_backtest(
    timestamps: _I64,
    ltp: _F64,
    bid: _F64,
    ask: _F64,
    buy_qty_delta: _F64,
    sell_qty_delta: _F64,
    oi: _F64,
    entries: _Bool,
    exits: _Bool,
    symbol: str = ...,
    initial_capital: float = ...,
    fees: float = ...,
    slippage: float = ...,
    stop_loss_pct: float = ...,
    take_profit_pct: float = ...,
    max_hold_seconds: int = ...,
    entry_cooldown_ticks: int = ...,
    # Hard early exit, not a filter: the run stops after this many trades and
    # reports as if the input ended there. Unlimited by default since 0.7.0
    # (was 50, which silently truncated long tapes).
    max_trades: int = ...,
    # Costs and P&L both scale by |quantity| * lot_size. The defaults trade one
    # bare unit, reproducing the per-unit behaviour of releases through 0.7.3.
    lot_size: int = ...,
    # Long-only path: a negative quantity raises ValueError.
    quantity: int = ...,
    # Itemized regulatory schedule, e.g. "NFO-OPT". Unset keeps the flat `fees`
    # rate, which cannot express per-order brokerage at any rate.
    fee_segment: str | None = ...,
) -> BacktestResult: ...

# Returns (strategy_id, result) pairs, not bare results: the id is what lets a
# caller match a result back to the item that produced it. Declared as
# `list[BacktestResult]` through 0.13.1, which is simply wrong -- indexing a
# tuple as a result raises AttributeError at the first `.metrics`.
def batch_spread_backtest(
    timestamps: _I64,
    underlying_close: _F64,
    items: Sequence[BatchSpreadItem],
    config: BacktestConfig | None = ...,
) -> list[tuple[str, BacktestResult]]: ...
def batch_single_backtest(
    timestamps: _I64,
    open: _F64,
    high: _F64,
    low: _F64,
    close: _F64,
    volume: _F64,
    items: Sequence[BatchSingleItem],
    config: BacktestConfig | None = ...,
) -> list[tuple[str, BacktestResult]]: ...
def simulate_portfolio_mc(
    returns: _F64,
    weights: _F64,
    correlation_matrix: _F64,
    initial_value: float,
    n_simulations: int = ...,
    horizon_days: int = ...,
    seed: int = ...,
) -> dict[str, Any]: ...

# --- Portfolio math ----------------------------------------------------------

class RiskModel:
    asset_ids: list[str]
    n_assets: int
    periods_per_year: float
    shrinkage_intensity: float
    n_obs: int
    def cov(self) -> _F64: ...

class OptimizerConfig:
    risk_aversion: float
    turnover_penalty: float
    position_cap: float
    sector_ids: list[int]
    sector_caps: list[float]
    no_trade_band: float
    min_trade_value: float
    portfolio_value: float
    cash_max: float
    max_iter: int
    tolerance: float
    # Long/short mode: short_cap > 0 enables w_i in [-short_cap,
    # position_cap], sum|w| <= gross_max, net_min <= sum(w) <= net_max, and
    # GROSS sector caps. Defaults (short_cap=0) are exactly the historical
    # long-only problem; the other three fields are inert then.
    short_cap: float
    gross_max: float
    net_min: float
    net_max: float
    def __init__(
        self,
        risk_aversion: float,
        turnover_penalty: float,
        position_cap: float,
        sector_ids: Sequence[int],
        sector_caps: Sequence[float],
        no_trade_band: float = ...,
        min_trade_value: float = ...,
        portfolio_value: float = ...,
        cash_max: float = ...,
        max_iter: int = ...,
        tolerance: float = ...,
        short_cap: float = ...,
        gross_max: float = ...,
        net_min: float = ...,
        net_max: float = ...,
    ) -> None: ...

class OptimizationResult:
    snapped: list[bool]
    # cash is 1 - sum(w) (net-based); for a long/short book read the
    # exposure fields instead of inferring from cash.
    cash: float
    gross_exposure: float
    net_exposure: float
    turnover: float
    objective: float
    vol_annualized: float
    solver_status: str
    iterations: int
    def weights(self) -> _F64: ...
    def trades(self) -> _F64: ...

class RiskContributions:
    total_vol_annualized: float
    def marginal(self) -> _F64: ...
    def contribution(self) -> _F64: ...
    def pct_contribution(self) -> _F64: ...

class OptimizeItem:
    def __init__(
        self,
        item_id: str,
        alpha: _F64,
        w_current: _F64,
        portfolio_value: float | None = ...,
    ) -> None: ...

class RankIC:
    mean_ic: float
    stdev_ic: float
    t_stat: float
    t_stat_deflated: float
    n_dates_scored: int
    n_independent: float
    overlap_days: int
    mean_names: float
    def daily_ic(self) -> _F64: ...

class RebalanceSimResult:
    n_rebalances: int
    n_trades: int
    total_cost_drag_annualized: float
    def equity_curve(self) -> _F64: ...
    def turnover(self) -> _F64: ...
    def cost_regulatory(self) -> _F64: ...
    def cost_brokerage(self) -> _F64: ...
    def cost_dp(self) -> _F64: ...

def estimate_covariance(
    returns: _F64,
    asset_ids: Sequence[str],
    periods_per_year: float,
) -> RiskModel: ...
def optimize_portfolio(
    model: RiskModel,
    alpha: _F64,
    w_current: _F64,
    asset_ids: Sequence[str],
    config: OptimizerConfig,
) -> OptimizationResult: ...
def batch_optimize_portfolios(
    model: RiskModel,
    items: Sequence[OptimizeItem],
    config: OptimizerConfig,
) -> list[tuple[str, OptimizationResult]]: ...
def compute_risk_contributions(
    model: RiskModel,
    weights: _F64,
    asset_ids: Sequence[str],
) -> RiskContributions: ...
def winsorize_panel(values: _F64, pct: float) -> _F64: ...
def zscore_panel(values: _F64, min_names: int) -> _F64: ...
def rank_panel(values: _F64, min_names: int) -> _F64: ...
def momentum_panel(prices: _F64, lookback: int, skip: int) -> _F64: ...
def composite_scores(factors: Sequence[_F64], weights: _F64) -> _F64: ...
def rank_ic(
    factor: _F64,
    prices: _F64,
    horizon: int,
    min_names: int,
) -> RankIC: ...
def simulate_rebalance_policy(
    prices: _F64,
    target_weights: _F64,
    initial_capital: float,
    policy: str,
    policy_param: float,
    segment: str = ...,
    min_trade_value: float = ...,
    dp_charge_per_isin: float = ...,
    periods_per_year: float = ...,
) -> RebalanceSimResult: ...

# Keys since 0.9.0: brokerage_flat (per-order cap in rupees; 0 on equity
# delivery, where the broker charges nothing), brokerage_rate (percentage
# alternative per order, 0 where only the flat applies -- charge is
# min(flat, rate * order_value) when rate > 0), stt_rate, exchange_txn_rate,
# sebi_turnover_rate, stamp_duty_rate, gst_rate,
# dp_sell_charge_per_isin_per_day. The pre-0.9.0 `brokerage_per_order` key
# was removed deliberately so stale consumers fail loudly.
def indian_cost_schedule(segment: str) -> dict[str, float]: ...

# --- Indicators -------------------------------------------------------------

def sma(data: _F64, period: int) -> _F64: ...
def ema(data: _F64, period: int) -> _F64: ...
def rsi(data: _F64, period: int) -> _F64: ...
def macd(
    data: _F64, fast_period: int = ..., slow_period: int = ..., signal_period: int = ...
) -> tuple[_F64, _F64, _F64]: ...
def stochastic(
    high: _F64, low: _F64, close: _F64, k_period: int = ..., d_period: int = ...
) -> tuple[_F64, _F64]: ...
def atr(high: _F64, low: _F64, close: _F64, period: int) -> _F64: ...
def bollinger_bands(
    data: _F64, period: int = ..., std_dev: float = ...
) -> tuple[_F64, _F64, _F64]: ...
def adx(high: _F64, low: _F64, close: _F64, period: int) -> _F64: ...
def vwap(high: _F64, low: _F64, close: _F64, volume: _F64) -> _F64: ...
def supertrend(
    high: _F64, low: _F64, close: _F64, period: int = ..., multiplier: float = ...
) -> tuple[_F64, _F64]: ...
def rolling_min(data: _F64, window: int) -> _F64: ...
def rolling_max(data: _F64, window: int) -> _F64: ...

# --- Tick signals and features ---------------------------------------------

def compute_tick_entry_signals(*args: Any, **kwargs: Any) -> _Bool: ...
def compute_tick_exit_signals(
    timestamps_ns: _I64, eod_exit_time_ns: int = ...
) -> _Bool: ...
def tick_spread_pct(bid: _F64, ask: _F64) -> _F64: ...
def buy_sell_imbalance_delta(buy_qty_delta: _F64, sell_qty_delta: _F64) -> _F64: ...
def return_window(
    timestamps_ns: _I64, ltp: _F64, window_seconds: float = ...
) -> _F64: ...
def realized_vol_rolling(
    timestamps_ns: _I64, ltp: _F64, window_seconds: float = ...
) -> _F64: ...
def oi_position_pct(oi: _F64, oi_day_high: float, oi_day_low: float) -> _F64: ...
def tick_velocity(timestamps_ns: _I64, window_seconds: float = ...) -> _F64: ...

# --- Instrument market definitions ------------------------------------------

class InstrumentSpec:
    settlement_fee: float
    symbol: str
    kind: str
    price_increment: float
    size_increment: float
    lot_size: float
    multiplier: float
    margin_init: float
    margin_maint: float
    span_pct: float
    exposure_pct: float
    maker_fee: float
    taker_fee: float
    activation_ns: int | None
    expiration_ns: int | None
    strike: float | None
    right: str | None
    underlying: str | None
    tradable: bool
    @staticmethod
    def equity(
        symbol: str,
        price_increment: float = ...,
        lot_size: float = ...,
        size_increment: float = ...,
        margin_init: float = ...,
        margin_maint: float = ...,
        maker_fee: float = ...,
        taker_fee: float = ...,
    ) -> InstrumentSpec: ...
    @staticmethod
    def futures_contract(
        symbol: str,
        expiration_ns: int,
        lot_size: float,
        multiplier: float = ...,
        price_increment: float = ...,
        underlying: str | None = ...,
        activation_ns: int | None = ...,
        margin_init: float = ...,
        margin_maint: float = ...,
        maker_fee: float = ...,
        taker_fee: float = ...,
    ) -> InstrumentSpec: ...
    @staticmethod
    def perpetual(
        symbol: str,
        lot_size: float = ...,
        multiplier: float = ...,
        price_increment: float = ...,
        size_increment: float = ...,
        underlying: str | None = ...,
        margin_init: float = ...,
        margin_maint: float = ...,
        maker_fee: float = ...,
        taker_fee: float = ...,
    ) -> InstrumentSpec: ...
    @staticmethod
    def option(
        symbol: str,
        strike: float,
        right: str,
        expiration_ns: int,
        lot_size: float,
        multiplier: float = ...,
        price_increment: float = ...,
        underlying: str | None = ...,
        binary: bool = ...,
        activation_ns: int | None = ...,
        margin_init: float = ...,
        margin_maint: float = ...,
        maker_fee: float = ...,
        taker_fee: float = ...,
        span_pct: float = ...,
        exposure_pct: float = ...,
    ) -> InstrumentSpec: ...
    @staticmethod
    def currency_pair(
        symbol: str,
        price_increment: float = ...,
        size_increment: float = ...,
        lot_size: float = ...,
        margin_init: float = ...,
        margin_maint: float = ...,
        maker_fee: float = ...,
        taker_fee: float = ...,
    ) -> InstrumentSpec: ...
    @staticmethod
    def index(symbol: str, price_increment: float = ...) -> InstrumentSpec: ...

# --- Streaming indicators ----------------------------------------------------

class Indicator:
    kind: str
    value: Any | None
    initialized: bool
    @staticmethod
    def sma(period: int) -> Indicator: ...
    @staticmethod
    def ema(period: int) -> Indicator: ...
    @staticmethod
    def wilder_ma(period: int) -> Indicator: ...
    @staticmethod
    def wma(period: int) -> Indicator: ...
    @staticmethod
    def roc(period: int) -> Indicator: ...
    @staticmethod
    def stddev(period: int) -> Indicator: ...
    @staticmethod
    def rsi(period: int) -> Indicator: ...
    @staticmethod
    def atr(period: int) -> Indicator: ...
    @staticmethod
    def donchian(period: int) -> Indicator: ...
    @staticmethod
    def bollinger(period: int, k: float = ...) -> Indicator: ...
    @staticmethod
    def macd(fast: int = ..., slow: int = ..., signal: int = ...) -> Indicator: ...
    def update_bar(
        self, open: float, high: float, low: float, close: float
    ) -> Any | None: ...
    def reset(self) -> None: ...

# --- Bar aggregation ---------------------------------------------------------

_BarArrays = tuple[_I64, _F64, _F64, _F64, _F64, _F64]

class BarAggregator:
    step: int
    unit: str
    def __init__(
        self,
        step: int,
        unit: str,
        tz_offset_ns: int = ...,
        brick_size: float = ...,
        label: str = ...,
    ) -> None: ...
    def push_bar(
        self,
        timestamp: int,
        open: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> tuple[int, float, float, float, float, float] | None: ...
    def push_trade(
        self,
        timestamp: int,
        price: float,
        size: float,
        signed_size: float = ...,
    ) -> tuple[int, float, float, float, float, float] | None: ...
    # Renko completes several bricks at once; drain after every push.
    def next_pending(self) -> tuple[int, float, float, float, float, float] | None: ...
    def flush(self) -> tuple[int, float, float, float, float, float] | None: ...

def aggregate_bars(
    timestamps: _I64,
    open: _F64,
    high: _F64,
    low: _F64,
    close: _F64,
    volume: _F64,
    step: int,
    unit: str,
    tz_offset_ns: int = ...,
    brick_size: float = ...,
    label: str = ...,
) -> _BarArrays: ...
def bars_from_ticks(
    timestamps: _I64,
    ltp: _F64,
    buy_qty_delta: _F64,
    sell_qty_delta: _F64,
    step: int,
    unit: str,
    tz_offset_ns: int = ...,
    brick_size: float = ...,
) -> _BarArrays: ...

class BarStore:
    """Bar arrays as one native series, shared by every session over them."""

    def __init__(
        self,
        timestamps: _I64,
        open: _F64,
        high: _F64,
        low: _F64,
        close: _F64,
        volume: _F64,
    ) -> None: ...
    def __len__(self) -> int: ...

class PortfolioSession:
    def __init__(
        self,
        config: BacktestConfig | None = ...,
        account_type: str = ...,
        leverage: float = ...,
    ) -> None: ...
    def add_instrument(
        self,
        symbol: str,
        direction: int = ...,
        instrument_config: InstrumentConfig | None = ...,
        instrument: InstrumentSpec | None = ...,
        oms_type: str = ...,
    ) -> int: ...
    def set_bars(
        self,
        instrument: int,
        timestamps: _I64,
        open: _F64,
        high: _F64,
        low: _F64,
        close: _F64,
        volume: _F64,
    ) -> None: ...
    def set_bar_store(self, instrument: int, store: BarStore) -> None: ...
    def set_ticks(
        self,
        instrument: int,
        timestamps: _I64,
        ltp: _F64,
        bid: _F64 | None = ...,
        ask: _F64 | None = ...,
        buy_qty_delta: _F64 | None = ...,
        sell_qty_delta: _F64 | None = ...,
        ltq: _F64 | None = ...,
        bid_qty: _F64 | None = ...,
        ask_qty: _F64 | None = ...,
        oi: _F64 | None = ...,
    ) -> None: ...
    def set_depth(
        self,
        instrument: int,
        timestamps: _I64,
        bid_prices: Any,
        bid_sizes: Any,
        ask_prices: Any,
        ask_sizes: Any,
    ) -> None: ...
    def current_depth(
        self,
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]] | None: ...
    def seal(self) -> None: ...
    # Incremental (live) feed: append to the schedule tail in arrival order.
    # Each seals first and is idempotent, so batch warmup data merges ahead of
    # the first push. Drive appended events with current_event()/apply_current().
    # push_tick returns how many events it appended (0-2): a trade print, plus
    # a quote when ask > 0. ltq is the print's size when known (else the flow
    # deltas stand in); bid_qty/ask_qty size the L1 quote; oi rides the print.
    def push_tick(
        self,
        instrument: int,
        timestamp: int,
        ltp: float,
        bid: float = ...,
        ask: float = ...,
        buy_qty_delta: float = ...,
        sell_qty_delta: float = ...,
        ltq: float = ...,
        bid_qty: float = ...,
        ask_qty: float = ...,
        oi: float = ...,
    ) -> int: ...
    # (order_id, client_id, side, kind, status, filled_qty, units); status is
    # "accepted", "triggered" or "partially_filled"; units is nan unless the
    # order was placed in explicit units.
    def working_orders(
        self, instrument: int
    ) -> list[tuple[int, str, str, str, str, float, float]]: ...
    def push_bar(
        self,
        instrument: int,
        timestamp: int,
        open: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> None: ...
    # bids/asks are (price, size) lists, best level first.
    def push_depth(
        self,
        instrument: int,
        timestamp: int,
        bids: Sequence[tuple[float, float]],
        asks: Sequence[tuple[float, float]],
    ) -> None: ...
    # Events pushed or merged but not yet applied.
    def remaining(self) -> int: ...
    def __len__(self) -> int: ...
    # Bar sessions only; returns None on a tick event.
    def current(
        self,
    ) -> tuple[int, int, int, float, float, float, float, float] | None: ...
    # (kind, instrument, local_idx, ts, a, b, c, d, e); kind is
    # "bar" (o/h/l/c/v), "trade" (price, size, ...) or "quote" (bid, ask, ...).
    def current_event(
        self,
    ) -> tuple[str, int, int, int, float, float, float, float, float] | None: ...
    def apply_current(
        self,
        entry: bool = ...,
        exit: bool = ...,
        atr: float = ...,
        size_mult: float | None = ...,
        stop_price: float | None = ...,
        target_price: float | None = ...,
    ) -> list[EngineEvent]: ...
    # Apply schedule entries with timestamp < ts_ns. Stops immediately after
    # the first non-empty event batch and returns that batch's timestamp.
    def run_until(self, ts_ns: int) -> tuple[list[EngineEvent], int | None]: ...
    def walk_book(
        self, instrument: int, ts_now: int, drain: bool = ...
    ) -> list[EngineEvent]: ...
    def submit_order(self, instrument: int, *args: Any, **kwargs: Any) -> int: ...
    def cancel_order(self, instrument: int, idx: int, order_id: int) -> bool: ...
    def cancel_all_orders(self, instrument: int, idx: int) -> list[int]: ...
    def modify_order(
        self,
        instrument: int,
        order_id: int,
        units: float | None = ...,
        size_frac: float | None = ...,
        limit_price: float | None = ...,
        trigger_price: float | None = ...,
    ) -> bool: ...
    def link_oco(self, instrument: int, order_ids: list[int]) -> None: ...
    # Adopt a position the account already holds (broker-truth seeding): no
    # order, no fill, no fees, no trade record. Cash mode debits the cost
    # basis; a fully funded margin book locks it instead. Cash or leverage-1.0
    # margin, long-only. Must be called after seal() and before the first
    # apply_current() — enforced, since adopting mid-run understates max
    # drawdown. Returns the new position id.
    def adopt_position(
        self,
        instrument: int,
        timestamp_ns: int,
        price: float,
        size: float,
    ) -> int: ...
    def request_close(self, instrument: int, position_id: int) -> None: ...
    def set_underlying_price(
        self,
        instrument: int,
        price: float | None = ...,
    ) -> None: ...
    def positions(self, instrument: int) -> list[PositionSnapshot]: ...
    def position(self, instrument: int) -> PositionSnapshot | None: ...
    def equity(self) -> float: ...
    def cash(self) -> float: ...
    def free_capital(self) -> float: ...
    def is_halted(self) -> bool: ...
    def finish(self) -> PortfolioResult: ...

# --- Per-bar strategy session (class-based strategy contract) ---------------

class EngineEvent:
    kind: str
    idx: int
    price: float | None
    size: float | None
    direction: int | None
    trade: Trade | None
    reject_reason: str | None
    order_id: int | None
    client_order_id: str | None
    commission: float | None
    leaves: float | None
    gross_realized: float | None

class PositionSnapshot:
    position_id: int
    entry_idx: int
    entry_price: float
    size: float
    direction: int
    stop_price: float | None
    target_price: float | None

# A crossover strategy's decision cursor, in Rust: the deferred, repeat-safe
# lane of algotrade-nautilus's native runtime, answer for answer. Operands
# are (clock, fast key or -1, fast constant, slow key or -1, slow constant,
# crosses above).
class ReplayDeclined(RuntimeError): ...

# A replay's money rules -- sizer, cost model and price grid -- answered in
# the kernel: each method is the replay's money function of the same name,
# or None where only that function can answer. Decimals arrive as their str.
class MoneyModel:
    def __init__(
        self,
        *,
        sizer: str,
        percent: float,
        budget: float,
        quantity: str,
        lot: str,
        cash_precision: int,
        taker_fee: str,
        minimum: str,
        per_share: str,
        max_pct: str,
        limit_entries: bool,
        market_markup: float,
        buffer: float,
        tiers: list[tuple[str | None, str]],
        increment: str,
        increment_precision: int,
        price_precision: int,
        # The most the venue takes in one order: a spend that would buy more
        # buys this much (from LEAN_REPLAY_VERSION 15).
        max_quantity: str | None = None,
    ) -> None: ...
    def sized(self, cash: float, close: float, reference: float) -> float | None: ...
    def snap(self, reference: float, buy: bool) -> float | None: ...
    def affordable(self, cash: float, units: float, price: float) -> bool | None: ...
    def exhausted(self, cash: float, price: float) -> bool | None: ...

# A replay's log booked the way the caller's FillBook books it, returned by
# KernelSession.replay_rules given its book. Strings an execution and its
# report row share are one object wherever they appear. Until `booked`
# reads false -- a fill the caller's booking would raise on -- the columns
# answer; then only `log()` does, for the caller to book itself.
class ReplayLedger:
    submitted: int
    filled: int
    booked: bool
    balance: float
    def log(self) -> list[tuple[Any, ...]]: ...
    # Per fill: (order index, ts_event, last_qty, last_px, leaves_qty,
    # gross_realized, commission, balance after, reduces exposure).
    def fills(
        self,
    ) -> tuple[_I64, _I64, _F64, _F64, _F64, _F64, _F64, _F64, _Bool]: ...
    # Per order: (client_order_id, side, order_type, time_in_force,
    # quantity, price, expire_time_ns, is_reduce_only, ts_init, reason).
    def orders(
        self,
    ) -> list[
        tuple[str, str, str, str, float, float | None, int | None, bool, int, str]
    ]: ...
    # Per fill: (venue_order_id, trade_id).
    def fill_ids(self) -> list[tuple[str, str]]: ...
    # (opened_ns, peak units) per position.
    def peaks(self) -> tuple[_I64, _F64]: ...
    # (order index, status, ts_event) per order the venue ended, in order.
    def ends(self) -> list[tuple[int, str, int]]: ...
    # The order fills report's per-row columns by name, numbers and flags as
    # arrays, status as codes (0 FILLED, 1 CANCELED, 2 EXPIRED, 3
    # PARTIALLY_FILLED); None when nothing filled.
    def report(self) -> dict[str, list[Any] | np.ndarray] | None: ...

class CrossoverRuleSession:
    # Whether this build takes condition trees and level rules.
    LEVEL_RULES: bool
    # The decision rules this build transcribes (`RULE_SESSION_VERSION`).
    VERSION: int
    def __init__(
        self,
        reg_slots: list[int],
        reg_stream_index: list[int],
        reg_rank: list[int],
        reg_built: list[bool],
        reg_timestamps: list[_I64],
        reg_labels: list[_I64 | None],
        slot_close: list[_F64],
        slot_admits: list[_Bool | None],
        slot_decision: list[bool],
        key_slot: list[int],
        key_values: list[_F64],
        key_init: list[_Bool],
        exits: list[tuple[int, int, float, int, float, bool]],
        entries: list[tuple[int, int, float, int, float, bool]],
        n_clocks: int,
        legacy: bool,
        dispatch_timestamps: _I64,
        dispatch_positions: _I64,
        primary_close: _F64,
        dust: bool,
        position_required: bool,
        has_instrument: bool,
        size_increment: float,
        minimum_notional: float,
        *,
        # (kind, children, a_key, a_value, b_key, b_value, code, lower, upper)
        conditions: list[
            tuple[int, list[int], int, float, int, float, int, float, float]
        ]
        | None = ...,
        exit_roots: list[int] | None = ...,
        entry_roots: list[int] | None = ...,
        # (two_sided, size_increment, minimum_notional) of the contract.
        level: tuple[bool, float, float] | None = ...,
        # A two-sided run keeps no pending-close latch.
        two_sided: bool = ...,
        # The side an entry opens: 1, or -1 for a short node's rules.
        entry_side: int = ...,
        # Every crossing worked out once per evaluated bar, before any rule
        # reads it (`StrategySpec.crossings` "each_bar").
        each_bar: bool = ...,
        # The run's risk exits: (fee rate, close with limit orders,
        # (stop %, take-profit %) or None,
        # (slot, ATR values, ATR ready, stop, take profit, trailing) or None,
        # (slot, bars) or None). Every bar is then a callback.
        policies: tuple[
            float,
            bool,
            tuple[float, float] | None,
            tuple[int, _F64, _Bool, float, float, bool] | None,
            tuple[int, int] | None,
        ]
        | None = ...,
        # The open short's borrow the trade and ATR exits charge (policies
        # only): per primary bar its market date and the date a short opened
        # on it settles, both in days from the epoch; the first of those
        # dates; and one share's fee for each later day, summed, in units of
        # 1e-10 (`open_short_borrow`).
        borrow: tuple[_I32, _I32, int, _I64] | None = ...,
    ) -> None: ...
    # (processed, None or (side, reference price, None or (is exit, rule),
    # the risk exit that acted or None, the model close placed before it or
    # None, order style "default" | "market" | "limit")).
    def advance(
        self,
        now: int,
        idx: int,
        has_position: bool,
        net_position: float,
        pending_target: float | None = ...,
        *,
        # The account's raw position and its entry price (risk exits).
        quantity: float = ...,
        entry: float = ...,
        apply_policies: bool = ...,
    ) -> tuple[
        bool,
        tuple[
            int,
            float | None,
            tuple[bool, int] | None,
            str | None,
            float | None,
            str,
        ]
        | None,
    ]: ...
    def reopens_exits_before_dispatch(
        self,
        idx: int,
        has_position: bool,
        net_position: float,
        pending_target: float | None = ...,
    ) -> bool: ...
    # Whether the kernel would step this masked bar itself; asked on a copy.
    def probe_quiet_bar(
        self,
        idx: int,
        now: int,
        close: float,
        has_position: bool,
        net_position: float,
        cash: float,
        halted: bool,
        pending_target: float | None,
        quiet: tuple[int, float, float, float, float, float, float, float],
        *,
        quantity: float = ...,
        entry: float = ...,
    ) -> bool: ...
    # The fill's side (+1 buy, -1 sell), size and commission, and whether the
    # account is flat after it (risk exits book what the position paid); a
    # run that borrows names the primary bar the fill is stamped at and the
    # position it left.
    def on_fill(
        self,
        side: float = ...,
        quantity: float = ...,
        commission: float = ...,
        flat: bool = ...,
        *,
        bar: int | None = ...,
        position: float = ...,
    ) -> None: ...
    @property
    def has_policies(self) -> bool: ...
    @property
    def has_borrow(self) -> bool: ...
    # `NativeAccountView.accrued_borrow`: the open short's borrow so far.
    @property
    def accrued_borrow(self) -> float: ...
    @property
    def policy_resampled(self) -> bool: ...
    @property
    def visit_primary_after_fill(self) -> bool: ...
    @property
    def next_dispatch_index(self) -> int: ...
    @property
    def last_position(self) -> int: ...
    @property
    def last_reached(self) -> bool: ...
    @property
    def last_ready(self) -> bool: ...
    def snapshot(self) -> tuple[tuple, tuple, tuple, tuple]: ...

class KernelSession:
    REPLAY_VERSION: int
    def __init__(
        self,
        symbol: str = ...,
        direction: int = ...,
        config: BacktestConfig | None = ...,
        instrument_config: InstrumentConfig | None = ...,
        instrument: InstrumentSpec | None = ...,
        oms_type: str = ...,
        account_type: str = ...,
        leverage: float = ...,
    ) -> None: ...
    def step(
        self,
        idx: int,
        timestamp: int,
        open: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        entry: bool = ...,
        exit: bool = ...,
        atr: float = ...,
        size_mult: float | None = ...,
        stop_price: float | None = ...,
        target_price: float | None = ...,
        clock_only: bool = ...,
    ) -> list[EngineEvent]: ...
    def step_until_event(
        self,
        start: int,
        end: int,
        timestamps: _I64,
        open: _F64,
        high: _F64,
        low: _F64,
        close: _F64,
        volume: _F64,
        atr: _F64 | None = ...,
    ) -> tuple[int, list[EngineEvent]]: ...
    # Steps from `start` while each masked bar stays quiet for `rules` (see
    # CrossoverRuleSession): (0, idx, events) at the first bar with events,
    # (1, end - 1, []) at the end, (2, idx, []) at the first masked bar the
    # strategy must see. `quiet` is the cash halt's bound: (currency
    # precision, fraction, cap, units, markup, slack, fee, need at highest).
    def step_rules_until(
        self,
        start: int,
        end: int,
        timestamps: _I64,
        open: _F64,
        high: _F64,
        low: _F64,
        close: _F64,
        volume: _F64,
        atr: _F64 | None,
        mask: _Bool,
        rules: CrossoverRuleSession,
        halted: bool,
        pending_target: float | None,
        quiet: tuple[int, float, float, float, float, float, float, float],
    ) -> tuple[int, int, list[EngineEvent]]: ...
    # Runs every bar of this fresh session as the crossover replay whose
    # rules these are would, calling back into the money functions where it
    # sizes, prices, admits or halts: units(cash, close, reference),
    # snap(reference, buy), affordable(cash, units, price) and
    # exhausted(cash, price). `venue` is (bar ns, venue takes IOC, market
    # entry, market exit, market markup, size increment, minimum quantity,
    # minimum notional, lowest close, order id tag, first order seq, max
    # actions per timestamp). Returns what the strategy booked, in order:
    # ("submit", client_id, side, order_type, time_in_force, quantity, price,
    # expire_ns, reduce_only, decided_ns, arrived_on_ns, policies_after_fill,
    # reason -- why the order was sent: "entry", "signal", a risk policy's
    # name or "loan_cover"; a close's re-offers keep its first order's),
    # ("fill", client_id, now_ns, order_id, size, price, leaves,
    # gross_realized, commission) and ("end", client_id, status, now_ns).
    # Raises ReplayDeclined where the strategy would take a branch the replay
    # does not transcribe, leaving the session spent. Given `book` --
    # (balance, currency precision, size increment, size precision, price
    # precision, currency) -- it returns that record booked, a ReplayLedger.
    # Given `shorts` -- (cover at market, short attempts, stale bars, the
    # short gate's refusal, the loan clock's cover -- the cover bar and the
    # bar a composite contests the loan on -- and its admission) -- it is a
    # short node's replay (REPLAY_VERSION 2; the contested bar from 3).
    def replay_rules(
        self,
        timestamps: _I64,
        open: _F64,
        high: _F64,
        low: _F64,
        close: _F64,
        volume: _F64,
        atr: _F64 | None,
        mask: _Bool,
        rules: CrossoverRuleSession,
        quiet: tuple[int, float, float, float, float, float, float, float],
        venue: tuple[
            int, bool, bool, bool, float, float, float, float, float, str, int, int
        ],
        units: Callable[[float, float, float], float],
        snap: Callable[[float, bool], float],
        affordable: Callable[[float, float, float], bool],
        exhausted: Callable[[float, float], bool],
        gate: _Bool | None = ...,
        money: MoneyModel | None = ...,
        book: tuple[float, int, float, int, int, str] | None = ...,
        shorts: tuple[
            bool,
            int,
            int,
            Callable[[int, float, float, int | None], bool] | None,
            Callable[[int], int] | None,
            _Bool | None,
        ]
        | None = ...,
    ) -> list[tuple[Any, ...]] | ReplayLedger: ...
    def walk_book(self, ts_now: int) -> list[EngineEvent]: ...
    def submit_order(
        self,
        side: str,
        kind: str,
        submitted_idx: int,
        submitted_ts: int,
        client_id: str,
        units: float | None = ...,
        size_frac: float | None = ...,
        limit_price: float | None = ...,
        trigger_price: float | None = ...,
        tif: str = ...,
        expire_ns: int | None = ...,
        stop_price: float | None = ...,
        target_price: float | None = ...,
        offset: float | None = ...,
        offset_kind: str = ...,
        limit_offset: float = ...,
        post_only: bool = ...,
        reduce_only: bool = ...,
        arrives_before_bar: bool = ...,
        parent_id: int | None = ...,
    ) -> int: ...
    def link_oco(self, order_ids: list[int]) -> None: ...
    def cancel_order(self, idx: int, order_id: int) -> bool: ...
    def cancel_all_orders(self, idx: int) -> list[int]: ...
    def submit_twap(
        self,
        units: float,
        side: str,
        slices: int,
        interval_ns: int,
        submitted_idx: int,
        submitted_ts: int,
        client_id: str,
        reduce_only: bool = ...,
    ) -> int: ...
    def cancel_twap(self, algo_id: int, idx: int) -> bool: ...
    def set_underlying_price(self, price: float | None = ...) -> None: ...
    def modify_order(
        self,
        order_id: int,
        units: float | None = ...,
        size_frac: float | None = ...,
        limit_price: float | None = ...,
        trigger_price: float | None = ...,
    ) -> bool: ...
    def open_order_ids(self) -> list[int]: ...
    def positions(self) -> list[PositionSnapshot]: ...
    def request_close(self, position_id: int) -> None: ...
    def free_capital(self) -> float: ...
    def set_stop_price(
        self, price: float | None, position_id: int | None = ...
    ) -> None: ...
    def set_target_price(
        self, price: float | None, position_id: int | None = ...
    ) -> None: ...
    def equity(self) -> float: ...
    def cash(self) -> float: ...
    def is_in_position(self) -> bool: ...
    def position(self) -> PositionSnapshot | None: ...
    def finish(self) -> BacktestResult: ...

def resolve_atr_period(
    config: BacktestConfig | None = ...,
    instrument_config: InstrumentConfig | None = ...,
) -> int | None: ...

# The canonical report of a single-name replay, as the engine's
# PerformanceReportService writes it (execution_lane None), with the number
# of order fills report rows, the closed trade rows' realized P&L in order
# and the borrow fee charged; None where the result must be built in Python
# instead. symbol is the name the ledger booked; offsets are the (utc_ns,
# offset_ns) transitions of timezone, known through offsets_until_ns.
# financing is a run that may short: its primary bars' timestamps and its
# borrow terms on them, charged to the daily curve before the report.
def canonical_report(
    result: BacktestResult,
    ledger: ReplayLedger,
    *,
    symbol: str,
    starting: float,
    timezone: str,
    offsets: list[tuple[int, int]],
    offsets_until_ns: int,
    risk_free_rate: float = ...,
    financing: tuple[_I64, _Financing] | None = ...,
) -> tuple[dict[str, Any], int, list[float], float] | None: ...

# 2 from the build whose canonical_report charges a short's borrow.
CANONICAL_REPORT_VERSION: int

def indicator_twin(
    kind: str,
    params: dict[str, Any],
    open: _F64,
    high: _F64,
    low: _F64,
    close: _F64,
    volume: _F64,
) -> tuple[_Bool, dict[str, _F64]] | str: ...

# The lean lane: the account-coupled native replay of a library cell (a
# legacy spec of crossovers or level rules over one resample, its crossings
# worked out as each rule checks them or each bar, long, or short under its
# borrow terms), run on a market and frame shared by every cell of
# a stream. Its answers are that lane's to the bit; a cell outside the shape
# is named, never run.
class LeanDeclined(RuntimeError): ...

# 2 from the build whose lean replay takes a short node's terms; 3 from the
# one that works crossings out each bar (`each_bar`); 4 reads more than one of
# the symbol's streams; 5 replays risk exits; 6 declines a contested loan; 7
# reads a leg the rules never decide on (`LeanFrame.of_legs`' `decides`).
LEAN_REPLAY_VERSION: int

class LeanMarket:
    def __init__(
        self,
        timestamps: _I64,
        open: _F64,
        high: _F64,
        low: _F64,
        close: _F64,
        volume: _F64,
        lot: float,
        slices: float,
        transitions: list[tuple[int, int]],
    ) -> None: ...
    def __len__(self) -> int: ...

class LeanFrame:
    def __init__(
        self,
        market: LeanMarket,
        due: _I64,
        dispatch_timestamps: _I64,
        dispatch_positions: _I64,
        labels: _I64,
        close: _F64,
    ) -> None: ...
    # A frame of several of the symbol's streams, each (timestamps, labels,
    # close, dispatch_rank, built_by_strategy, stream_index); decides, per
    # leg, whether the rules decide on it (from LEAN_REPLAY_VERSION 7: a
    # reference leg they only read).
    @staticmethod
    def of_legs(
        market: LeanMarket,
        due: _I64,
        dispatch_timestamps: _I64,
        dispatch_positions: _I64,
        legs: list[tuple[_I64, _I64, _F64, int, bool, int]],
        *,
        decides: list[bool] | None = None,
    ) -> LeanFrame: ...
    def __len__(self) -> int: ...

# (a_key, a_value, b_key, b_value, above, clock)
_Cross = tuple[int, float, int, float, bool, int]
# (dust, position_required, has_instrument, size_increment, minimum_notional)
_RuleFlags = tuple[bool, bool, bool, float, float]
# (conditions, exit_roots, entry_roots, n_clocks, level)
_Tree = tuple[
    list[tuple[int, list[int], int, float, int, float, int, float, float]],
    list[int],
    list[int],
    int,
    tuple[bool, float, float],
]
_Terms = tuple[float, float, float | None, int | None, float, float, float, float]
_Venue = tuple[int, bool, bool, bool, float, float, float, float, float, str, int, int]
_Book = tuple[float, int, float, int, int, str]
# A short node's terms: (cover_market, max_attempts, max_stale_bars, admitted,
# loan, admission), admitted per bar whether a short from flat clears the
# borrow gate, loan a capped loan's (days, block_age, cover_bars,
# contest_bars), the last from LEAN_REPLAY_VERSION 6.
_Shorts = tuple[
    bool, int, int, _Bool | None, tuple[_I32, int, _I64, _I64] | None, _Bool | None
]
# Its borrow: (dates, settles, priced, first_day, end_day, units, terminal_ns),
# days counted from the epoch.
_Financing = tuple[_I32, _I32, bool, int, int, _I64, int]

def lean_replay(
    frame: LeanFrame,
    gate: _Bool | None,
    terms: _Terms,
    quiet: tuple[int, float, float, float, float, float, float, float],
    venue: _Venue,
    money: MoneyModel,
    book: _Book,
    keys: tuple[list[_F64], list[_Bool], _Bool | None, _Bool | None],
    entry: _Cross,
    exit: _Cross,
    flags: _RuleFlags,
    *,
    starting: float,
    timezone: str,
    offsets: list[tuple[int, int]],
    offsets_until_ns: int,
    jumps: bool = ...,
    log: bool = ...,
    tree: _Tree | None = ...,
    shorts: _Shorts | None = ...,
    financing: _Financing | None = ...,
    # `StrategySpec.crossings` "each_bar": every crossing once per evaluated
    # bar, before any rule reads one.
    each_bar: bool = ...,
    # (stale_close_pct, max_close_retries): a long close left resting is
    # canceled for drift on the next bar and re-sent once, from
    # LEAN_REPLAY_VERSION 12; one within the drift is waited on until a bar's
    # range fills it, from 13.
    resting: tuple[float, int] | None = ...,
) -> dict[str, Any]: ...

# Per cell, the dict lean_replay returns without its log (a str naming why
# where the cell leaves the lean shape), borrow_fee the borrow it was charged;
# with screen, one dict of arrays.
def lean_replay_many(
    frame: LeanFrame,
    gate: _Bool | None,
    terms: _Terms,
    quiet: tuple[int, float, float, float, float, float, float, float],
    venue: _Venue,
    money: MoneyModel,
    book: _Book,
    keys: tuple[list[_F64], list[_Bool], list[_Bool]],
    cells: list[tuple[list[int], int, int, _Cross, _Cross, _RuleFlags]],
    *,
    starting: float,
    timezone: str,
    offsets: list[tuple[int, int]],
    offsets_until_ns: int,
    threads: int = ...,
    screen: bool = ...,
    curve: bool = ...,
    timings: bool = ...,
    trees: list[_Tree | None] | None = ...,
    shorts: _Shorts | None = ...,
    financing: _Financing | None = ...,
    # Per cell, whether it works its crossings out each bar.
    each_bar: list[bool] | None = ...,
    # lean_replay's, every cell's.
    resting: tuple[float, int] | None = ...,
) -> Any: ...

# A traded series' decisions (`lean::decide`): one decider's keys are
# (values, ready, gated) -- the first `gated` its indicators', any after them
# its bar's prices.
_DecideKeys = tuple[list[_F64], list[_Bool], int]

def lean_decide_series(
    tree: _Tree,
    entry_sides: list[int],
    keys: _DecideKeys,
    *,
    each_bar: bool,
    legacy: bool,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int8]]: ...
def lean_decide_rank(
    tree: _Tree,
    entry_sides: list[int],
    members: list[tuple[_DecideKeys, _F64, _Bool]],
    delivered: list[npt.NDArray[np.int64]],
    by_name: list[int],
    top: int,
    permits: tuple[bool, bool],
    *,
    each_bar: bool,
    legacy: bool,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int8]]: ...

# A long-only cash book of members trading on complete instants
# (`python::portfolio_replay`), replayed for many cells at once: one
# `add_member` per member in the session's order, `seal`, `capture` the
# instants the book decides on, then `run` cells of (ordinals, weights).
# A cell's run is its `PortfolioResult`, its fill count, each order as
# submitted (seq, member, buy, quantity, price, reduce_only, ts_init) and what
# the venue did with them (seq, ts, kind, order_id, size, price, leaves,
# realized, commission) -- kind 0 a fill, 1 canceled, 2 expired -- or a `str`
# naming why the cell leaves the path the replay follows.
_ReplaySubmit = tuple[int, int, bool, float, float, bool, int]
_ReplayRecord = tuple[int, int, int, int, float, float, float, float, float]

class PortfolioReplay:
    def __init__(
        self,
        session: PortfolioSession,
        union: npt.NDArray[np.int64],
        *,
        starting_capital: float,
        currency_precision: int,
        sizer_percent: float,
        policy_order: list[int],
    ) -> None: ...
    def add_member(
        self,
        timestamps: npt.NDArray[np.int64],
        admitted: npt.NDArray[np.bool_] | None,
        exec_mark: npt.NDArray[np.float64],
        gate: npt.NDArray[np.bool_] | None,
        labels: npt.NDArray[np.int64],
        index: npt.NDArray[np.int64],
        delivered: npt.NDArray[np.int64],
        timer_fired: npt.NDArray[np.bool_],
        clocked: npt.NDArray[np.bool_],
        ohlc: npt.NDArray[np.float64],
        money: MoneyModel,
        *,
        price_precision: int,
        size_increment_precision: int,
        size_precision: int,
        min_notional: float | None,
        base_precision: int | None,
        urgent_tif: str,
        ttl_ns: int,
        str_rank: int,
        name_rank: int,
    ) -> None: ...
    def seal(self) -> None: ...
    def capture(
        self,
    ) -> tuple[
        npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.bool_]
    ]: ...
    def run(
        self,
        cells: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]],
        *,
        threads: int = ...,
    ) -> list[
        tuple[PortfolioResult, int, list[_ReplaySubmit], list[_ReplayRecord]] | str
    ]: ...

# Exact-arithmetic probes: Python's float arithmetic as the report uses it.
def _exact_fsum(values: list[float]) -> float | None: ...
def _exact_sum(values: list[float]) -> float: ...
def _exact_np_sum(values: list[float]) -> float: ...
def _exact_stdev(values: list[float]) -> float | None: ...
def _exact_median(values: list[float]) -> float | None: ...
def _exact_pow(base: float, exponent: float) -> float | None: ...
