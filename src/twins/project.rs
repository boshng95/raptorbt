//! Twins of the engine's own indicators (`src/indicators` in the engine),
//! which are Python: their arithmetic is CPython's float arithmetic.

use super::nautilus::{boxed, require, Ema, Macd};
use super::window::Window;
use super::{div, first_max, first_min, Bar, Declined, Params, Step, Twin};

const BANDS: &[&str] = &["lower", "middle", "upper"];

struct CloseChannel {
    period: usize,
    closes: Window,
    initialized: bool,
    upper: f64,
    middle: f64,
    lower: f64,
}

impl Twin for CloseChannel {
    fn update(&mut self, bar: &Bar) -> Step {
        self.closes.push(bar.close);
        if !self.initialized && self.closes.len() >= self.period {
            self.initialized = true;
        }
        self.upper = first_max(self.closes.as_slice().iter().copied());
        self.lower = first_min(self.closes.as_slice().iter().copied());
        self.middle = (self.upper + self.lower) / 2.0;
        Ok(())
    }

    fn initialized(&self) -> bool {
        self.initialized
    }

    fn names(&self) -> &'static [&'static str] {
        BANDS
    }

    fn read(&self, out: &mut [f64]) {
        out[0] = self.lower;
        out[1] = self.middle;
        out[2] = self.upper;
    }
}

struct MacdHistogram {
    macd_line: Macd,
    signal_ma: Ema,
    initialized: bool,
    macd: f64,
    signal: f64,
    value: f64,
}

impl Twin for MacdHistogram {
    fn update(&mut self, bar: &Bar) -> Step {
        self.macd_line.update(bar.close);
        self.macd = self.macd_line.value();
        if !Twin::initialized(&self.macd_line) {
            return Ok(());
        }
        self.signal_ma.update(self.macd);
        self.signal = self.signal_ma.value();
        self.value = self.macd - self.signal;
        if !self.initialized && self.signal_ma.initialized() {
            self.initialized = true;
        }
        Ok(())
    }

    fn initialized(&self) -> bool {
        self.initialized
    }

    fn names(&self) -> &'static [&'static str] {
        &["macd", "signal", "value"]
    }

    fn read(&self, out: &mut [f64]) {
        out[0] = self.macd;
        out[1] = self.signal;
        out[2] = self.value;
    }
}

/// `_SmoothedStochastic` (`schaff_trend_cycle.py`).
struct SmoothedStochastic {
    period: usize,
    window: Window,
    factor: f64,
    k: f64,
    value: f64,
}

impl SmoothedStochastic {
    const FLAT: f64 = 1e-9;

    fn new(period: usize, factor: f64) -> Self {
        SmoothedStochastic { period, window: Window::new(period), factor, k: 0.0, value: 0.0 }
    }

    fn update(&mut self, x: f64) -> Result<bool, Declined> {
        self.window.push(x);
        if self.window.len() < self.period {
            return Ok(false);
        }
        let lo = first_min(self.window.as_slice().iter().copied());
        let hi = first_max(self.window.as_slice().iter().copied());
        // The builtin `max(a, b)`: `a` unless `b > a`.
        let (a, b) = (hi.abs(), lo.abs());
        let larger = if b > a { b } else { a };
        if hi - lo > Self::FLAT * larger {
            self.k = div(100.0 * (x - lo), hi - lo)?;
        }
        self.value += self.factor * (self.k - self.value);
        Ok(true)
    }
}

struct SchaffTrendCycle {
    warmup_period: usize,
    macd: Macd,
    macd_stoch: SmoothedStochastic,
    cycle: SmoothedStochastic,
    closes: usize,
    initialized: bool,
    value: f64,
}

impl Twin for SchaffTrendCycle {
    fn update(&mut self, bar: &Bar) -> Step {
        self.closes += 1;
        self.macd.update(bar.close);
        if self.macd_stoch.update(self.macd.value())? && self.cycle.update(self.macd_stoch.value)? {
            self.value = self.cycle.value;
        }
        if !self.initialized && self.closes >= self.warmup_period {
            self.initialized = true;
        }
        Ok(())
    }

    fn initialized(&self) -> bool {
        self.initialized
    }

    fn names(&self) -> &'static [&'static str] {
        &["value"]
    }

    fn read(&self, out: &mut [f64]) {
        out[0] = self.value;
    }
}

/// `SignalLine`: an EMA of one output of another indicator's twin.
struct SignalLine {
    source: Box<dyn Twin>,
    field: usize,
    readings: Vec<f64>,
    signal_ma: Ema,
    initialized: bool,
    line: f64,
    signal: f64,
    value: f64,
}

impl Twin for SignalLine {
    fn update(&mut self, bar: &Bar) -> Step {
        self.source.update(bar)?;
        if !self.source.initialized() {
            return Ok(());
        }
        self.source.read(&mut self.readings);
        let line = self.readings[self.field];
        if line.is_nan() {
            return Ok(());
        }
        self.line = line;
        self.signal_ma.update(self.line);
        self.signal = self.signal_ma.value();
        self.value = self.line - self.signal;
        if !self.initialized && self.signal_ma.initialized() {
            self.initialized = true;
        }
        Ok(())
    }

    fn initialized(&self) -> bool {
        self.initialized
    }

    fn names(&self) -> &'static [&'static str] {
        &["line", "signal", "value"]
    }

    fn read(&self, out: &mut [f64]) {
        out[0] = self.line;
        out[1] = self.signal;
        out[2] = self.value;
    }
}

/// TA-Lib's Hilbert-transform constants.
const HT_A: f64 = 0.0962;
const HT_B: f64 = 0.5769;
/// TA-Lib's lookback for MAMA: 32, its unstable period being 0.
const MAMA_LOOKBACK: usize = 32;
/// What is left of the lead-in's start in FAMA (`_MAMA_RESIDUAL`).
const MAMA_RESIDUAL: f64 = 1e-8;
/// TA-Lib's lookback for HT_TRENDLINE and HT_SINE: 63, their unstable period
/// being 0.
const HILBERT_LOOKBACK: usize = 63;
/// TA-Lib's `SMOOTH_PRICE_SIZE`: the longest dominant cycle, in bars.
const CYCLE_BARS: usize = 50;

extern "C" {
    /// The C library's `sin`, which `math.sin` calls.
    #[link_name = "sin"]
    fn c_sin(x: f64) -> f64;
    /// The C library's `sincos`, which TA-Lib's DFT compiles to.
    #[link_name = "sincos"]
    fn c_sincos(x: f64, sin: *mut f64, cos: *mut f64);
}

/// `math.sin`.
fn sin(x: f64) -> f64 {
    // SAFETY: `sin` is a pure function of a double.
    unsafe { c_sin(std::hint::black_box(x)) }
}

/// One of the four Hilbert transforms for bars of one parity: three buffered
/// terms, its previous term and its previous input.
#[derive(Clone, Copy, Default)]
struct Hilbert {
    buffer: [f64; 3],
    previous: f64,
    previous_input: f64,
}

impl Hilbert {
    /// TA-Lib's `DO_HILBERT_TRANSFORM`, operation for operation.
    fn transform(&mut self, index: usize, input: f64, adjusted: f64) -> f64 {
        let term = HT_A * input;
        let mut value = -self.buffer[index];
        self.buffer[index] = term;
        value += term;
        value -= self.previous;
        self.previous = HT_B * self.previous_input;
        value += self.previous;
        self.previous_input = input;
        value * adjusted
    }
}

/// What a step of the loop hands on, from the bar its transforms start on.
struct Measured {
    /// The four-bar weighted mean of the close.
    smoothed: f64,
    /// I1 (the detrender three bars back) and Q1, the phasor MAMA reads.
    i1: f64,
    q1: f64,
    /// The period, updated on this bar.
    period: f64,
}

/// The loop TA-Lib's MAMA, HT_TRENDLINE and HT_SINE share: the price smoother
/// (`DO_PRICE_WMA`), the Hilbert transforms and the period they measure, as
/// the engine's `MESAAdaptiveMovingAverage._step` and `_DominantCycle._cycle`
/// run it. The transforms start on bar `start`: MAMA warms the smoother 9
/// bars, the others 34.
struct HilbertLoop {
    start: usize,
    rad2deg: f64,
    /// The step's index: TA-Lib's `today`.
    today: usize,
    /// The last three closes, newest first.
    closes: [f64; 3],
    wma_sub: f64,
    wma_sum: f64,
    trailing: f64,
    index: usize,
    period: f64,
    prev_i2: f64,
    prev_q2: f64,
    re: f64,
    im: f64,
    i1_odd2: f64,
    i1_odd3: f64,
    i1_even2: f64,
    i1_even3: f64,
    /// Detrender, Q1, jI and jQ, for even bars and then odd ones.
    hilbert: [[Hilbert; 4]; 2],
}

impl HilbertLoop {
    fn new(warm: usize) -> Self {
        HilbertLoop {
            start: 3 + warm,
            rad2deg: 180.0 / (4.0 * 1.0f64.atan()),
            today: 0,
            closes: [0.0; 3],
            wma_sub: 0.0,
            wma_sum: 0.0,
            trailing: 0.0,
            index: 0,
            period: 0.0,
            prev_i2: 0.0,
            prev_q2: 0.0,
            re: 0.0,
            im: 0.0,
            i1_odd2: 0.0,
            i1_odd3: 0.0,
            i1_even2: 0.0,
            i1_even3: 0.0,
            hilbert: [[Hilbert::default(); 4]; 2],
        }
    }

    /// One close through the loop: the price smoother's start, its warm-up,
    /// then the transforms and the period.
    #[allow(clippy::manual_clamp)]
    fn step(&mut self, price: f64) -> Option<Measured> {
        let today = self.today;
        let mut measured = None;
        if today >= self.start {
            let adjusted = 0.075 * self.period + 0.54;
            let smoothed = self.smooth(price);
            let odd = today & 1;
            let i1 = if odd == 1 { self.i1_odd3 } else { self.i1_even3 };
            let index = self.index;
            let [detrender_t, q1_t, ji_t, jq_t] = &mut self.hilbert[odd];
            let detrender = detrender_t.transform(index, smoothed, adjusted);
            let q1 = q1_t.transform(index, detrender, adjusted);
            let ji = ji_t.transform(index, i1, adjusted);
            let jq = jq_t.transform(index, q1, adjusted);
            if odd == 1 {
                self.i1_even3 = self.i1_even2;
                self.i1_even2 = detrender;
            } else {
                self.index = if index == 2 { 0 } else { index + 1 };
                self.i1_odd3 = self.i1_odd2;
                self.i1_odd2 = detrender;
            }
            let q2 = 0.2 * (q1 + ji) + 0.8 * self.prev_q2;
            let i2 = 0.2 * (i1 - jq) + 0.8 * self.prev_i2;
            self.re = 0.2 * (i2 * self.prev_i2 + q2 * self.prev_q2) + 0.8 * self.re;
            self.im = 0.2 * (i2 * self.prev_q2 - q2 * self.prev_i2) + 0.8 * self.im;
            self.prev_q2 = q2;
            self.prev_i2 = i2;
            // Comparisons, as TA-Lib's: `max` and `clamp` would treat a NaN
            // differently.
            let old = self.period;
            let mut period = old;
            if self.im != 0.0 && self.re != 0.0 {
                period = 360.0 / ((self.im / self.re).atan() * self.rad2deg);
            }
            if period > 1.5 * old {
                period = 1.5 * old;
            }
            if period < 0.67 * old {
                period = 0.67 * old;
            }
            if period < 6.0 {
                period = 6.0;
            } else if period > 50.0 {
                period = 50.0;
            }
            self.period = 0.2 * period + 0.8 * old;
            measured = Some(Measured { smoothed, i1, q1, period: self.period });
        } else if today >= 3 {
            self.smooth(price);
        } else if today == 0 {
            self.wma_sub = price;
            self.wma_sum = price;
        } else if today == 1 {
            self.wma_sub += price;
            self.wma_sum += price * 2.0;
        } else {
            self.wma_sub += price;
            self.wma_sum += price * 3.0;
            self.trailing = 0.0;
        }
        self.closes = [price, self.closes[0], self.closes[1]];
        self.today = today + 1;
        measured
    }

    /// TA-Lib's `DO_PRICE_WMA`: the four-bar weighted mean of the close.
    fn smooth(&mut self, price: f64) -> f64 {
        self.wma_sub += price;
        self.wma_sub -= self.trailing;
        self.wma_sum += price * 4.0;
        self.trailing = self.closes[2];
        let smoothed = self.wma_sum * 0.1;
        self.wma_sum -= self.wma_sub;
        smoothed
    }
}

/// The engine's `MESAAdaptiveMovingAverage` (`src/indicators/talib_indicators.py`):
/// TA-Lib's `MAMA` (`ta_MAMA.c`, 0.6.4) as a state machine, run over a
/// lead-in of its first close repeated so both averages start at the price,
/// and ready once TA-Lib's lookback has passed. Its readings are TA-Lib's
/// over the lead-in and the whole series.
struct Mama {
    fast_limit: f64,
    slow_limit: f64,
    lead_in: usize,
    count: usize,
    cycle: HilbertLoop,
    mama: f64,
    fama: f64,
    prev_phase: f64,
    value: f64,
    fama_value: f64,
}

impl Mama {
    fn new(fast_limit: f64, slow_limit: f64) -> Self {
        let lead = (MAMA_RESIDUAL.ln() / (1.0 - fast_limit / 2.0).ln()).ceil() as usize;
        Mama {
            fast_limit,
            slow_limit,
            lead_in: MAMA_LOOKBACK + lead,
            count: 0,
            cycle: HilbertLoop::new(9),
            mama: 0.0,
            fama: 0.0,
            prev_phase: 0.0,
            value: 0.0,
            fama_value: 0.0,
        }
    }

    /// One close through TA-Lib's loop, then the phase and both averages.
    fn step(&mut self, price: f64) {
        let Some(Measured { i1, q1, .. }) = self.cycle.step(price) else {
            return;
        };
        let phase = if i1 != 0.0 { (q1 / i1).atan() * self.cycle.rad2deg } else { 0.0 };
        let mut delta = self.prev_phase - phase;
        self.prev_phase = phase;
        if delta < 1.0 {
            delta = 1.0;
        }
        let mut alpha = self.fast_limit;
        if delta > 1.0 {
            alpha = self.fast_limit / delta;
            if alpha < self.slow_limit {
                alpha = self.slow_limit;
            }
        }
        self.mama = alpha * price + (1.0 - alpha) * self.mama;
        alpha *= 0.5;
        self.fama = alpha * self.mama + (1.0 - alpha) * self.fama;
    }
}

impl Twin for Mama {
    fn update(&mut self, bar: &Bar) -> Step {
        if self.count == 0 {
            for _ in 0..self.lead_in {
                self.step(bar.close);
            }
        }
        self.step(bar.close);
        self.count += 1;
        if self.count > MAMA_LOOKBACK {
            self.value = self.mama;
            self.fama_value = self.fama;
        }
        Ok(())
    }

    fn initialized(&self) -> bool {
        self.count > MAMA_LOOKBACK
    }

    fn names(&self) -> &'static [&'static str] {
        &["fama", "value"]
    }

    fn read(&self, out: &mut [f64]) {
        out[0] = self.fama_value;
        out[1] = self.value;
    }
}

/// The newest `CYCLE_BARS` values, newest first: each written at `cursor`
/// and `cursor + CYCLE_BARS`.
struct Recent {
    values: [f64; 2 * CYCLE_BARS],
    cursor: usize,
}

impl Recent {
    fn new() -> Self {
        Recent { values: [0.0; 2 * CYCLE_BARS], cursor: 0 }
    }

    fn push(&mut self, value: f64) {
        self.cursor = if self.cursor == 0 { CYCLE_BARS - 1 } else { self.cursor - 1 };
        self.values[self.cursor] = value;
        self.values[self.cursor + CYCLE_BARS] = value;
    }

    /// The newest `count`, newest first.
    fn newest(&self, count: usize) -> &[f64] {
        &self.values[self.cursor..self.cursor + count.min(CYCLE_BARS)]
    }
}

/// The dominant cycle in whole bars, as TA-Lib's `(int)` truncates it; a NaN
/// is none, as on x86-64.
fn cycle_bars(smooth_period: f64) -> usize {
    (smooth_period + 0.5) as usize
}

/// The engine's `HilbertTrendline`: TA-Lib's `HT_TRENDLINE`
/// (`ta_HT_TRENDLINE.c`, 0.6.4) as a state machine, its readings TA-Lib's
/// over the whole series from its 64th bar.
struct HilbertTrendline {
    cycle: HilbertLoop,
    smooth_period: f64,
    closes: Recent,
    /// The mean close over the cycle on the last three bars, newest first.
    trend: [f64; 3],
    value: f64,
}

impl Twin for HilbertTrendline {
    fn update(&mut self, bar: &Bar) -> Step {
        self.closes.push(bar.close);
        let Some(measured) = self.cycle.step(bar.close) else {
            return Ok(());
        };
        self.smooth_period = 0.33 * measured.period + 0.67 * self.smooth_period;
        let bars = cycle_bars(self.smooth_period);
        // Added newest first, as TA-Lib adds them.
        let mut mean = 0.0;
        for &close in self.closes.newest(bars) {
            mean += close;
        }
        if bars > 0 {
            mean /= bars as f64;
        }
        let [trend1, trend2, trend3] = self.trend;
        self.trend = [mean, trend1, trend2];
        if self.cycle.today > HILBERT_LOOKBACK {
            self.value = (4.0 * mean + 3.0 * trend1 + 2.0 * trend2 + trend3) / 10.0;
        }
        Ok(())
    }

    fn initialized(&self) -> bool {
        self.cycle.today > HILBERT_LOOKBACK
    }

    fn names(&self) -> &'static [&'static str] {
        &["value"]
    }

    fn read(&self, out: &mut [f64]) {
        out[0] = self.value;
    }
}

/// The sines and cosines of the angles HT_SINE's DFT turns through over a
/// cycle of each length up to `CYCLE_BARS`, a cycle of `n` bars at
/// `n * (n - 1) / 2`: from C's `sincos`, as TA-Lib's compiled loop and the
/// engine's `_TURNS` take them.
fn turns() -> &'static [(f64, f64)] {
    static TURNS: std::sync::OnceLock<Vec<(f64, f64)>> = std::sync::OnceLock::new();
    TURNS.get_or_init(|| {
        let two_pi = 1.0f64.atan() * 8.0;
        let mut turns = Vec::with_capacity(CYCLE_BARS * (CYCLE_BARS + 1) / 2);
        for n in 1..=CYCLE_BARS {
            for i in 0..n {
                let (mut sine, mut cosine) = (0.0, 0.0);
                // SAFETY: `sincos` writes the two doubles it is pointed at.
                unsafe {
                    c_sincos(
                        std::hint::black_box((i as f64 * two_pi) / n as f64),
                        &mut sine,
                        &mut cosine,
                    )
                };
                turns.push((sine, cosine));
            }
        }
        turns
    })
}

/// The engine's `HilbertSineWave`: TA-Lib's `HT_SINE` (`ta_HT_SINE.c`,
/// 0.6.4) as a state machine, its readings TA-Lib's over the whole series
/// from its 64th bar.
struct HilbertSineWave {
    cycle: HilbertLoop,
    smooth_period: f64,
    /// The smoothed prices, from the transforms' first bar on.
    smoothed: Recent,
    /// The dominant cycle's phase in degrees.
    phase: f64,
    turns: &'static [(f64, f64)],
    deg2rad: f64,
    sine: f64,
    lead_sine: f64,
}

impl Twin for HilbertSineWave {
    fn update(&mut self, bar: &Bar) -> Step {
        let Some(measured) = self.cycle.step(bar.close) else {
            return Ok(());
        };
        self.smooth_period = 0.33 * measured.period + 0.67 * self.smooth_period;
        self.smoothed.push(measured.smoothed);
        let bars = cycle_bars(self.smooth_period).min(CYCLE_BARS);
        let offset = bars * bars.saturating_sub(1) / 2;
        let (mut real, mut imag) = (0.0, 0.0);
        for (&(sine, cosine), &price) in
            self.turns[offset..offset + bars].iter().zip(self.smoothed.newest(bars))
        {
            real += sine * price;
            imag += cosine * price;
        }
        let rad2deg = self.cycle.rad2deg;
        let size = imag.abs();
        if size > 0.0 {
            self.phase = (real / imag).atan() * rad2deg;
        } else if size <= 0.01 {
            if real < 0.0 {
                self.phase -= 90.0;
            } else if real > 0.0 {
                self.phase += 90.0;
            }
        }
        self.phase += 90.0;
        self.phase += 360.0 / self.smooth_period;
        if imag < 0.0 {
            self.phase += 180.0;
        }
        if self.phase > 315.0 {
            self.phase -= 360.0;
        }
        if self.cycle.today > HILBERT_LOOKBACK {
            self.sine = sin(self.phase * self.deg2rad);
            self.lead_sine = sin((self.phase + 45.0) * self.deg2rad);
        }
        Ok(())
    }

    fn initialized(&self) -> bool {
        self.cycle.today > HILBERT_LOOKBACK
    }

    fn names(&self) -> &'static [&'static str] {
        &["lead_sine", "sine"]
    }

    fn read(&self, out: &mut [f64]) {
        out[0] = self.lead_sine;
        out[1] = self.sine;
    }
}

/// The twin of the engine's indicator class *kind*, if it has one here.
pub(super) fn build(kind: &str, params: &Params) -> Option<Result<Box<dyn Twin>, Declined>> {
    let built = match kind {
        "CloseChannel" => (|| {
            let period = params.period_or("period", 20)?;
            boxed(CloseChannel {
                period,
                closes: Window::new(period),
                initialized: false,
                upper: 0.0,
                middle: 0.0,
                lower: 0.0,
            })
        })(),
        "MACDHistogram" => (|| {
            let fast = params.period_or("fast_period", 12)?;
            let slow = params.period_or("slow_period", 26)?;
            let signal = params.period_or("signal_period", 9)?;
            boxed(MacdHistogram {
                macd_line: Macd::new(fast, slow)?,
                signal_ma: Ema::exponential(signal),
                initialized: false,
                macd: 0.0,
                signal: 0.0,
                value: 0.0,
            })
        })(),
        "SchaffTrendCycle" => (|| {
            let fast = params.period_or("fast_period", 23)?;
            let slow = params.period_or("slow_period", 50)?;
            let stoch = params.period_or("stoch_period", 10)?;
            let factor = params.float_or("factor", 0.5)?;
            require(stoch >= 2, "stoch_period < 2")?;
            require(0.0 < factor && factor <= 1.0, "factor outside (0, 1]")?;
            boxed(SchaffTrendCycle {
                warmup_period: slow + 2 * stoch - 2,
                macd: Macd::new(fast, slow)?,
                macd_stoch: SmoothedStochastic::new(stoch, factor),
                cycle: SmoothedStochastic::new(stoch, factor),
                closes: 0,
                initialized: false,
                value: 0.0,
            })
        })(),
        "SignalLine" => (|| {
            let source = params.text_or("source", "Trix")?;
            let ema_period = params.period_or("ema_period", 9)?;
            let source_field = params.text_or("source_field", "value")?;
            require(source != "SignalLine", "a SignalLine of a SignalLine")?;
            let twin = super::build(&source, &params.rest())?;
            let field =
                twin.names().iter().position(|&name| name == source_field).ok_or_else(|| {
                    Declined::new(format!("{source} has no twin output {source_field}"))
                })?;
            let readings = vec![0.0; twin.names().len()];
            boxed(SignalLine {
                source: twin,
                field,
                readings,
                signal_ma: Ema::exponential(ema_period),
                initialized: false,
                line: 0.0,
                signal: 0.0,
                value: 0.0,
            })
        })(),
        "MESAAdaptiveMovingAverage" => (|| {
            let fast = params.float_or("fast_limit", 0.5)?;
            let slow = params.float_or("slow_limit", 0.05)?;
            require(0.01 <= slow && slow < fast && fast <= 0.99, "limits the constructor refuses")?;
            boxed(Mama::new(fast, slow))
        })(),
        "HilbertTrendline" => boxed(HilbertTrendline {
            cycle: HilbertLoop::new(34),
            smooth_period: 0.0,
            closes: Recent::new(),
            trend: [0.0; 3],
            value: 0.0,
        }),
        "HilbertSineWave" => boxed(HilbertSineWave {
            cycle: HilbertLoop::new(34),
            smooth_period: 0.0,
            smoothed: Recent::new(),
            phase: 0.0,
            turns: turns(),
            deg2rad: 1.0 / (45.0 / 1.0f64.atan()),
            sine: 0.0,
            lead_sine: 0.0,
        }),
        _ => return None,
    };
    Some(built)
}
