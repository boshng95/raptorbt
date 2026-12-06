//! Twins of the engine's windowed TA-Lib indicators (`TalibIndicator` in
//! the engine's `talib_indicators.py`).
//!
//! Each of those runs a TA-Lib function's single-value form over its newest
//! `lookback + 1` bars on every bar, so its reading is TA-Lib's arithmetic
//! over that window alone, started afresh: TA-Lib 0.6.4's `ta_MFI.c`,
//! `ta_TRIMA.c`, `ta_ACCBANDS.c` (over `ta_SMA.c`), `ta_IMI.c` and
//! `ta_ULTOSC.c`, run on exactly `lookback + 1` inputs. A twin keeps each
//! bar's terms -- which depend only on the bar and the one before it -- and
//! sums the window's afresh in TA-Lib's order, so it reads what the engine's
//! indicator reads to the bit. None of these functions multiplies into an
//! add that a compiler could fuse, other than by a power of two, which
//! rounds the same fused or not.

use super::nautilus::{boxed, require};
use super::{Bar, Declined, Params, Step, Twin};

const BANDS: &[&str] = &["lower", "middle", "upper"];

/// TA-Lib's range for these functions' periods.
const MAX_PERIOD: usize = 100_000;

/// `TA_IS_ZERO`, with TA-Lib's `TA_EPSILON`.
#[inline]
fn is_zero(value: f64) -> bool {
    -1e-14 < value && value < 1e-14
}

/// The newest `capacity` terms, oldest first, readable as one slice: each
/// is written at `slot` and `slot + capacity`.
struct Terms {
    data: Vec<f64>,
    capacity: usize,
    slot: usize,
}

impl Terms {
    fn new(capacity: usize) -> Self {
        Terms { data: vec![0.0; 2 * capacity], capacity, slot: 0 }
    }

    #[inline]
    fn push(&mut self, value: f64) {
        self.data[self.slot] = value;
        self.data[self.slot + self.capacity] = value;
        self.slot += 1;
        if self.slot == self.capacity {
            self.slot = 0;
        }
    }

    /// The newest *count* terms, oldest first (`count <= capacity`).
    #[inline]
    fn newest(&self, count: usize) -> &[f64] {
        let end = self.slot + self.capacity;
        &self.data[end - count..end]
    }
}

/// `periodTotal`'s way: a C double summed from zero, oldest first.
#[inline]
fn total(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &value in values {
        sum += value;
    }
    sum
}

/// A period TA-Lib takes, from `lowest` to 100000.
fn period(params: &Params, name: &str, default: usize, lowest: usize) -> Result<usize, Declined> {
    let value = params.period_or(name, default)?;
    require((lowest..=MAX_PERIOD).contains(&value), "a period TA-Lib refuses")?;
    Ok(value)
}

/// `MoneyFlowIndex`: TA-Lib `MFI` over `period + 1` bars.
struct MoneyFlowIndex {
    period: usize,
    bars: usize,
    typical: f64,
    positive: Terms,
    negative: Terms,
    value: f64,
}

impl Twin for MoneyFlowIndex {
    fn update(&mut self, bar: &Bar) -> Step {
        let typical = (bar.high + bar.low + bar.close) / 3.0;
        if self.bars > 0 {
            let change = typical - self.typical;
            let flow = typical * bar.volume;
            // TA-Lib adds a flow to the side it moved; a zero added to the
            // other side, which starts at zero, leaves it as it was.
            let (positive, negative) = if change < 0.0 {
                (0.0, flow)
            } else if change > 0.0 {
                (flow, 0.0)
            } else {
                (0.0, 0.0)
            };
            self.positive.push(positive);
            self.negative.push(negative);
        }
        self.typical = typical;
        self.bars += 1;
        if self.bars > self.period {
            let positive = total(self.positive.newest(self.period));
            let negative = total(self.negative.newest(self.period));
            let flow = positive + negative;
            self.value = if flow < 1.0 { 0.0 } else { 100.0 * (positive / flow) };
        }
        Ok(())
    }

    fn initialized(&self) -> bool {
        self.bars > self.period
    }

    fn names(&self) -> &'static [&'static str] {
        &["value"]
    }

    fn read(&self, out: &mut [f64]) {
        out[0] = self.value;
    }
}

/// `TriangularMovingAverage`: TA-Lib `TRIMA` over `period` bars, its
/// numerator built as its first output's is.
struct TriangularMovingAverage {
    period: usize,
    /// The last close of TA-Lib's first loop, which runs back from it.
    middle: usize,
    factor: f64,
    bars: usize,
    closes: Terms,
    value: f64,
}

impl TriangularMovingAverage {
    fn new(period: usize) -> Result<Self, Declined> {
        let half = period >> 1;
        // TA-Lib's weight sum is a C `int`; past its range it would wrap.
        let (middle, weights) = if period % 2 == 1 {
            (half, (half + 1) * (half + 1))
        } else {
            (half - 1, half * (half + 1))
        };
        require(weights <= i32::MAX as usize, "a weight sum TA-Lib's int overflows")?;
        Ok(TriangularMovingAverage {
            period,
            middle,
            factor: 1.0 / weights as f64,
            bars: 0,
            closes: Terms::new(period),
            value: 0.0,
        })
    }
}

impl Twin for TriangularMovingAverage {
    fn update(&mut self, bar: &Bar) -> Step {
        self.closes.push(bar.close);
        self.bars += 1;
        if self.bars >= self.period {
            let closes = self.closes.newest(self.period);
            let (older, newer) = closes.split_at(self.middle + 1);
            let mut numerator = 0.0;
            let mut sub = 0.0;
            for &close in older.iter().rev() {
                sub += close;
                numerator += sub;
            }
            let mut add = 0.0;
            for &close in newer {
                add += close;
                numerator += add;
            }
            self.value = numerator * self.factor;
        }
        Ok(())
    }

    fn initialized(&self) -> bool {
        self.bars >= self.period
    }

    fn names(&self) -> &'static [&'static str] {
        &["value"]
    }

    fn read(&self, out: &mut [f64]) {
        out[0] = self.value;
    }
}

/// `AccelerationBands`: TA-Lib `ACCBANDS` over `period` bars, each band
/// `TA_INT_SMA` of its terms.
struct AccelerationBands {
    period: usize,
    bars: usize,
    uppers: Terms,
    closes: Terms,
    lowers: Terms,
    upper: f64,
    middle: f64,
    lower: f64,
}

impl Twin for AccelerationBands {
    fn update(&mut self, bar: &Bar) -> Step {
        let width = bar.high + bar.low;
        let (upper, lower) = if is_zero(width) {
            (bar.high, bar.low)
        } else {
            let width = 4.0 * (bar.high - bar.low) / width;
            (bar.high * (1.0 + width), bar.low * (1.0 - width))
        };
        self.uppers.push(upper);
        self.closes.push(bar.close);
        self.lowers.push(lower);
        self.bars += 1;
        if self.bars >= self.period {
            let period = self.period as f64;
            self.upper = total(self.uppers.newest(self.period)) / period;
            self.middle = total(self.closes.newest(self.period)) / period;
            self.lower = total(self.lowers.newest(self.period)) / period;
        }
        Ok(())
    }

    fn initialized(&self) -> bool {
        self.bars >= self.period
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

/// `IntradayMomentumIndex`: TA-Lib `IMI` over `period` bars. A window of
/// bars that all close where they open reads 0/0, NaN, as TA-Lib's does.
struct IntradayMomentumIndex {
    period: usize,
    bars: usize,
    ups: Terms,
    downs: Terms,
    value: f64,
}

impl Twin for IntradayMomentumIndex {
    fn update(&mut self, bar: &Bar) -> Step {
        let (up, down) = if bar.close > bar.open {
            (bar.close - bar.open, 0.0)
        } else {
            (0.0, bar.open - bar.close)
        };
        self.ups.push(up);
        self.downs.push(down);
        self.bars += 1;
        if self.bars >= self.period {
            let up = total(self.ups.newest(self.period));
            let down = total(self.downs.newest(self.period));
            self.value = 100.0 * (up / (up + down));
        }
        Ok(())
    }

    fn initialized(&self) -> bool {
        self.bars >= self.period
    }

    fn names(&self) -> &'static [&'static str] {
        &["value"]
    }

    fn read(&self, out: &mut [f64]) {
        out[0] = self.value;
    }
}

/// `UltimateOscillator`: TA-Lib `ULTOSC` over `slow + 1` bars.
struct UltimateOscillator {
    fast: usize,
    mid: usize,
    slow: usize,
    bars: usize,
    close: f64,
    /// Each bar's close above its true low, and its true range.
    pressure: Terms,
    ranges: Terms,
    value: f64,
}

impl Twin for UltimateOscillator {
    fn update(&mut self, bar: &Bar) -> Step {
        if self.bars > 0 {
            let previous = self.close;
            let true_low = if bar.low < previous { bar.low } else { previous };
            let mut range = bar.high - bar.low;
            let gap = (previous - bar.high).abs();
            if gap > range {
                range = gap;
            }
            let gap = (previous - bar.low).abs();
            if gap > range {
                range = gap;
            }
            self.pressure.push(bar.close - true_low);
            self.ranges.push(range);
        }
        self.close = bar.close;
        self.bars += 1;
        if self.bars > self.slow {
            let mut output = 0.0;
            for (period, weight) in
                [(self.fast, Some(4.0)), (self.mid, Some(2.0)), (self.slow, None)]
            {
                let range = total(self.ranges.newest(period));
                if !is_zero(range) {
                    let ratio = total(self.pressure.newest(period)) / range;
                    output += match weight {
                        Some(weight) => weight * ratio,
                        None => ratio,
                    };
                }
            }
            self.value = 100.0 * (output / 7.0);
        }
        Ok(())
    }

    fn initialized(&self) -> bool {
        self.bars > self.slow
    }

    fn names(&self) -> &'static [&'static str] {
        &["value"]
    }

    fn read(&self, out: &mut [f64]) {
        out[0] = self.value;
    }
}

/// The twin of the engine's TA-Lib indicator class *kind*, if it has one here.
pub(super) fn build(kind: &str, params: &Params) -> Option<Result<Box<dyn Twin>, Declined>> {
    let built = match kind {
        "MoneyFlowIndex" => (|| {
            let period = period(params, "period", 14, 2)?;
            boxed(MoneyFlowIndex {
                period,
                bars: 0,
                typical: 0.0,
                positive: Terms::new(period),
                negative: Terms::new(period),
                value: 0.0,
            })
        })(),
        "TriangularMovingAverage" => (|| {
            let period = period(params, "period", 30, 2)?;
            boxed(TriangularMovingAverage::new(period)?)
        })(),
        "AccelerationBands" => (|| {
            let period = period(params, "period", 20, 2)?;
            boxed(AccelerationBands {
                period,
                bars: 0,
                uppers: Terms::new(period),
                closes: Terms::new(period),
                lowers: Terms::new(period),
                upper: 0.0,
                middle: 0.0,
                lower: 0.0,
            })
        })(),
        "IntradayMomentumIndex" => (|| {
            let period = period(params, "period", 14, 2)?;
            boxed(IntradayMomentumIndex {
                period,
                bars: 0,
                ups: Terms::new(period),
                downs: Terms::new(period),
                value: 0.0,
            })
        })(),
        "UltimateOscillator" => (|| {
            let fast = period(params, "fast_period", 7, 1)?;
            let mid = period(params, "mid_period", 14, 1)?;
            let slow = period(params, "slow_period", 28, 1)?;
            require(fast < mid && mid < slow, "periods the constructor refuses")?;
            boxed(UltimateOscillator {
                fast,
                mid,
                slow,
                bars: 0,
                close: 0.0,
                pressure: Terms::new(slow),
                ranges: Terms::new(slow),
                value: 0.0,
            })
        })(),
        _ => return None,
    };
    Some(built)
}

#[cfg(test)]
mod tests {
    use super::super::{compute, Columns, Param, Params};

    fn params(items: &[(&str, i64)]) -> Params {
        Params::new(
            items.iter().map(|(name, value)| (name.to_string(), Param::Int(*value))).collect(),
        )
    }

    fn series(kind: &str, items: &[(&str, i64)], bars: &[[f64; 5]]) -> (Vec<bool>, Vec<Vec<f64>>) {
        let field = |k: usize| bars.iter().map(|bar| bar[k]).collect::<Vec<f64>>();
        let (open, high, low, close, volume) = (field(0), field(1), field(2), field(3), field(4));
        let columns =
            Columns { open: &open, high: &high, low: &low, close: &close, volume: &volume };
        let found = compute(kind, &params(items), &columns).unwrap();
        (found.initialized, found.outputs.into_iter().map(|(_, values)| values).collect())
    }

    fn ramp(count: usize) -> Vec<[f64; 5]> {
        (0..count)
            .map(|i| {
                let close = 10.0 + i as f64;
                [close - 0.5, close + 1.0, close - 1.0, close, 100.0]
            })
            .collect()
    }

    #[test]
    fn trima_weights_rise_then_fall() {
        // TRIMA(4) = (a + 2b + 2c + d) / 6, TRIMA(5) = (a + 2b + 3c + 2d + e) / 9.
        let (initialized, values) = series("TriangularMovingAverage", &[("period", 4)], &ramp(6));
        assert_eq!(initialized, [false, false, false, true, true, true]);
        assert_eq!(values[0][3], (10.0 + 2.0 * 11.0 + 2.0 * 12.0 + 13.0) / 6.0);
        let (_, values) = series("TriangularMovingAverage", &[("period", 5)], &ramp(6));
        assert_eq!(values[0][5], (11.0 + 2.0 * 12.0 + 3.0 * 13.0 + 2.0 * 14.0 + 15.0) / 9.0);
    }

    #[test]
    fn mfi_of_rising_prices_is_a_hundred_after_period_plus_one_bars() {
        let (initialized, values) = series("MoneyFlowIndex", &[("period", 3)], &ramp(5));
        assert_eq!(initialized, [false, false, false, true, true]);
        assert_eq!(values[0][3], 100.0);
    }

    #[test]
    fn imi_of_doji_reads_nan() {
        let doji = vec![[5.0, 6.0, 4.0, 5.0, 1.0]; 4];
        let (initialized, values) = series("IntradayMomentumIndex", &[("period", 3)], &doji);
        assert_eq!(initialized, [false, false, true, true]);
        assert!(values[0][3].is_nan());
    }

    #[test]
    fn ultosc_reads_after_slow_plus_one_bars_and_skips_flat_ranges() {
        let flat = vec![[5.0, 5.0, 5.0, 5.0, 1.0]; 5];
        let items = [("fast_period", 1), ("mid_period", 2), ("slow_period", 3)];
        let (initialized, values) = series("UltimateOscillator", &items, &flat);
        assert_eq!(initialized, [false, false, false, true, true]);
        assert_eq!(values[0][4], 0.0);
    }

    #[test]
    fn periods_talib_refuses_decline() {
        let columns = Columns { open: &[], high: &[], low: &[], close: &[], volume: &[] };
        for (kind, items) in [
            ("MoneyFlowIndex", vec![("period", 1)]),
            ("TriangularMovingAverage", vec![("period", 100_001)]),
            ("TriangularMovingAverage", vec![("period", 99_999)]),
            ("UltimateOscillator", vec![("fast_period", 14), ("mid_period", 7)]),
        ] {
            assert!(compute(kind, &params(&items), &columns).is_err(), "{kind} {items:?}");
        }
    }
}
