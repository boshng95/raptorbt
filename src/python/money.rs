//! A replay's money, in the kernel: the caller's sizing, price grid, cash
//! check and cash halt, computed exactly as the caller computes them.
//!
//! `SignalReplay` answers four questions through Python functions -- what an
//! entry is sized at (`sized`), what price grid an order lands on
//! (`snapped`), whether cash pays for an order (`TradeCost.can_afford`) and
//! whether the cash halt holds (`cash_is_exhausted`) -- and a replay asks
//! them hundreds of times a run. Each is `Decimal` arithmetic over floats
//! read through their shortest repr (`src/sizing/cost.py`), a venue's tick
//! table and Nautilus's `Price` grid. This module is that arithmetic on exact
//! decimals.
//!
//! Python's `Decimal` rounds every result to 28 significant digits. Every
//! value here is computed exactly, and an answer is given only when each
//! value the Python computation forms provably fits in those digits, so the
//! two agree by construction. Anything else -- a NaN, a value too large to
//! prove, a sizer this does not know -- answers `None`, and the caller asks
//! Python.

use std::cmp::Ordering;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::core::decimals::{i128_to_f64, mul_i128, pow10_f64, round_half_away};

/// `10**28`: one past the largest coefficient `Decimal` keeps exact.
const DIGITS: i128 = 10_000_000_000_000_000_000_000_000_000;

/// `10**k` for `k` in `0..=38`, every power an `i128` holds.
const POWERS: [i128; 39] = {
    let mut powers = [1_i128; 39];
    let mut k = 1;
    while k < powers.len() {
        powers[k] = powers[k - 1] * 10;
        k += 1;
    }
    powers
};

fn pow10(n: u32) -> Option<i128> {
    POWERS.get(n as usize).copied()
}

/// `(a / d, a % d)` for a positive `d`: one 64-bit division where both fit,
/// as the `i128` division is a call.
#[inline]
fn div_rem(a: i128, d: i128) -> (i128, i128) {
    if let (Ok(x), Ok(y)) = (i64::try_from(a), i64::try_from(d)) {
        if y > 0 {
            return (i128::from(x / y), i128::from(x % y));
        }
    }
    (a / d, a % d)
}

/// `10**k` for `k` in `0..=22`, each exact in a float.
const EXACT: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// `|x| * 10**precision` rounded half to even on its exact binary value, or
/// `None` where that integer is not below `2**53` or would take more than a
/// `u128` to find. The digits `round(x, precision)` and
/// `f"{x:.{precision}f}"` both take, without spelling them.
fn scaled_half_even(x: f64, precision: u32) -> Option<u64> {
    scaled_half_even_clear(x, precision).map(|(units, _)| units)
}

/// [`scaled_half_even`], and whether every value within one float step of
/// `x` rounds to the same units: true where the tie lies further off than
/// that step, so `x`'s shortest repr -- within half a step -- rounds there
/// too.
fn scaled_half_even_clear(x: f64, precision: u32) -> Option<(u64, bool)> {
    if !x.is_finite() || precision as usize >= EXACT.len() {
        return None;
    }
    let bits = x.abs().to_bits();
    let (exponent, fraction) = ((bits >> 52) as i32, bits & ((1 << 52) - 1));
    // `|x| = mantissa * 2**-shift`, the mantissa below `2**53`.
    let (mantissa, shift) =
        if exponent == 0 { (fraction, 1074) } else { (fraction | 1 << 52, 1075 - exponent) };
    if shift <= 0 {
        // A whole number of `2**52` or more: no fraction to round.
        return None;
    }
    // Below `2**53 * 10**22 < 2**127`.
    let step = POWERS[precision as usize] as u128;
    let product = u128::from(mantissa) * step;
    let shift = shift as u32;
    // A float step of `x` is one unit of the mantissa, so `step` of these.
    let (units, clear) = if shift >= 128 {
        // Below a quarter, its steps far finer than another quarter.
        (0, true)
    } else {
        let whole = product >> shift;
        let rest = product & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let up = rest > half || (rest == half && whole & 1 == 1);
        (whole + u128::from(up), rest.abs_diff(half) > step)
    };
    (units < 1 << 53).then_some((units as u64, clear))
}

/// `round(x, precision)` on a finite float: the decimal nearest its exact
/// value, ties to even, then the float nearest that, sign kept.
pub(crate) fn round_to(x: f64, precision: u32) -> Option<f64> {
    if let Some(units) = scaled_half_even(x, precision) {
        // Both operands exact, so the one division rounds once.
        let value = units as f64 / EXACT[precision as usize];
        return Some(if x.is_sign_negative() { -value } else { value });
    }
    read_spelled(format_args!("{:.*}", precision as usize, x), |text| text.parse().ok())
}

/// `read(&format!(...))`, spelled on the stack: the text this module reads
/// back is short, and a replay spells some of it a few times an order.
fn read_spelled<T>(args: std::fmt::Arguments<'_>, read: impl FnOnce(&str) -> T) -> T {
    let mut spelled = Spelled { bytes: [0; 64], len: 0 };
    match std::fmt::Write::write_fmt(&mut spelled, args) {
        // Only whole `str`s are written, so the bytes are one too.
        Ok(()) => read(std::str::from_utf8(&spelled.bytes[..spelled.len]).unwrap_or_default()),
        Err(_) => read(&std::fmt::format(args)),
    }
}

/// A fixed buffer of text, which refuses what does not fit.
struct Spelled {
    bytes: [u8; 64],
    len: usize,
}

impl std::fmt::Write for Spelled {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        let end = self.len + text.len();
        let slot = self.bytes.get_mut(self.len..end).ok_or(std::fmt::Error)?;
        slot.copy_from_slice(text.as_bytes());
        self.len = end;
        Ok(())
    }
}

/// `f"{x:.{precision}f}"` for a float that is not a NaN.
pub(crate) fn fixed(x: f64, precision: usize) -> String {
    if let Some(units) = u32::try_from(precision).ok().and_then(|p| scaled_half_even(x, p)) {
        let digits = units.to_string();
        let mut text = String::with_capacity(digits.len() + precision + 3);
        if x.is_sign_negative() {
            text.push('-');
        }
        if precision == 0 {
            text.push_str(&digits);
        } else if digits.len() > precision {
            let (whole, fraction) = digits.split_at(digits.len() - precision);
            text.push_str(whole);
            text.push('.');
            text.push_str(fraction);
        } else {
            text.push_str("0.");
            text.extend(std::iter::repeat_n('0', precision - digits.len()));
            text.push_str(&digits);
        }
        return text;
    }
    format!("{:.*}", precision, x)
}

/// `c * 10**e`, exact.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dec {
    pub(crate) c: i128,
    pub(crate) e: i32,
}

#[derive(Clone, Copy)]
pub(crate) enum Rounding {
    Ceiling,
    HalfEven,
    /// `ROUND_HALF_UP`: a tie away from zero.
    HalfUp,
    /// `ROUND_HALF_DOWN`: a tie toward zero.
    HalfDown,
}

impl Dec {
    pub(crate) const ZERO: Dec = Dec { c: 0, e: 0 };

    /// The value, or `None` once its coefficient leaves `Decimal`'s digits.
    pub(crate) fn checked(c: i128, e: i32) -> Option<Dec> {
        (c.unsigned_abs() < DIGITS.unsigned_abs()).then_some(Dec { c, e })
    }

    /// `_dec`: a float through its shortest repr, which Rust's `{:e}` writes
    /// with the same digits Python's `repr` does.
    pub(crate) fn of(x: f64) -> Option<Dec> {
        if !x.is_finite() {
            return None;
        }
        Dec::shortest(x).or_else(|| read_spelled(format_args!("{x:e}"), Dec::parse))
    }

    /// `Dec::of` without spelling the float, wherever its digits number at
    /// most fifteen or so: the fewest decimal places `k` at which an integer
    /// `c` gives `c / 10**k == |x|`.
    ///
    /// Below `2**51` at scale `k`, `|x|`'s neighbours lie closer together
    /// than half a unit of that scale, so at most one such `c` exists, it is
    /// the integer nearest the scaled float, and the one division -- of two
    /// exact operands -- is the correctly rounded read of `c`e`-k`. The
    /// fewest places with an answer are the fewest digits, which is the
    /// shortest repr. `None` past that range, for the spelling to answer.
    ///
    /// An answer at `k` places is one at every `k' > k` still below `2**51`:
    /// `c * 10**(k' - k)` reads back as `|x|` and is the one such integer
    /// there. So only the most places below `2**51` are tried, and dropping
    /// the trailing zeros leaves the digits the fewest places give.
    fn shortest(x: f64) -> Option<Dec> {
        const LIMIT: f64 = (1_u64 << 51) as f64;
        let magnitude = x.abs();
        if magnitude == 0.0 {
            return Some(Dec::ZERO);
        }
        // `10**places` below `2**(50 - e)` keeps a float under `2**(e + 1)`
        // below `2**51`; the most places are that many or one more.
        let e = ((magnitude.to_bits() >> 52) as i64) - 1023;
        let mut places = (((50 - e).max(0) * 78_913) >> 18).min(EXACT.len() as i64 - 1) as usize;
        if places + 1 < EXACT.len() && magnitude * EXACT[places + 1] < LIMIT {
            places += 1;
        }
        while magnitude * EXACT[places] >= LIMIT {
            places = places.checked_sub(1)?;
        }
        let scale = EXACT[places];
        let units = round_half_away(magnitude * scale);
        if units == 0.0 || units / scale != magnitude {
            return None;
        }
        // Below `2**51`, so the digits come off in 64 bits, and they end in
        // at most fifteen zeros.
        let (mut c, mut e) = (units as u64, -(places as i32));
        for (power, zeros) in [(100_000_000, 8), (10_000, 4), (100, 2), (10, 1)] {
            if c % power == 0 {
                c /= power;
                e += zeros;
            }
        }
        let c = i128::from(c);
        Some(Dec { c: if x < 0.0 { -c } else { c }, e })
    }

    /// A decimal literal, as `Decimal(text)` reads it, trailing zeros dropped.
    fn parse(text: &str) -> Option<Dec> {
        let (mantissa, exponent) = match text.find(['e', 'E']) {
            Some(at) => (&text[..at], text[at + 1..].parse::<i32>().ok()?),
            None => (text, 0),
        };
        let (negative, mantissa) = match mantissa.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, mantissa.strip_prefix('+').unwrap_or(mantissa)),
        };
        let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        if whole.is_empty() && fraction.is_empty() {
            return None;
        }
        let mut c: i128 = 0;
        for digit in whole.bytes().chain(fraction.bytes()) {
            if !digit.is_ascii_digit() {
                return None;
            }
            c = c.checked_mul(10)?.checked_add(i128::from(digit - b'0'))?;
        }
        let mut e = exponent.checked_sub(i32::try_from(fraction.len()).ok()?)?;
        if c == 0 {
            return Some(Dec::ZERO);
        }
        while c % 10 == 0 {
            c /= 10;
            e += 1;
        }
        Dec::checked(if negative { -c } else { c }, e)
    }

    fn signum(self) -> i128 {
        self.c.signum()
    }

    /// The nearest float, as `float(Decimal)` rounds it.
    pub(crate) fn to_f64(self) -> f64 {
        // Both operands exact, so the one operation rounds once.
        if self.c.unsigned_abs() < (1_u128 << 53) && self.e.unsigned_abs() <= 22 {
            let c = self.c as i64 as f64;
            let scale = EXACT[self.e.unsigned_abs() as usize];
            return if self.e >= 0 { c * scale } else { c / scale };
        }
        read_spelled(format_args!("{}e{}", self.c, self.e), |text| text.parse().unwrap_or(f64::NAN))
    }

    /// The approximate value, for a search's first guess only.
    fn approx(self) -> f64 {
        let scale = match self.e {
            0..=22 => pow10_f64(self.e as u32),
            // `powi` takes the reciprocal of the positive power.
            -22..=-1 => 1.0 / pow10_f64(self.e.unsigned_abs()),
            _ => 10_f64.powi(self.e),
        };
        i128_to_f64(self.c) * scale
    }

    pub(crate) fn mul(self, other: Dec) -> Option<Dec> {
        Dec::checked(mul_i128(self.c, other.c)?, self.e.checked_add(other.e)?)
    }

    /// Both coefficients on the finer exponent.
    fn align(self, other: Dec) -> Option<(i128, i128, i32)> {
        if self.e == other.e {
            return Some((self.c, other.c, self.e));
        }
        let e = self.e.min(other.e);
        let a = mul_i128(self.c, pow10((self.e - e) as u32)?)?;
        let b = mul_i128(other.c, pow10((other.e - e) as u32)?)?;
        Some((a, b, e))
    }

    pub(crate) fn add(self, other: Dec) -> Option<Dec> {
        if other.c == 0 {
            return Some(self);
        }
        if self.c == 0 {
            return Some(other);
        }
        let (a, b, e) = self.align(other)?;
        Dec::checked(a.checked_add(b)?, e)
    }

    pub(crate) fn compare(self, other: Dec) -> Option<Ordering> {
        let (a, b) = (self.signum(), other.signum());
        if a != b || a == 0 {
            return Some(a.cmp(&b));
        }
        let (a, b, _) = self.align(other)?;
        Some(a.cmp(&b))
    }

    /// `quantize(Decimal(1).scaleb(e), rounding)`.
    fn quantize(self, e: i32, rounding: Rounding) -> Option<Dec> {
        if self.e >= e {
            return Dec::checked(mul_i128(self.c, pow10((self.e - e) as u32)?)?, e);
        }
        let shift = (self.e as i64 - e as i64).unsigned_abs();
        // A coefficient below `10**28` is under half of `10**38`'s step.
        let (q, r, half) = match u32::try_from(shift).ok().and_then(pow10) {
            Some(d) => {
                let (q, r) = div_rem(self.c, d);
                (q, r, (2 * r.abs()).cmp(&d))
            }
            None => (0, self.c, Ordering::Less),
        };
        let q = match rounding {
            Rounding::Ceiling if r > 0 => q + 1,
            Rounding::HalfEven
                if half == Ordering::Greater || (half == Ordering::Equal && q % 2 != 0) =>
            {
                q + self.signum()
            }
            Rounding::HalfUp if half != Ordering::Less => q + self.signum(),
            Rounding::HalfDown if half == Ordering::Greater => q + self.signum(),
            _ => q,
        };
        Dec::checked(q, e)
    }

    /// `self / other`, given only when the quotient terminates within
    /// `Decimal`'s digits, so its 28-digit division rounds nothing.
    fn div_exact(self, other: Dec) -> Option<Dec> {
        if other.c == 0 {
            return None;
        }
        let mut numerator = self.c;
        for shift in 0..=28 {
            let (quotient, rest) = div_rem(numerator, other.c);
            if rest == 0 {
                return Dec::checked(quotient, self.e - other.e - shift);
            }
            numerator = mul_i128(numerator, 10)?;
        }
        None
    }

    /// `floor(self / other)` for two positive values.
    pub(crate) fn floor_div(self, other: Dec) -> Option<i128> {
        if self.e >= other.e {
            let numerator = mul_i128(self.c, pow10((self.e - other.e) as u32)?)?;
            Some(div_rem(numerator, other.c).0)
        } else {
            match pow10((other.e - self.e) as u32).and_then(|d| mul_i128(other.c, d)) {
                Some(denominator) => Some(div_rem(self.c, denominator).0),
                // A denominator past `i128` exceeds every coefficient.
                None => Some(0),
            }
        }
    }
}

impl Dec {
    /// `self * other` as `Decimal` multiplies: exact where the product fits
    /// its 28 digits, else rounded half to even there.
    ///
    /// Two shortest reprs of seventeen digits each multiply to thirty-four,
    /// and Python's default context rounds that product before any later
    /// step reads it, so every product `TradeCost` forms is taken this way.
    /// `None` only once the exact product leaves `i128`'s 38 digits.
    pub(crate) fn mul28(self, other: Dec) -> Option<Dec> {
        let c = mul_i128(self.c, other.c)?;
        let e = self.e.checked_add(other.e)?;
        let magnitude = c.unsigned_abs();
        if magnitude < DIGITS.unsigned_abs() {
            return Some(Dec { c, e });
        }
        // The digits past the 28 kept: `10**(n - 1) <= magnitude < 10**n`.
        let n = POWERS.iter().take_while(|power| power.unsigned_abs() <= magnitude).count();
        let shift = n - 28;
        let (q, r) = div_rem(c, POWERS[shift]);
        let q = match (2 * r.abs()).cmp(&POWERS[shift]) {
            Ordering::Greater => q + c.signum(),
            Ordering::Equal if q % 2 != 0 => q + c.signum(),
            _ => q,
        };
        let e = e.checked_add(shift as i32)?;
        // A carry out of the 28th digit leaves `10**28`: one digit fewer.
        if q.unsigned_abs() == DIGITS.unsigned_abs() {
            return Dec::checked(q / 10, e.checked_add(1)?);
        }
        Dec::checked(q, e)
    }

    /// `self / other` as `Decimal` divides two positive values: exact where
    /// the quotient fits its 28 digits, else rounded half to even there.
    ///
    /// Long division a digit at a time, so a divisor of any size the digits
    /// allow never overflows: the remainder stays below it.
    pub(crate) fn div28(self, other: Dec) -> Option<Dec> {
        if self.c <= 0 || other.c <= 0 {
            return None;
        }
        let (mut q, mut r) = div_rem(self.c, other.c);
        let mut e = self.e.checked_sub(other.e)?;
        // One digit past the 28 kept, the rest of the quotient as `r`.
        while q < DIGITS && r != 0 {
            let (digit, rest) = div_rem(r.checked_mul(10)?, other.c);
            q = q * 10 + digit;
            r = rest;
            e = e.checked_sub(1)?;
        }
        if q < DIGITS {
            return Dec::checked(q, e);
        }
        let (mut kept, last) = (q / 10, q % 10);
        e = e.checked_add(1)?;
        if last > 5 || (last == 5 && (r != 0 || kept % 2 != 0)) {
            kept += 1;
        }
        if kept == DIGITS {
            kept /= 10;
            e = e.checked_add(1)?;
        }
        Dec::checked(kept, e)
    }
}

/// `round(x, increment_precision)` on Nautilus's fixed point at `precision`,
/// as `Instrument.make_price` and `make_qty` build a value: the units of
/// `10**-precision` it holds, `f64::round` (half away) taking the scaled
/// float as Nautilus's `f64_to_fixed` does. `None` past 64 bits.
pub(crate) fn fixed_units(x: f64, increment_precision: u32, precision: u32) -> Option<i64> {
    let rounded = round_to(x, increment_precision)?;
    let units = round_half_away(rounded * pow10_f64(precision));
    (units.abs() < 1e17).then_some(units as i64)
}

/// `as_double()` of a fixed-point value of `units` at `precision`.
pub(crate) fn units_as_double(units: i64, precision: u32) -> Option<f64> {
    let raw = mul_i128(i128::from(units), pow10(16_u32.checked_sub(precision)?)?)?;
    Some(i128_to_f64(raw) / 1e16)
}

/// `parity.models.money_as_double`: `Money(value, currency).as_double()`,
/// rounded to the minor unit half away from zero as `Money` rounds.
pub(crate) fn money_as_double(value: f64, precision: u32) -> Option<f64> {
    if precision > 16 || !value.is_finite() {
        return None;
    }
    // A finite value: `minor` is finite or infinite, never NaN.
    let minor = round_half_away(value * pow10_f64(precision));
    if minor.abs() >= 1e17 {
        return None;
    }
    units_as_double(minor as i64, precision)
}

/// `TradeCost` with its `CommissionSchedule`.
#[derive(Clone)]
pub(crate) struct Cost {
    lot: Dec,
    /// `-cash_precision`: the exponent of one cent.
    cent: i32,
    taker_fee: Dec,
    minimum: Dec,
    per_share: Dec,
    max_pct: Dec,
    /// The most lots one order holds (the venue's maximum quantity, floored
    /// onto the lot grid); none where the venue names no maximum.
    most_lots: Option<i128>,
}

impl Cost {
    /// `_cash`.
    pub(crate) fn cash(&self, cash: f64) -> Option<Dec> {
        // Clear of a tie, the shortest repr rounds where the float does.
        if let Some((units, true)) =
            u32::try_from(-self.cent).ok().and_then(|places| scaled_half_even_clear(cash, places))
        {
            let c = i128::from(units);
            return Dec::checked(if cash.is_sign_negative() { -c } else { c }, self.cent);
        }
        Dec::of(cash)?.quantize(self.cent, Rounding::HalfEven)
    }

    /// `_up`.
    fn up(&self, amount: Dec) -> Option<Dec> {
        amount.quantize(self.cent, Rounding::Ceiling)
    }

    /// `CommissionSchedule.commission_for`, each product rounded where its
    /// `Decimal` one is ([`Dec::mul28`]); `max` and `min` round nothing.
    fn commission(&self, quantity: Dec, price: Dec) -> Option<Dec> {
        // `abs` rounds too, but nothing past 28 digits reaches it.
        let units = Dec::checked(quantity.c.abs(), quantity.e)?;
        let notional = units.mul28(price)?;
        let mut fee = if self.per_share.c > 0 {
            units.mul28(self.per_share)?
        } else {
            notional.mul28(self.taker_fee)?
        };
        if self.minimum.c > 0 && self.minimum.compare(fee)? == Ordering::Greater {
            fee = self.minimum;
        }
        if self.max_pct.c > 0 {
            let cap = notional.mul28(self.max_pct)?;
            if cap.compare(fee)? == Ordering::Less {
                fee = cap;
            }
        }
        Some(fee)
    }

    /// `fee`: the commission an order of `quantity` at `price` pays.
    pub(crate) fn fee(&self, quantity: Dec, price: Dec) -> Option<Dec> {
        if quantity.c <= 0 {
            return Some(Dec::ZERO);
        }
        self.up(self.commission(quantity, price)?)
    }

    /// `buy_cost`.
    pub(crate) fn buy_cost(&self, quantity: Dec, price: Dec) -> Option<Dec> {
        if quantity.c <= 0 {
            return Some(Dec::ZERO);
        }
        let notional = self.up(quantity.mul28(price)?)?;
        notional.add(self.up(self.commission(quantity, price)?)?)
    }

    /// `can_afford`.
    pub(crate) fn can_afford(&self, cash: f64, quantity: Dec, price: Dec) -> Option<bool> {
        let cost = self.buy_cost(quantity, price)?;
        Some(cost.compare(self.cash(cash)?)? != Ordering::Greater)
    }

    fn lots(&self, count: i128) -> Option<Dec> {
        Dec::checked(mul_i128(count, self.lot.c)?, self.lot.e)
    }

    /// `affordable_quantity`: the most whole lots `cash` buys at `price`.
    ///
    /// Cost never falls as lots rise, so the answer is the one lot count
    /// that is affordable with the next one not, whichever probes find it;
    /// `TradeCost` interpolates and bisects, this brackets from a guess. Its
    /// probes are at most `floor(cash / (price * lot)) + 1` lots, and the
    /// cost there fitting `Decimal`'s digits means every probe's does.
    ///
    /// Never more than the venue takes in one order (`most_lots`): cash
    /// that would buy more buys that many, where an order for more would be
    /// refused whole.
    fn affordable_quantity(&self, cash: f64, price: f64) -> Option<Dec> {
        self.affordable_quantity_at(cash, Dec::of(price)?)
    }

    /// [`Cost::affordable_quantity`] at a price already a decimal, as a
    /// `Price.as_decimal()` hands `TradeCost` one.
    pub(crate) fn affordable_quantity_at(&self, cash: f64, p: Dec) -> Option<Dec> {
        let c = self.cash(cash)?;
        if c.c <= 0 || p.c <= 0 {
            return Some(Dec::ZERO);
        }
        let most = c.floor_div(p.mul(self.lot)?)?;
        if most >= 100_000_000_000_000_000_000 {
            return None;
        }
        self.buy_cost(self.lots(most + 1)?, p)?;
        let most = match self.most_lots {
            Some(top) if top < most => top.max(0),
            _ => most,
        };
        if most == 0 {
            return Some(Dec::ZERO);
        }
        let affordable = |count: i128| -> Option<bool> {
            let cost = self.buy_cost(self.lots(count)?, p)?;
            Some(cost.compare(c)? != Ordering::Greater)
        };
        let cost_most = self.buy_cost(self.lots(most)?, p)?;
        if cost_most.compare(c)? != Ordering::Greater {
            return self.lots(most);
        }
        // The last affordable count is below `most`; guess it from the
        // average cost of a lot there, then bracket it.
        let guess = (i128_to_f64(most) * (c.approx() / cost_most.approx())).floor();
        let guess = if guess.is_finite() { (guess as i128).clamp(0, most - 1) } else { 0 };
        let (mut lo, mut hi) = (0, most);
        if affordable(guess)? {
            lo = guess;
            let mut step = 1;
            while lo + step < hi {
                if affordable(lo + step)? {
                    lo += step;
                    step *= 2;
                } else {
                    hi = lo + step;
                    break;
                }
            }
        } else {
            hi = guess;
            let mut step = 1;
            while hi - step > 0 {
                if affordable(hi - step)? {
                    lo = hi - step;
                    break;
                }
                hi -= step;
                step *= 2;
            }
        }
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if affordable(mid)? {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        self.lots(lo)
    }
}

/// `snapped_order_price`: a marketable limit on Nautilus's price grid.
#[derive(Clone)]
pub(crate) struct Grid {
    /// `fallback_buffer_for_venue`.
    buffer: f64,
    /// `venue_tick_tiers`: ascending `(below, tick)`, `None` on top.
    tiers: Vec<(Option<Dec>, Dec)>,
    /// The instrument's price increment.
    increment: Dec,
    /// `_increment_precision(price_increment)`.
    increment_precision: usize,
    price_precision: i32,
}

impl Grid {
    /// `Instrument.make_price(x)`'s units of `10**-price_precision`.
    pub(crate) fn price_units(&self, x: f64) -> Option<i64> {
        fixed_units(
            x,
            u32::try_from(self.increment_precision).ok()?,
            u32::try_from(self.price_precision).ok()?,
        )
    }

    pub(crate) fn price_precision(&self) -> Option<u32> {
        u32::try_from(self.price_precision).ok()
    }
}

impl Grid {
    /// `order_price_step`: the step between valid prices at `price`, or just
    /// under it with `below`; never finer than the increment.
    fn step(&self, price: Dec, below: bool) -> Option<Dec> {
        let Some(&(_, mut tick)) = self.tiers.last() else {
            return Some(self.increment);
        };
        for (bound, step) in &self.tiers {
            let inside = match bound {
                None => true,
                Some(bound) => match price.compare(*bound)? {
                    Ordering::Less => true,
                    Ordering::Equal => below,
                    Ordering::Greater => false,
                },
            };
            if inside {
                tick = *step;
                break;
            }
        }
        Some(match tick.compare(self.increment)? {
            Ordering::Less => self.increment,
            _ => tick,
        })
    }

    /// `order_price_through`: the valid price one step through `reference`,
    /// `Some(None)` for a sell with none below it.
    fn through(&self, reference: f64, buy: bool) -> Option<Option<f64>> {
        let at = Dec::of(reference)?;
        let step = self.step(at, !buy)?;
        let mut steps = at.floor_div(step)?;
        if buy {
            steps += 1;
        } else if Dec::checked(steps, 0)?.mul(step)?.compare(at)? == Ordering::Equal {
            steps -= 1;
        }
        if steps <= 0 {
            return Some(None);
        }
        Some(Some(Dec::checked(steps, 0)?.mul(step)?.to_f64()))
    }

    /// `snapped_order_price`: `marketable_limit_price` priced from a mark,
    /// then `Instrument.make_price`.
    pub(crate) fn snap(&self, reference: f64, buy: bool) -> Option<f64> {
        // `marketable_limit_price` prices nothing at or below zero; such a
        // reference, and one too large for a `Price`, are Python's to answer.
        if !(reference > 0.0 && reference < 1e12) {
            return None;
        }
        let signed = if buy { self.buffer } else { -self.buffer };
        let mut price = reference * (1.0 + signed);
        if !self.tiers.is_empty() {
            // `nearest_order_price`: the nearest step of the tier, a tie
            // going the aggressive way.
            let at = Dec::of(price)?;
            let step = self.step(at, false)?;
            let rounding = if buy { Rounding::HalfUp } else { Rounding::HalfDown };
            let steps = at.div_exact(step)?.quantize(0, rounding)?;
            price = steps.mul(step)?.to_f64();
        }
        // `round(price, increment_precision)`: Rust's fixed formatting rounds
        // the float's exact value half to even, as Python's `round` does.
        let mut rounded = round_to(price, u32::try_from(self.increment_precision).ok()?)?;
        // Never short of one valid step through the reference.
        if let Some(through) = self.through(reference, buy)? {
            if if buy { rounded < through } else { rounded > through } {
                rounded = through;
            }
        }
        // `float(Price(rounded, price_precision))`: Nautilus scales by the
        // precision in floats, rounds half away from zero and keeps the
        // fixed-point raw, which `float` divides back out.
        let scale = match u32::try_from(self.price_precision) {
            Ok(precision) => pow10_f64(precision),
            Err(_) => 10_f64.powi(self.price_precision),
        };
        let units = round_half_away(rounded * scale);
        if !(units.abs() < 1e17) {
            return None;
        }
        // Below `1e17`, so the 64-bit conversion is exact.
        let raw = mul_i128(i128::from(units as i64), pow10(16 - self.price_precision as u32)?)?;
        Some(i128_to_f64(raw) / 1e16)
    }
}

/// The run's sizer.
enum Sizer {
    /// `FixedQuantitySizer`: its quantity on the lot grid, as a float and as
    /// the decimal `can_fund` costs.
    Fixed { units: f64, lots: Dec },
    /// `EquityPercentSizer`.
    Equity { percent: f64 },
    /// `FixedBudgetSizer`.
    Budget { budget: f64, percent: f64 },
}

/// A run's money rules: its sizer, cost model and price grid.
///
/// Every method answers as the caller's function of the same name would,
/// or `None` where only that function can.
#[pyclass(name = "MoneyModel", module = "raptorbt")]
pub struct PyMoneyModel {
    sizer: Sizer,
    cost: Cost,
    grid: Grid,
    /// `limit_entries`: an entry is sized at its marketable limit, else at
    /// the last close times `market_markup`.
    limit_entries: bool,
    market_markup: f64,
}

impl PyMoneyModel {
    /// `entry_order_price`.
    fn entry_price(&self, reference: f64, last_close: f64) -> Option<f64> {
        if self.limit_entries {
            return self.grid.snap(reference, true);
        }
        let price = last_close * self.market_markup;
        price.is_finite().then_some(price)
    }

    /// `SpendingSizer.spend`; `None` for a sizer that spends no share.
    fn spend(&self, cash: f64) -> Option<f64> {
        match self.sizer {
            Sizer::Fixed { .. } => None,
            Sizer::Equity { percent } => Some(cash * (percent / 100.0)),
            Sizer::Budget { budget, percent } => {
                let share = budget * (percent / 100.0);
                Some(if cash < share { cash } else { share })
            }
        }
    }

    pub(crate) fn cost(&self) -> &Cost {
        &self.cost
    }

    pub(crate) fn grid(&self) -> &Grid {
        &self.grid
    }

    pub(crate) fn sized(&self, cash: f64, close: f64, reference: f64) -> Option<f64> {
        if !cash.is_finite() {
            return None;
        }
        let price = self.entry_price(reference, close)?;
        if let Sizer::Fixed { units, .. } = self.sizer {
            return Some(units);
        }
        if price <= 0.0 {
            return Some(0.0);
        }
        Some(self.cost.affordable_quantity(self.spend(cash)?, price)?.to_f64())
    }

    pub(crate) fn snap(&self, reference: f64, buy: bool) -> Option<f64> {
        self.grid.snap(reference, buy)
    }

    pub(crate) fn affordable(&self, cash: f64, units: f64, price: f64) -> Option<bool> {
        self.cost.can_afford(cash, Dec::of(units)?, Dec::of(price)?)
    }

    pub(crate) fn exhausted(&self, cash: f64, price: f64) -> Option<bool> {
        if !cash.is_finite() {
            return None;
        }
        if !(0.0 < price && price < f64::INFINITY) || cash <= 0.0 {
            return Some(false);
        }
        let entry = self.entry_price(price, price)?;
        let funded = match self.sizer {
            Sizer::Fixed { lots, .. } => {
                entry > 0.0 && lots.c > 0 && self.cost.can_afford(cash, lots, Dec::of(entry)?)?
            }
            _ => {
                entry > 0.0
                    && self.cost.can_afford(self.spend(cash)?, self.cost.lot, Dec::of(entry)?)?
            }
        };
        Some(!funded)
    }
}

fn decimal(name: &str, text: &str) -> PyResult<Dec> {
    Dec::parse(text).ok_or_else(|| PyValueError::new_err(format!("{name}: not a decimal: {text}")))
}

#[pymethods]
impl PyMoneyModel {
    /// `sizer` is `"fixed_quantity"` (with `quantity`, already on the lot
    /// grid), `"equity_percent"` (with `percent`) or `"fixed_budget"` (with
    /// `budget` and `percent`). Decimals arrive as their `str`.
    #[new]
    #[pyo3(signature = (
        *, sizer, percent, budget, quantity, lot, cash_precision, taker_fee, minimum,
        per_share, max_pct, limit_entries, market_markup, buffer, tiers, increment,
        increment_precision, price_precision, max_quantity=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        sizer: &str,
        percent: f64,
        budget: f64,
        quantity: &str,
        lot: &str,
        cash_precision: i32,
        taker_fee: &str,
        minimum: &str,
        per_share: &str,
        max_pct: &str,
        limit_entries: bool,
        market_markup: f64,
        buffer: f64,
        tiers: Vec<(Option<String>, String)>,
        increment: &str,
        increment_precision: usize,
        price_precision: i32,
        max_quantity: Option<&str>,
    ) -> PyResult<Self> {
        let lots = decimal("quantity", quantity)?;
        let sizer = match sizer {
            "fixed_quantity" => Sizer::Fixed { units: lots.to_f64(), lots },
            "equity_percent" => Sizer::Equity { percent },
            "fixed_budget" => Sizer::Budget { budget, percent },
            other => return Err(PyValueError::new_err(format!("unknown sizer {other:?}"))),
        };
        let lot = decimal("lot", lot)?;
        if lot.c <= 0 {
            return Err(PyValueError::new_err("lot must be positive"));
        }
        if !(0..=16).contains(&price_precision) || increment_precision > 16 {
            return Err(PyValueError::new_err("price precision must be within 0..=16"));
        }
        let tiers = tiers
            .iter()
            .map(|(below, tick)| {
                let below = below.as_deref().map(|text| decimal("tier", text)).transpose()?;
                let tick = decimal("tick", tick)?;
                if tick.c <= 0 {
                    return Err(PyValueError::new_err("tick must be positive"));
                }
                Ok((below, tick))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let increment = decimal("increment", increment)?;
        if increment.c <= 0 {
            return Err(PyValueError::new_err("increment must be positive"));
        }
        let most_lots = match max_quantity {
            None => None,
            Some(text) => {
                let most = decimal("max_quantity", text)?;
                if most.c <= 0 {
                    return Err(PyValueError::new_err("max_quantity must be positive"));
                }
                Some(most.floor_div(lot).ok_or_else(|| {
                    PyValueError::new_err("max_quantity is out of range for the lot")
                })?)
            }
        };
        Ok(Self {
            sizer,
            cost: Cost {
                lot,
                cent: -cash_precision,
                taker_fee: decimal("taker_fee", taker_fee)?,
                minimum: decimal("minimum", minimum)?,
                per_share: decimal("per_share", per_share)?,
                max_pct: decimal("max_pct", max_pct)?,
                most_lots,
            },
            grid: Grid { buffer, tiers, increment, increment_precision, price_precision },
            limit_entries,
            market_markup,
        })
    }

    /// `sized(cash, close, reference)`, or `None`.
    #[pyo3(name = "sized")]
    fn py_sized(&self, cash: f64, close: f64, reference: f64) -> Option<f64> {
        self.sized(cash, close, reference)
    }

    /// `snapped(reference, buy=buy)`, or `None`.
    #[pyo3(name = "snap")]
    fn py_snap(&self, reference: f64, buy: bool) -> Option<f64> {
        self.snap(reference, buy)
    }

    /// `entry_cost.can_afford(cash, units, price)`, or `None`.
    #[pyo3(name = "affordable")]
    fn py_affordable(&self, cash: f64, units: f64, price: f64) -> Option<bool> {
        self.affordable(cash, units, price)
    }

    /// `cash_is_exhausted(None, price, cash)`, or `None`.
    #[pyo3(name = "exhausted")]
    fn py_exhausted(&self, cash: f64, price: f64) -> Option<bool> {
        self.exhausted(cash, price)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dec(text: &str) -> Dec {
        Dec::parse(text).unwrap()
    }

    fn same(a: Dec, b: &str) -> bool {
        a.compare(dec(b)) == Some(Ordering::Equal)
    }

    /// Floats a run meets -- prices, lots, cash -- and every awkward kind:
    /// ties, subnormals, the largest and smallest, both zeros.
    fn awkward_floats() -> Vec<f64> {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut values = vec![
            0.0,
            -0.0,
            0.5,
            1.5,
            2.5,
            0.125,
            0.375,
            2.675,
            1e-5,
            1e-8,
            0.1,
            0.3,
            92767.66,
            -320.315,
            1e15,
            1e16,
            9007199254740991.0,
            4503599627370496.5,
            1e22,
            1e23,
            f64::MIN_POSITIVE,
            5e-324,
            f64::MAX,
            0.999_999_999_999_999_9,
            123456.789e-3,
        ];
        for _ in 0..200_000 {
            let draw = next();
            let value = match draw % 4 {
                // A decimal of up to sixteen digits at some scale.
                0 => {
                    (next() % 10_u64.pow(1 + (draw >> 8) as u32 % 16)) as f64
                        / 10_f64.powi((draw >> 16) as i32 % 18)
                }
                // A tie at some precision.
                1 => ((next() % 1_000_000) as f64 + 0.5) / 10_f64.powi((draw >> 16) as i32 % 6),
                // Any finite float.
                2 => f64::from_bits(next()),
                // A float near a typical price, lot or balance.
                _ => f64::from_bits(0x3e00_0000_0000_0000 + next() % 0x0600_0000_0000_0000),
            };
            if value.is_finite() {
                values.push(if draw & 1 << 40 != 0 { -value } else { value });
            }
        }
        values
    }

    /// `Dec::shortest` as it tried every number of places from none up.
    fn shortest_by_places(x: f64) -> Option<Dec> {
        const LIMIT: f64 = (1_u64 << 51) as f64;
        let magnitude = x.abs();
        if magnitude == 0.0 {
            return Some(Dec::ZERO);
        }
        for (places, scale) in EXACT.iter().enumerate() {
            let scaled = magnitude * scale;
            if scaled >= LIMIT {
                return None;
            }
            let units = round_half_away(scaled);
            if units != 0.0 && units / scale == magnitude {
                let (mut c, mut e) = (units as u64, -(places as i32));
                while c % 10 == 0 {
                    c /= 10;
                    e += 1;
                }
                let c = i128::from(c);
                return Some(Dec { c: if x < 0.0 { -c } else { c }, e });
            }
        }
        None
    }

    #[test]
    fn the_most_places_answer_as_the_fewest_do() {
        let mut values = awkward_floats();
        // Whole numbers and short decimals at every magnitude, where the
        // zeros to drop run longest.
        for digits in [1_u64, 7, 25, 100, 123_456, 1_000_000, 999_999_999_999_999] {
            for places in 0..24 {
                values.push(digits as f64 / 10_f64.powi(places));
                values.push(digits as f64 * 10_f64.powi(places));
            }
        }
        values.extend([2_f64.powi(51), 2_f64.powi(51) - 1.0, 2_f64.powi(51) - 0.5, 1e-22, 4e-23]);
        for x in values {
            let (fast, slow) = (Dec::shortest(x), shortest_by_places(x));
            assert_eq!(fast.map(|d| (d.c, d.e)), slow.map(|d| (d.c, d.e)), "{x:e}");
        }
    }

    #[test]
    fn the_shortest_digits_are_the_spelled_ones() {
        for x in awkward_floats() {
            let spelled = Dec::parse(&format!("{x:e}")).unwrap();
            if let Some(fast) = Dec::shortest(x) {
                assert_eq!((fast.c, fast.e), (spelled.c, spelled.e), "{x:e}");
            }
        }
        // The fast path answers what a run meets.
        assert!(Dec::shortest(92767.66).is_some() && Dec::shortest(1e-8).is_some());
    }

    #[test]
    fn rounding_and_fixed_digits_match_their_spelling() {
        for x in awkward_floats() {
            for precision in [0, 1, 2, 3, 5, 8, 10, 16, 22, 23] {
                let want: f64 = format!("{:.*}", precision as usize, x).parse().unwrap();
                let got = round_to(x, precision).unwrap();
                assert_eq!(got.to_bits(), want.to_bits(), "round({x:e}, {precision})");
                assert_eq!(fixed(x, precision as usize), format!("{:.*}", precision as usize, x));
            }
        }
        // The fast path answers what a run meets.
        assert!(scaled_half_even(92767.66, 2).is_some() && scaled_half_even(0.00123, 8).is_some());
        assert_eq!(fixed(-0.0, 2), "-0.00");
        assert_eq!(fixed(2.5, 0), "2");
        assert_eq!(fixed(0.000123, 3), "0.000");
    }

    #[test]
    fn reads_floats_through_their_shortest_repr() {
        assert!(same(Dec::of(92767.66).unwrap(), "92767.66"));
        assert!(same(Dec::of(0.1).unwrap(), "0.1"));
        assert!(same(Dec::of(1e-5).unwrap(), "0.00001"));
        assert!(same(Dec::of(100.0).unwrap(), "100"));
        assert!(Dec::of(f64::NAN).is_none());
    }

    #[test]
    fn quantizes_as_decimal_does() {
        assert!(same(dec("1.005").quantize(-2, Rounding::HalfEven).unwrap(), "1.00"));
        assert!(same(dec("1.015").quantize(-2, Rounding::HalfEven).unwrap(), "1.02"));
        assert!(same(dec("1.001").quantize(-2, Rounding::Ceiling).unwrap(), "1.01"));
        assert!(same(dec("-1.001").quantize(-2, Rounding::Ceiling).unwrap(), "-1.00"));
        assert!(same(dec("7").quantize(-2, Rounding::Ceiling).unwrap(), "7"));
        // ROUND_HALF_UP / ROUND_HALF_DOWN: a tie away from / toward zero.
        assert!(same(dec("1.005").quantize(-2, Rounding::HalfUp).unwrap(), "1.01"));
        assert!(same(dec("-1.005").quantize(-2, Rounding::HalfUp).unwrap(), "-1.01"));
        assert!(same(dec("1.005").quantize(-2, Rounding::HalfDown).unwrap(), "1.00"));
        assert!(same(dec("-1.005").quantize(-2, Rounding::HalfDown).unwrap(), "-1.00"));
        assert!(same(dec("1.0051").quantize(-2, Rounding::HalfDown).unwrap(), "1.01"));
        assert!(same(dec("1.0049").quantize(-2, Rounding::HalfUp).unwrap(), "1.00"));
    }

    #[test]
    fn declines_past_twenty_eight_digits() {
        // 9999999999999 squared has 26 digits; 99999999999999 times
        // 999999999999999 has 29.
        assert!(dec("9999999999999").mul(dec("9999999999999")).is_some());
        assert!(dec("99999999999999").mul(dec("999999999999999")).is_none());
    }

    #[test]
    fn multiplies_as_decimal_rounds() {
        // Each answer is `Decimal(a) * Decimal(b)` in the default context.
        for (a, b, product) in [
            // A replay's fee estimate: a quantity times a 17-digit mark.
            ("1.087108057343795", "34478.729999999996", "37482.10518998122063191777062"),
            ("1.7850333321031475", "40367.369999999995", "72057.10097934062437190833948"),
            ("99999999999999.99", "99999999999999.99", "9999999999999998000000000000"),
            ("9999999999999999", "99999999999995", "9.999999999999499000000000000E+29"),
            // Ties to even, either way and either sign.
            ("1999999999999999999999999999", "25", "4.999999999999999999999999998E+28"),
            ("1999999999999999999999999997", "25", "4.999999999999999999999999992E+28"),
            ("-1999999999999999999999999999", "25", "-4.999999999999999999999999998E+28"),
            // The carry out of the 28th digit.
            ("8333333333333333333333333333", "12", "1.000000000000000000000000000E+29"),
            ("-1.5", "3", "-4.5"),
            ("0.35", "0.001", "0.00035"),
        ] {
            let got = dec(a).mul28(dec(b)).unwrap();
            assert!(same(got, product), "{a} * {b}: {got:?}");
            assert!(got.c.unsigned_abs() < DIGITS.unsigned_abs());
        }
        // Past `i128`, no answer.
        let big = dec("9999999999999999999999999999");
        assert!(big.mul28(big).is_none());
    }

    fn us_cost() -> Cost {
        Cost {
            lot: dec("1"),
            cent: -2,
            taker_fee: dec("0"),
            minimum: dec("1.00"),
            per_share: dec("0.005"),
            max_pct: dec("0.01"),
            most_lots: None,
        }
    }

    #[test]
    fn cash_rounds_as_its_shortest_repr_does() {
        for x in awkward_floats() {
            for places in [0, 2, 3, 8, 22, 23] {
                let cost = Cost { cent: -places, ..us_cost() };
                let want = Dec::of(x).and_then(|d| d.quantize(-places, Rounding::HalfEven));
                let got = cost.cash(x);
                assert_eq!(got.map(|d| (d.c, d.e)), want.map(|d| (d.c, d.e)), "{x:e} at {places}");
            }
        }
        // The fast path answers what a run meets, and leaves a tie alone.
        assert!(matches!(scaled_half_even_clear(98_765.432_109_876_54, 2), Some((_, true))));
        assert!(matches!(scaled_half_even_clear(1.005, 2), Some((_, false))));
    }

    #[test]
    fn affordable_quantity_is_the_last_affordable_lot() {
        let cost = us_cost();
        for (cash, price) in [(10_000.0, 187.43), (1_000_000.0, 3.21), (5.0, 2.0), (1.0, 2.0)] {
            let units = cost.affordable_quantity(cash, price).unwrap();
            let p = Dec::of(price).unwrap();
            let c = cost.cash(cash).unwrap();
            let fits =
                |u: Dec| cost.buy_cost(u, p).unwrap().compare(c).unwrap() != Ordering::Greater;
            assert!(units.c == 0 || fits(units));
            let next = units.add(cost.lot).unwrap();
            assert!(!fits(next), "{cash} at {price}");
        }
    }

    #[test]
    fn affordable_quantity_is_at_most_the_venues_largest_order() {
        // Cash that buys more than one order holds buys the largest order.
        let capped = Cost { most_lots: Some(900), ..us_cost() };
        let free = us_cost();
        for (cash, price) in [(1_000_000.0, 3.21), (10_000.0, 187.43), (5.0, 2.0)] {
            let all = free.affordable_quantity(cash, price).unwrap();
            let got = capped.affordable_quantity(cash, price).unwrap();
            let top = dec("900");
            let want = if all.compare(top).unwrap() == Ordering::Greater { top } else { all };
            assert_eq!(got.compare(want).unwrap(), Ordering::Equal, "{cash} at {price}");
        }
        // On a lot grid the maximum is floored onto it; under a lot, nothing.
        let lots = Cost { lot: dec("0.1"), most_lots: Some(25), ..us_cost() };
        let got = lots.affordable_quantity(1_000_000.0, 3.21).unwrap();
        assert_eq!(got.compare(dec("2.5")).unwrap(), Ordering::Equal);
        let none = Cost { most_lots: Some(0), ..us_cost() };
        assert_eq!(none.affordable_quantity(1_000_000.0, 3.21).unwrap().c, 0);
    }

    #[test]
    fn snaps_onto_the_price_grid() {
        let grid = Grid {
            buffer: 0.002,
            tiers: Vec::new(),
            increment: dec("0.01"),
            increment_precision: 2,
            price_precision: 2,
        };
        // 92582.5 * 1.002 is 92767.665: rounded first, it lands on .66.
        assert_eq!(grid.snap(92582.5, true), Some(92767.66));
        let asx = asx_grid();
        // The nearest step of the tier, and the reference's own step through.
        assert_eq!(asx.snap(1.234, true), Some(1.235));
        assert_eq!(asx.snap(1.234, false), Some(1.23));
        assert_eq!(asx.snap(64.19, true), Some(64.25));
        assert_eq!(asx.snap(64.19, false), Some(64.13));
    }

    fn asx_grid() -> Grid {
        Grid {
            buffer: 0.001,
            tiers: vec![
                (Some(dec("0.10")), dec("0.001")),
                (Some(dec("2.00")), dec("0.005")),
                (None, dec("0.01")),
            ],
            increment: dec("0.001"),
            increment_precision: 3,
            price_precision: 3,
        }
    }

    #[test]
    fn never_prices_short_of_a_step_through_the_reference() {
        let asx = asx_grid();
        // 0.1998 and 0.2002 are nearest 0.200 itself: the touch, not through it.
        assert_eq!(asx.snap(0.20, false), Some(0.195));
        assert_eq!(asx.snap(0.20, true), Some(0.205));
        // A tier boundary: $2.00 opens the cent tier, $1.995 closes the one below.
        assert_eq!(asx.snap(2.00, false), Some(1.995));
        assert_eq!(asx.snap(1.995, true), Some(2.00));
        assert_eq!(asx.snap(0.10, false), Some(0.099));
        assert_eq!(asx.snap(4.79, false), Some(4.78));
        // Nothing lies below the lowest step: the nearest price stands.
        assert_eq!(asx.snap(0.001, false), Some(0.001));
        let cents = Grid {
            buffer: 0.001,
            tiers: Vec::new(),
            increment: dec("0.01"),
            increment_precision: 2,
            price_precision: 2,
        };
        assert_eq!(cents.snap(0.62, false), Some(0.61));
        assert_eq!(cents.snap(150.0, false), Some(149.85));
    }
}
