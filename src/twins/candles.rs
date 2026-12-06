//! Twin of the engine's `CandlestickPatterns` (`candlestick.py`): TA-Lib's
//! own `CDL*` functions, called on each bar's window exactly as the
//! indicator calls them through `talib.stream`, in the TA-Lib binary the
//! process has loaded.
//!
//! The indicator runs each named pattern's single-value form over its newest
//! `max lookback + 1` bars, so a pattern's reading is TA-Lib's code over that
//! window. A transcription of that code would also have to match how TA-Lib's
//! C compiler fused multiply-adds -- on arm64 it fuses in 21 of the 61
//! patterns -- so the twin calls the binary the indicator calls instead: the
//! same instructions on the same window, with no Python call per pattern per
//! bar. Where no TA-Lib, or a version other than 0.6.4 (whose signatures are
//! written here), is loaded, the twin declines and the engine walks the
//! indicator.

use super::nautilus::boxed;
use super::{Bar, Declined, Params, Step, Twin};

/// TA-Lib 0.6.4's patterns, by name without the `CDL` prefix, and the
/// penetration each that takes one is given by default (`talib.stream`'s).
const PATTERNS: &[(&str, Option<f64>)] = &[
    ("2CROWS", None),
    ("3BLACKCROWS", None),
    ("3INSIDE", None),
    ("3LINESTRIKE", None),
    ("3OUTSIDE", None),
    ("3STARSINSOUTH", None),
    ("3WHITESOLDIERS", None),
    ("ABANDONEDBABY", Some(0.3)),
    ("ADVANCEBLOCK", None),
    ("BELTHOLD", None),
    ("BREAKAWAY", None),
    ("CLOSINGMARUBOZU", None),
    ("CONCEALBABYSWALL", None),
    ("COUNTERATTACK", None),
    ("DARKCLOUDCOVER", Some(0.5)),
    ("DOJI", None),
    ("DOJISTAR", None),
    ("DRAGONFLYDOJI", None),
    ("ENGULFING", None),
    ("EVENINGDOJISTAR", Some(0.3)),
    ("EVENINGSTAR", Some(0.3)),
    ("GAPSIDESIDEWHITE", None),
    ("GRAVESTONEDOJI", None),
    ("HAMMER", None),
    ("HANGINGMAN", None),
    ("HARAMI", None),
    ("HARAMICROSS", None),
    ("HIGHWAVE", None),
    ("HIKKAKE", None),
    ("HIKKAKEMOD", None),
    ("HOMINGPIGEON", None),
    ("IDENTICAL3CROWS", None),
    ("INNECK", None),
    ("INVERTEDHAMMER", None),
    ("KICKING", None),
    ("KICKINGBYLENGTH", None),
    ("LADDERBOTTOM", None),
    ("LONGLEGGEDDOJI", None),
    ("LONGLINE", None),
    ("MARUBOZU", None),
    ("MATCHINGLOW", None),
    ("MATHOLD", Some(0.5)),
    ("MORNINGDOJISTAR", Some(0.3)),
    ("MORNINGSTAR", Some(0.3)),
    ("ONNECK", None),
    ("PIERCING", None),
    ("RICKSHAWMAN", None),
    ("RISEFALL3METHODS", None),
    ("SEPARATINGLINES", None),
    ("SHOOTINGSTAR", None),
    ("SHORTLINE", None),
    ("SPINNINGTOP", None),
    ("STALLEDPATTERN", None),
    ("STICKSANDWICH", None),
    ("TAKURI", None),
    ("TASUKIGAP", None),
    ("THRUSTING", None),
    ("TRISTAR", None),
    ("UNIQUE3RIVER", None),
    ("UPSIDEGAP2CROWS", None),
    ("XSIDEGAP3METHODS", None),
];

/// `canonical_patterns`: the comma-separated names stripped, upper-cased,
/// without an optional `CDL` prefix, de-duplicated and sorted; `None` for an
/// empty list or a name TA-Lib has no pattern for, which the indicator
/// refuses.
fn canonical(patterns: &str) -> Option<Vec<(&'static str, Option<f64>)>> {
    let mut names: Vec<String> = patterns
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| {
            let upper = part.to_uppercase();
            upper.strip_prefix("CDL").map(str::to_string).unwrap_or(upper)
        })
        .collect();
    names.sort();
    names.dedup();
    if names.is_empty() {
        return None;
    }
    names.iter().map(|name| PATTERNS.iter().find(|(known, _)| known == name).copied()).collect()
}

#[cfg(target_os = "linux")]
mod talib {
    //! The TA-Lib the process has loaded, and its pattern functions.

    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::sync::OnceLock;

    use super::super::Declined;

    pub type Plain = unsafe extern "C" fn(
        c_int,
        c_int,
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        *mut c_int,
        *mut c_int,
        *mut c_int,
    ) -> c_int;
    pub type Penetrating = unsafe extern "C" fn(
        c_int,
        c_int,
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        f64,
        *mut c_int,
        *mut c_int,
        *mut c_int,
    ) -> c_int;
    type PlainLookback = unsafe extern "C" fn() -> c_int;
    type PenetratingLookback = unsafe extern "C" fn(f64) -> c_int;
    type Version = unsafe extern "C" fn() -> *const c_char;

    /// A handle on the loaded TA-Lib, which is never closed: the process
    /// keeps the library loaded for as long as `talib` is imported.
    struct Library(usize);

    static LIBRARY: OnceLock<Library> = OnceLock::new();

    /// The one TA-Lib mapped into this process, as `/proc/self/maps` names it.
    fn mapped() -> Result<String, Declined> {
        let maps = std::fs::read_to_string("/proc/self/maps")
            .map_err(|_| Declined::new("cannot read /proc/self/maps"))?;
        let mut found: Vec<&str> = maps
            .lines()
            .filter_map(|line| line.split_whitespace().nth(5))
            .filter(|path| {
                let name = path.rsplit('/').next().unwrap_or("");
                name.starts_with("libta-lib") || name.starts_with("libta_lib")
            })
            .collect();
        found.sort_unstable();
        found.dedup();
        match found.as_slice() {
            [path] => Ok((*path).to_string()),
            [] => Err(Declined::new("no TA-Lib is loaded")),
            _ => Err(Declined::new("more than one TA-Lib is loaded")),
        }
    }

    fn handle() -> Result<*mut c_void, Declined> {
        if let Some(library) = LIBRARY.get() {
            return Ok(library.0 as *mut c_void);
        }
        let path =
            CString::new(mapped()?).map_err(|_| Declined::new("a TA-Lib path with a NUL"))?;
        // RTLD_NOLOAD: the TA-Lib `talib` loaded, and initialised, or none.
        let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
        if handle.is_null() {
            return Err(Declined::new("TA-Lib is mapped but not loaded"));
        }
        let version: Version = unsafe { symbol(handle, "TA_GetVersionString")? };
        let version = unsafe { CStr::from_ptr(version()) }.to_string_lossy();
        if !version.starts_with("0.6.4 ") && version != "0.6.4" {
            return Err(Declined::new(format!("TA-Lib {version}, not 0.6.4")));
        }
        Ok(LIBRARY.get_or_init(|| Library(handle as usize)).0 as *mut c_void)
    }

    unsafe fn symbol<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, Declined> {
        let c_name = CString::new(name).map_err(|_| Declined::new("a symbol with a NUL"))?;
        let found = libc::dlsym(handle, c_name.as_ptr());
        if found.is_null() {
            return Err(Declined::new(format!("TA-Lib has no {name}")));
        }
        Ok(std::mem::transmute_copy::<*mut c_void, T>(&found))
    }

    /// A pattern's function, as `talib.stream` calls it.
    #[derive(Clone, Copy)]
    pub enum Function {
        Plain(Plain),
        Penetrating(Penetrating, f64),
    }

    /// *name*'s function and lookback.
    pub fn pattern(name: &str, penetration: Option<f64>) -> Result<(Function, usize), Declined> {
        let handle = handle()?;
        let function = format!("TA_CDL{name}");
        let lookback = format!("{function}_Lookback");
        let (function, lookback) = unsafe {
            match penetration {
                None => {
                    let found: PlainLookback = symbol(handle, &lookback)?;
                    (Function::Plain(symbol(handle, &function)?), found())
                }
                Some(penetration) => {
                    let found: PenetratingLookback = symbol(handle, &lookback)?;
                    (
                        Function::Penetrating(symbol(handle, &function)?, penetration),
                        found(penetration),
                    )
                }
            }
        };
        let lookback = usize::try_from(lookback)
            .map_err(|_| Declined::new(format!("{name} refuses its defaults")))?;
        Ok((function, lookback))
    }
}

#[cfg(not(target_os = "linux"))]
mod talib {
    use super::super::Declined;

    #[derive(Clone, Copy)]
    pub enum Function {}

    pub fn pattern(_: &str, _: Option<f64>) -> Result<(Function, usize), Declined> {
        Err(Declined::new("TA-Lib is called only on Linux"))
    }
}

struct CandlestickPatterns {
    functions: Vec<talib::Function>,
    window: usize,
    bars: usize,
    /// Each bar's open, high, low and close, written at `slot` and
    /// `slot + window`, so the newest `window` are one run from `slot`.
    candles: [Vec<f64>; 4],
    slot: usize,
    bullish: f64,
    bearish: f64,
    value: f64,
}

impl CandlestickPatterns {
    /// The pattern's reading on the window's last bar.
    #[cfg(target_os = "linux")]
    fn signal(&self, function: talib::Function) -> Result<i64, Declined> {
        let [open, high, low, close] = &self.candles;
        let start = self.slot;
        let last = (self.window - 1) as std::ffi::c_int;
        let (mut begin, mut count, mut signal) = (0, 0, 0);
        let code = unsafe {
            let (o, h, l, c) = (
                open.as_ptr().add(start),
                high.as_ptr().add(start),
                low.as_ptr().add(start),
                close.as_ptr().add(start),
            );
            match function {
                talib::Function::Plain(f) => {
                    f(last, last, o, h, l, c, &mut begin, &mut count, &mut signal)
                }
                talib::Function::Penetrating(f, penetration) => {
                    f(last, last, o, h, l, c, penetration, &mut begin, &mut count, &mut signal)
                }
            }
        };
        if code != 0 || count != 1 {
            return Err(Declined::new(format!("TA-Lib returned {code} with {count} readings")));
        }
        Ok(i64::from(signal))
    }

    #[cfg(not(target_os = "linux"))]
    fn signal(&self, function: talib::Function) -> Result<i64, Declined> {
        match function {}
    }
}

impl Twin for CandlestickPatterns {
    fn update(&mut self, bar: &Bar) -> Step {
        let fields = [bar.open, bar.high, bar.low, bar.close];
        if fields.iter().any(|value| value.is_nan()) {
            // `talib.stream` would start the window past it.
            return Err(Declined::new("a NaN price"));
        }
        for (candles, value) in self.candles.iter_mut().zip(fields) {
            candles[self.slot] = value;
            candles[self.slot + self.window] = value;
        }
        self.slot += 1;
        if self.slot == self.window {
            self.slot = 0;
        }
        self.bars += 1;
        if self.bars < self.window {
            return Ok(());
        }
        let (mut bullish, mut bearish) = (0i64, 0i64);
        for &function in &self.functions {
            let signal = self.signal(function)?;
            if signal > 0 {
                bullish += signal;
            } else if signal < 0 {
                bearish -= signal;
            }
        }
        self.bullish = bullish as f64 / 100.0;
        self.bearish = bearish as f64 / 100.0;
        self.value = (bullish - bearish) as f64 / 100.0;
        Ok(())
    }

    fn initialized(&self) -> bool {
        self.bars >= self.window
    }

    fn names(&self) -> &'static [&'static str] {
        &["bearish", "bullish", "value"]
    }

    fn read(&self, out: &mut [f64]) {
        out[0] = self.bearish;
        out[1] = self.bullish;
        out[2] = self.value;
    }
}

/// The twin of the engine's candlestick indicator class *kind*, if it is one.
pub(super) fn build(kind: &str, params: &Params) -> Option<Result<Box<dyn Twin>, Declined>> {
    if kind != "CandlestickPatterns" {
        return None;
    }
    Some((|| {
        let patterns = params.text_or("patterns", "ENGULFING")?;
        let patterns =
            canonical(&patterns).ok_or_else(|| Declined::new("patterns the indicator refuses"))?;
        let mut functions = Vec::with_capacity(patterns.len());
        let mut lookback = 0;
        for (name, penetration) in patterns {
            let (function, own) = talib::pattern(name, penetration)?;
            functions.push(function);
            lookback = lookback.max(own);
        }
        let window = lookback + 1;
        boxed(CandlestickPatterns {
            functions,
            window,
            bars: 0,
            candles: std::array::from_fn(|_| vec![0.0; 2 * window]),
            slot: 0,
            bullish: 0.0,
            bearish: 0.0,
            value: 0.0,
        })
    })())
}

#[cfg(test)]
mod tests {
    use super::canonical;

    #[test]
    fn names_are_canonical_as_the_indicator_makes_them() {
        let found = canonical(" engulfing, cdlDoji,ENGULFING ,").unwrap();
        assert_eq!(found.iter().map(|(name, _)| *name).collect::<Vec<_>>(), ["DOJI", "ENGULFING"]);
        assert_eq!(canonical("morningstar").unwrap(), [("MORNINGSTAR", Some(0.3))]);
        assert!(canonical(" , ").is_none());
        assert!(canonical("ENGULFING,NOSUCH").is_none());
    }
}
