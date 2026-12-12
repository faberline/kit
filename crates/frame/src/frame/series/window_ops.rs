//! Cumulative, shift, diff and rolling-window operations for Series.

use super::super::value::Value;
use super::Series;

impl Series {
    // === Cumulative operations ===

    /// Cumulative sum.
    ///
    /// A `Float(NaN)` is skipped, as in pandas: the output is NaN at its own
    /// position and later outputs ignore it.
    pub fn cumsum(&self) -> Series {
        let mut acc = 0.0;
        let data: Vec<Value> = self
            .values()
            .iter()
            .map(|v| {
                if let Some(val) = v.as_float() {
                    if val.is_nan() {
                        return Value::Float(f64::NAN);
                    }
                    acc += val;
                    Value::Float(acc)
                } else {
                    Value::Null
                }
            })
            .collect();

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Cumulative product.
    ///
    /// A `Float(NaN)` is skipped, as in pandas: the output is NaN at its own
    /// position and later outputs ignore it.
    pub fn cumprod(&self) -> Series {
        let mut acc = 1.0;
        let data: Vec<Value> = self
            .values()
            .iter()
            .map(|v| {
                if let Some(val) = v.as_float() {
                    if val.is_nan() {
                        return Value::Float(f64::NAN);
                    }
                    acc *= val;
                    Value::Float(acc)
                } else {
                    Value::Null
                }
            })
            .collect();

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Cumulative maximum.
    ///
    /// A `Float(NaN)` is skipped, as in pandas: the output is NaN at its own
    /// position and later outputs ignore it.
    pub fn cummax(&self) -> Series {
        let mut max_val: Option<f64> = None;
        let data: Vec<Value> = self
            .values()
            .iter()
            .map(|v| {
                if let Some(val) = v.as_float() {
                    if val.is_nan() {
                        return Value::Float(f64::NAN);
                    }
                    max_val = Some(match max_val {
                        None => val,
                        Some(m) => {
                            if val > m {
                                val
                            } else {
                                m
                            }
                        }
                    });
                    Value::Float(max_val.unwrap())
                } else {
                    Value::Null
                }
            })
            .collect();

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Cumulative minimum.
    ///
    /// A `Float(NaN)` is skipped, as in pandas: the output is NaN at its own
    /// position and later outputs ignore it.
    pub fn cummin(&self) -> Series {
        let mut min_val: Option<f64> = None;
        let data: Vec<Value> = self
            .values()
            .iter()
            .map(|v| {
                if let Some(val) = v.as_float() {
                    if val.is_nan() {
                        return Value::Float(f64::NAN);
                    }
                    min_val = Some(match min_val {
                        None => val,
                        Some(m) => {
                            if val < m {
                                val
                            } else {
                                m
                            }
                        }
                    });
                    Value::Float(min_val.unwrap())
                } else {
                    Value::Null
                }
            })
            .collect();

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Shift values by n periods.
    ///
    /// Positive n shifts down (introduces NaN at the beginning).
    /// Negative n shifts up (introduces NaN at the end).
    pub fn shift(&self, n: isize) -> Series {
        let len = self.values().len();
        let mut data = vec![Value::Null; len];

        if n >= 0 {
            let n = n as usize;
            // A shift past the end leaves every value null.
            if n < len {
                data[n..].clone_from_slice(&self.values()[..len - n]);
            }
        } else {
            let n = n.unsigned_abs();
            let m = len.saturating_sub(n);
            if m > 0 {
                data[..m].clone_from_slice(&self.values()[n..n + m]);
            }
        }

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Compute difference between consecutive elements.
    ///
    /// First element will be Null.
    pub fn diff(&self, periods: usize) -> Series {
        let len = self.values().len();
        let mut data = vec![Value::Null; len];

        for (i, slot) in data.iter_mut().enumerate().take(len).skip(periods) {
            match (
                self.values()[i].as_float(),
                self.values()[i - periods].as_float(),
            ) {
                (Some(curr), Some(prev)) => {
                    *slot = Value::Float(curr - prev);
                }
                _ => {
                    *slot = Value::Null;
                }
            }
        }

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Compute percentage change between consecutive elements.
    pub fn pct_change(&self, periods: usize) -> Series {
        let len = self.values().len();
        let mut data = vec![Value::Null; len];

        for (i, slot) in data.iter_mut().enumerate().take(len).skip(periods) {
            match (
                self.values()[i].as_float(),
                self.values()[i - periods].as_float(),
            ) {
                (Some(curr), Some(prev)) if prev != 0.0 => {
                    *slot = Value::Float((curr - prev) / prev);
                }
                _ => {
                    *slot = Value::Null;
                }
            }
        }

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    // === Rolling window ===

    /// Create a rolling window.
    ///
    /// # Panics
    ///
    /// Panics when `window` is 0, as pandas raises `ValueError`.
    pub fn rolling(&self, window: usize) -> SeriesRolling<'_> {
        assert!(window > 0, "rolling window must be at least 1");
        SeriesRolling {
            series: self,
            window,
            min_periods: window,
        }
    }
}

/// Rolling window for Series.
///
/// Each window is computed from its own values, so a large value has no effect
/// after it leaves the window. The time grows with the length times the window.
pub struct SeriesRolling<'a> {
    series: &'a Series,
    window: usize,
    min_periods: usize,
}

impl<'a> SeriesRolling<'a> {
    /// Set minimum periods.
    ///
    /// # Panics
    ///
    /// Panics when `min_periods` is above the window, as pandas raises
    /// `ValueError`. A window never holds more values than its size.
    pub fn min_periods(mut self, min_periods: usize) -> Self {
        assert!(
            min_periods <= self.window,
            "min_periods {min_periods} must be <= window {}",
            self.window
        );
        self.min_periods = min_periods;
        self
    }

    /// Rolling sum.
    pub fn sum(&self) -> Series {
        self.apply(crate::frame::value::sum_f64)
    }

    /// Rolling mean.
    pub fn mean(&self) -> Series {
        self.apply_with(true, |vals| vals.iter().sum::<f64>() / vals.len() as f64)
    }

    /// Rolling min.
    pub fn min(&self) -> Series {
        self.apply_with(true, |vals| {
            vals.iter().cloned().fold(f64::INFINITY, f64::min)
        })
    }

    /// Rolling max.
    pub fn max(&self) -> Series {
        self.apply_with(true, |vals| {
            vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        })
    }

    /// Rolling std.
    pub fn std(&self) -> Series {
        self.apply(|vals| {
            if vals.len() < 2 {
                return f64::NAN;
            }
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let var =
                vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (vals.len() - 1) as f64;
            var.sqrt()
        })
    }

    /// Rolling var.
    pub fn var(&self) -> Series {
        self.apply(|vals| {
            if vals.len() < 2 {
                return f64::NAN;
            }
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (vals.len() - 1) as f64
        })
    }

    /// Apply a function to rolling windows.
    fn apply<F>(&self, f: F) -> Series
    where
        F: Fn(&[f64]) -> f64,
    {
        self.apply_with(false, f)
    }

    /// Like `apply`. When `null_when_empty` is true, a window with no
    /// non-null value gives Null, because the statistic has no value there.
    fn apply_with<F>(&self, null_when_empty: bool, f: F) -> Series
    where
        F: Fn(&[f64]) -> f64,
    {
        let vals: Vec<f64> = self
            .series
            .values()
            .iter()
            .map(|v| v.as_float().unwrap_or(f64::NAN))
            .collect();

        let n = vals.len();
        let mut result = Vec::with_capacity(n);

        for i in 0..n {
            if i + 1 < self.min_periods {
                result.push(Value::Null);
            } else {
                let start = i.saturating_sub(self.window - 1);
                let window_vals: Vec<f64> = vals[start..=i]
                    .iter()
                    .filter(|x| !x.is_nan())
                    .cloned()
                    .collect();

                if (null_when_empty && window_vals.is_empty())
                    || window_vals.len() < self.min_periods
                {
                    result.push(Value::Null);
                } else {
                    result.push(Value::Float(f(&window_vals)));
                }
            }
        }

        Series::from_parts(self.series.name.clone(), result, self.series.index.clone())
    }
}
