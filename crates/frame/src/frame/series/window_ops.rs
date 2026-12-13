//! Cumulative, shift, diff and rolling-window operations for Series.

use super::super::value::{add_exact, mean_f64, mean_of_sum, sub_values, var_f64, Value};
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
    /// First element will be Null. The difference of two integers is exact up to 2^53.
    pub fn diff(&self, periods: usize) -> Series {
        let len = self.values().len();
        let mut data = vec![Value::Null; len];

        for (i, slot) in data.iter_mut().enumerate().take(len).skip(periods) {
            if let Some(d) = sub_values(&self.values()[i], &self.values()[i - periods]) {
                *slot = Value::Float(d);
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
/// after it leaves the window. The time grows with the length times the window, but the time of
/// [`SeriesRolling::mean`] grows with the length only, except for windows whose sum is not finite.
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
        let vals = self.floats();
        let window = self.window;
        // The series is cut into blocks of one window. A window is the end of one block and the
        // start of the next one, so no value has to be taken out of a sum.
        let mut ends = vec![(0.0, 0.0); vals.len()];
        let mut sum = (0.0, 0.0);
        for (i, &x) in vals.iter().enumerate().rev() {
            if i % window == window - 1 {
                sum = (0.0, 0.0);
            }
            sum = add_exact(sum, if x.is_nan() { 0.0 } else { x });
            ends[i] = sum;
        }

        let mut result = Vec::with_capacity(vals.len());
        // The number of values in the window, and of equal values up to this place.
        let (mut count, mut equal) = (0, 0);
        let mut last = f64::NAN;
        // The place after the last infinite value.
        let mut after_infinite = 0;
        for (i, &x) in vals.iter().enumerate() {
            if x.is_infinite() {
                after_infinite = i + 1;
            }
            if i % window == 0 {
                sum = (0.0, 0.0);
            }
            if !x.is_nan() {
                sum = add_exact(sum, x);
                count += 1;
                equal = if x == last { equal + 1 } else { 1 };
                last = x;
            }
            if i >= window && !vals[i - window].is_nan() {
                count -= 1;
            }
            result.push(if count == 0 || count < self.min_periods {
                Value::Null
            } else if equal >= count {
                // The mean of equal values is that value, without the rounding error of the sum.
                Value::Float(last)
            } else if i < window || i % window == window - 1 {
                Value::Float(mean_of_sum(sum, count))
            } else {
                let start = i + 1 - window;
                let (total, lost) = add_exact(ends[start], sum.0);
                let mean = mean_of_sum((total, lost + sum.1), count);
                // The sum of a part of the window can be infinite when the sum of the window is
                // not. Such a window is added in its own order.
                let overflow = mean.is_nan() || mean.is_infinite() && after_infinite <= start;
                Value::Float(if overflow {
                    let values = vals[start..=i].iter().copied();
                    mean_f64(&values.filter(|x| !x.is_nan()).collect::<Vec<f64>>())
                } else {
                    mean
                })
            });
        }
        Series::from_parts(self.series.name.clone(), result, self.series.index.clone())
    }

    /// The values, with NaN for a null.
    fn floats(&self) -> Vec<f64> {
        let values = self.series.values().iter();
        values.map(|v| v.as_float().unwrap_or(f64::NAN)).collect()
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
        self.apply(|vals| var_f64(vals).sqrt())
    }

    /// Rolling var.
    pub fn var(&self) -> Series {
        self.apply(var_f64)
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
        let vals = self.floats();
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
