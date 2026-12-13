//! Time series operations: ewma, expanding window, lag/lead helpers.
//!
//! Many basic ops (shift, diff, pct_change, rolling) already live in
//! `Series`. This module adds EWMA and expanding-window aggregations.

use crate::mean::{add_exact, mean_of_sum};
use frame::frame::Series;
use frame::frame::Value;

// ============================================================================
// EWMA (Exponentially Weighted Moving Average)
// ============================================================================

/// Compute EWMA over a float slice.
///
/// `alpha` is the smoothing factor (0 < alpha <= 1).
/// Higher alpha gives more weight to recent observations.
///
/// Formula: `ewma[0] = x[0]; ewma[t] = alpha * x[t] + (1 - alpha) * ewma[t-1]`
///
/// A NaN input is a missing value, as in pandas `ewm(alpha, adjust=False)`
/// with `ignore_na=False`. The output at a NaN keeps the last value. The weight
/// of the old value still decays at each NaN step. The output is NaN until the
/// first non-NaN input.
///
/// # Panics
///
/// Panics when `alpha` is not in (0, 1], as pandas raises `ValueError`.
///
/// # Examples
///
/// ```
/// use scikit::ts::ewma;
///
/// let out = ewma(&[10.0, 20.0, 30.0], 0.5);
/// assert_eq!(out.len(), 3);
/// assert!((out[0] - 10.0).abs() < 1e-12);
/// assert!((out[1] - 15.0).abs() < 1e-12);
/// assert!((out[2] - 22.5).abs() < 1e-12);
/// ```
pub fn ewma(data: &[f64], alpha: f64) -> Vec<f64> {
    assert!(
        alpha > 0.0 && alpha <= 1.0,
        "ewma: alpha must be in (0, 1], got {alpha}"
    );
    let mut result = Vec::with_capacity(data.len());
    let decay = 1.0 - alpha;
    let mut weighted = f64::NAN;
    let mut old_wt = 1.0;
    for &x in data {
        if weighted.is_nan() {
            weighted = x;
        } else {
            old_wt *= decay;
            if !x.is_nan() {
                if weighted != x {
                    weighted = (old_wt * weighted + alpha * x) / (old_wt + alpha);
                }
                old_wt = 1.0;
            }
        }
        result.push(weighted);
    }
    result
}

/// Compute EWMA from a span parameter.
///
/// `span` corresponds to pandas `ewm(span=N, adjust=False)`: `alpha = 2 / (span + 1)`.
///
/// # Panics
///
/// Panics when `span` is less than 1, is NaN or is infinite. Every finite
/// `span` of 1 or more is valid, also a very large one.
pub fn ewma_span(data: &[f64], span: f64) -> Vec<f64> {
    assert!(span >= 1.0, "ewma_span: span must be >= 1, got {span}");
    assert!(
        span.is_finite(),
        "ewma_span: span must be finite, got {span}"
    );
    let alpha = 2.0 / (span + 1.0);
    ewma(data, alpha)
}

/// Compute EWMA from a half-life parameter.
///
/// `halflife`: `alpha = 1 - exp(-ln(2) / halflife)`.
///
/// # Panics
///
/// Panics when `halflife` is not greater than 0 (or is NaN), or is infinite.
/// Every finite `halflife` above 0 is valid, also a very large one.
pub fn ewma_halflife(data: &[f64], halflife: f64) -> Vec<f64> {
    assert!(
        halflife > 0.0,
        "ewma_halflife: halflife must be > 0, got {halflife}"
    );
    assert!(
        halflife.is_finite(),
        "ewma_halflife: halflife must be finite, got {halflife}"
    );
    // `exp_m1` keeps alpha above 0 for a very large halflife.
    let alpha = -(-f64::ln(2.0) / halflife).exp_m1();
    ewma(data, alpha)
}

// ============================================================================
// Expanding window
// ============================================================================

/// Expanding-window mean: `result[i] = mean(data[0..=i])`.
///
/// A NaN is skipped, as in pandas. The result is NaN until the first non-NaN value.
pub fn expanding_mean(data: &[f64]) -> Vec<f64> {
    let mut result = Vec::with_capacity(data.len());
    let mut sum = (0.0, 0.0);
    let mut count = 0usize;
    // The mean of equal values is that value, without the rounding error of their sum.
    let mut equal = None;
    for &x in data {
        if !x.is_nan() {
            sum = add_exact(sum, x);
            count += 1;
            equal = if count == 1 {
                Some(x)
            } else {
                equal.filter(|e| *e == x)
            };
        }
        // NaN before the first value.
        result.push(equal.unwrap_or_else(|| mean_of_sum(sum, count)));
    }
    result
}

/// Expanding-window sum: `result[i] = sum(data[0..=i])`.
///
/// A NaN is skipped, as in pandas. The result is NaN until the first non-NaN value.
pub fn expanding_sum(data: &[f64]) -> Vec<f64> {
    let mut result = Vec::with_capacity(data.len());
    let mut sum = 0.0;
    let mut seen = false;
    for &x in data {
        if !x.is_nan() {
            sum += x;
            seen = true;
        }
        result.push(if seen { sum } else { f64::NAN });
    }
    result
}

/// Expanding-window std (population): `result[i] = std(data[0..=i])`.
///
/// Welford's update is more exact than a sum of squares for values with a large mean, but it
/// rounds the running mean at each step. So the relative error is about
/// `eps * |mean| / std`, with `eps` about 2.2e-16: about 4e-7 for values near 1.7e9 (Unix
/// times) with a standard deviation of 1, and 100 % or more when the values differ only in their
/// last digits (#1713). `stats::describe` computes the standard deviation of all values in
/// two passes, without this error. A NaN is skipped. The result is NaN until two non-NaN values
/// are seen.
pub fn expanding_std(data: &[f64]) -> Vec<f64> {
    let mut result = Vec::with_capacity(data.len());
    let mut count = 0usize;
    let mut mean = 0.0;
    let mut m2 = 0.0;
    for &x in data {
        if !x.is_nan() {
            count += 1;
            let delta = x - mean;
            mean += delta / count as f64;
            m2 += delta * (x - mean);
        }
        result.push(if count < 2 {
            f64::NAN
        } else {
            (m2 / count as f64).max(0.0).sqrt()
        });
    }
    result
}

/// Expanding-window min: `result[i] = min(data[0..=i])`.
///
/// A NaN is skipped. The result is NaN until the first non-NaN value.
pub fn expanding_min(data: &[f64]) -> Vec<f64> {
    let mut result = Vec::with_capacity(data.len());
    let mut cur_min = f64::NAN;
    for &x in data {
        cur_min = cur_min.min(x);
        result.push(cur_min);
    }
    result
}

/// Expanding-window max: `result[i] = max(data[0..=i])`.
///
/// A NaN is skipped. The result is NaN until the first non-NaN value.
pub fn expanding_max(data: &[f64]) -> Vec<f64> {
    let mut result = Vec::with_capacity(data.len());
    let mut cur_max = f64::NAN;
    for &x in data {
        cur_max = cur_max.max(x);
        result.push(cur_max);
    }
    result
}

// ============================================================================
// Lag / Lead helpers (thin wrappers over Series)
// ============================================================================

/// Create lagged values (shift forward, inserting Null at the start).
///
/// When `periods` is not less than the length, every value is Null.
pub fn lag(series: &Series, periods: usize) -> Series {
    // A shift of the length already gives all Null, and the length fits in `isize`.
    series.shift(periods.min(series.len()) as isize)
}

/// Create lead values (shift backward, inserting Null at the end).
///
/// When `periods` is not less than the length, every value is Null.
pub fn lead(series: &Series, periods: usize) -> Series {
    series.shift(-(periods.min(series.len()) as isize))
}

// ============================================================================
// Series extension trait
// ============================================================================

/// Extract f64 values from a Series. A Null and a text become NaN (a missing value).
fn series_to_f64(s: &Series) -> Vec<f64> {
    s.values()
        .iter()
        .map(|v| v.as_float().unwrap_or(f64::NAN))
        .collect()
}

/// Build a result Series that keeps the name and the index of `src`.
fn f64_to_series(src: &Series, data: Vec<f64>) -> Series {
    let values: Vec<Value> = data.into_iter().map(Value::Float).collect();
    let mut out = Series::with_index(values, src.index().clone())
        .expect("result length equals source length");
    if let Some(name) = src.name() {
        out.set_name(name);
    }
    out
}

/// Extension trait for time-series operations on `Series`.
///
/// A Null, a NaN and a value that is not a number are missing values, as in `Series::expanding`.
pub trait SeriesTimeSeriesExt {
    /// Exponentially weighted moving average.
    ///
    /// The result keeps the name and the index of the source.
    ///
    /// # Panics
    ///
    /// Panics when `alpha` is not in (0, 1], as [`ewma`] does.
    fn ewm(&self, alpha: f64) -> Series;
    /// Exponentially weighted moving average by span.
    ///
    /// The result keeps the name and the index of the source.
    ///
    /// # Panics
    ///
    /// Panics when `span` is less than 1, is NaN or is infinite, as
    /// [`ewma_span`] does.
    fn ewm_span(&self, span: f64) -> Series;
    /// Expanding mean.
    fn expanding_mean(&self) -> Series;
    /// Expanding sum.
    fn expanding_sum(&self) -> Series;
    /// Expanding standard deviation (population).
    fn expanding_std(&self) -> Series;
    /// Expanding min.
    fn expanding_min(&self) -> Series;
    /// Expanding max.
    fn expanding_max(&self) -> Series;
}

impl SeriesTimeSeriesExt for Series {
    fn ewm(&self, alpha: f64) -> Series {
        f64_to_series(self, ewma(&series_to_f64(self), alpha))
    }

    fn ewm_span(&self, span: f64) -> Series {
        f64_to_series(self, ewma_span(&series_to_f64(self), span))
    }

    fn expanding_mean(&self) -> Series {
        f64_to_series(self, expanding_mean(&series_to_f64(self)))
    }

    fn expanding_sum(&self) -> Series {
        f64_to_series(self, expanding_sum(&series_to_f64(self)))
    }

    fn expanding_std(&self) -> Series {
        f64_to_series(self, expanding_std(&series_to_f64(self)))
    }

    fn expanding_min(&self) -> Series {
        f64_to_series(self, expanding_min(&series_to_f64(self)))
    }

    fn expanding_max(&self) -> Series {
        f64_to_series(self, expanding_max(&series_to_f64(self)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::frame::Index;

    fn labelled() -> Series {
        let idx = Index::String(vec!["a".into(), "b".into(), "c".into()]);
        let mut s = Series::with_index(vec![1.0, 2.0, 4.0], idx).unwrap();
        s.set_name("price");
        s
    }

    #[test]
    fn trait_methods_keep_name_and_index() {
        let s = labelled();
        let outs = [
            s.ewm(0.5),
            SeriesTimeSeriesExt::ewm_span(&s, 2.0),
            s.expanding_mean(),
            s.expanding_sum(),
            s.expanding_std(),
            s.expanding_min(),
            s.expanding_max(),
        ];
        for out in outs {
            assert_eq!(out.name(), Some("price"));
            assert_eq!(format!("{:?}", out.index()), format!("{:?}", s.index()));
        }
    }

    #[test]
    fn trait_methods_keep_unnamed_default_index() {
        let out = Series::new(vec![1.0, 2.0]).expanding_sum();
        assert_eq!(out.name(), None);
        assert_eq!(
            format!("{:?}", out.index()),
            format!("{:?}", Index::Range(2))
        );
    }

    #[test]
    #[should_panic(expected = "alpha must be in (0, 1]")]
    fn ewm_trait_method_panics_on_bad_alpha() {
        Series::new(vec![1.0]).ewm(1.5);
    }

    #[test]
    #[should_panic(expected = "span must be >= 1")]
    fn ewm_span_trait_method_panics_on_bad_span() {
        SeriesTimeSeriesExt::ewm_span(&Series::new(vec![1.0]), 0.5);
    }

    #[test]
    #[should_panic(expected = "alpha must be in (0, 1]")]
    fn ewma_rejects_alpha_above_one() {
        ewma(&[1.0, 2.0], 1.5);
    }

    #[test]
    #[should_panic(expected = "alpha must be in (0, 1]")]
    fn ewma_rejects_zero_alpha() {
        ewma(&[1.0, 2.0], 0.0);
    }

    #[test]
    #[should_panic(expected = "span must be >= 1")]
    fn ewma_span_rejects_small_span() {
        ewma_span(&[1.0, 2.0], 0.5);
    }

    #[test]
    #[should_panic(expected = "halflife must be > 0")]
    fn ewma_halflife_rejects_negative_halflife() {
        ewma_halflife(&[1.0, 2.0], -1.0);
    }

    #[test]
    fn ewma_halflife_accepts_a_very_large_halflife() {
        let out = ewma_halflife(&[1.0, 2.0], 1e17);
        assert_eq!(out, vec![1.0, 1.0]);
        let out = ewma_halflife(&[1.0, 2.0], f64::MAX);
        assert_eq!(out, vec![1.0, 1.0]);
    }

    #[test]
    fn ewma_span_accepts_a_very_large_span() {
        assert_eq!(ewma_span(&[1.0, 2.0], f64::MAX), vec![1.0, 1.0]);
    }

    #[test]
    #[should_panic(expected = "span must be finite")]
    fn ewma_span_rejects_infinite_span() {
        ewma_span(&[1.0, 2.0], f64::INFINITY);
    }

    #[test]
    #[should_panic(expected = "halflife must be finite")]
    fn ewma_halflife_rejects_infinite_halflife() {
        ewma_halflife(&[1.0, 2.0], f64::INFINITY);
    }

    #[test]
    fn ewma_accepts_alpha_one() {
        assert_eq!(ewma(&[1.0, 2.0], 1.0), vec![1.0, 2.0]);
    }

    #[test]
    fn test_ewma_basic() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = ewma(&data, 0.5);
        assert_eq!(result.len(), 5);
        assert!((result[0] - 1.0).abs() < 1e-10);
        // ewma[1] = 0.5 * 2 + 0.5 * 1 = 1.5
        assert!((result[1] - 1.5).abs() < 1e-10);
    }

    #[test]
    fn test_ewma_span() {
        let data = vec![1.0, 2.0, 3.0];
        // span=3 => alpha = 2/(3+1) = 0.5
        let r1 = ewma_span(&data, 3.0);
        let r2 = ewma(&data, 0.5);
        for (a, b) in r1.iter().zip(r2.iter()) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn test_expanding_mean() {
        let data = vec![2.0, 4.0, 6.0, 8.0];
        let result = expanding_mean(&data);
        assert!((result[0] - 2.0).abs() < 1e-10);
        assert!((result[1] - 3.0).abs() < 1e-10);
        assert!((result[2] - 4.0).abs() < 1e-10);
        assert!((result[3] - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_expanding_sum() {
        let data = vec![1.0, 2.0, 3.0];
        let result = expanding_sum(&data);
        assert!((result[0] - 1.0).abs() < 1e-10);
        assert!((result[1] - 3.0).abs() < 1e-10);
        assert!((result[2] - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_expanding_min_max() {
        let data = vec![3.0, 1.0, 4.0, 1.0, 5.0];
        let mins = expanding_min(&data);
        assert!((mins[0] - 3.0).abs() < 1e-10);
        assert!((mins[1] - 1.0).abs() < 1e-10);
        assert!((mins[4] - 1.0).abs() < 1e-10);

        let maxs = expanding_max(&data);
        assert!((maxs[0] - 3.0).abs() < 1e-10);
        assert!((maxs[2] - 4.0).abs() < 1e-10);
        assert!((maxs[4] - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_lag_lead() {
        let s = Series::new(vec![1, 2, 3, 4, 5]);
        let lagged = lag(&s, 2);
        assert!(lagged.iloc(0).unwrap().is_null());
        assert!(lagged.iloc(1).unwrap().is_null());
        assert_eq!(lagged.iloc(2).unwrap(), &Value::Int(1));

        let led = lead(&s, 1);
        assert_eq!(led.iloc(0).unwrap(), &Value::Int(2));
        assert!(led.iloc(4).unwrap().is_null());
    }

    #[test]
    fn test_lag_lead_huge_period_gives_all_null() {
        let s = Series::new(vec![1, 2, 3]);
        for periods in [3, usize::MAX, 1usize << 63] {
            for out in [lag(&s, periods), lead(&s, periods)] {
                assert_eq!(out.len(), 3);
                assert!(out.values().iter().all(|v| v.is_null()));
            }
        }
    }

    #[test]
    fn test_series_ewm() {
        let s = Series::new(vec![1.0, 2.0, 3.0, 4.0]);
        let result = s.ewm(0.5);
        assert_eq!(result.len(), 4);
    }

    #[test]
    fn a_text_in_a_series_is_a_missing_value() {
        // One text makes the whole series text, for example in a column of a CSV file.
        let s = Series::new(vec![Value::Int(4), Value::from("n/a"), Value::Int(8)]);
        for out in [s.ewm(0.5), s.expanding_mean(), s.expanding_min()] {
            assert!(series_values(out).iter().all(|x| x.is_nan()));
        }
    }

    fn assert_same(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            let same = (g.is_nan() && w.is_nan()) || (g - w).abs() < 1e-12;
            assert!(same, "index {i}: got {g}, expected {w}");
        }
    }

    #[test]
    fn expanding_sum_and_mean_skip_nan_as_pandas() {
        // pandas Series([1, nan, 2]).expanding().sum() -> [1, 1, 3]; .mean() -> [1, 1, 1.5]
        let data = [1.0, f64::NAN, 2.0];
        assert_same(&expanding_sum(&data), &[1.0, 1.0, 3.0]);
        assert_same(&expanding_mean(&data), &[1.0, 1.0, 1.5]);
        // pandas Series([nan, 1, 2]).expanding().sum() -> [nan, 1, 3]
        let lead = [f64::NAN, 1.0, 2.0];
        assert_same(&expanding_sum(&lead), &[f64::NAN, 1.0, 3.0]);
        assert_same(&expanding_mean(&lead), &[f64::NAN, 1.0, 1.5]);
        assert_same(&expanding_min(&lead), &[f64::NAN, 1.0, 1.0]);
        assert_same(&expanding_max(&lead), &[f64::NAN, 1.0, 2.0]);
    }

    #[test]
    fn ewma_skips_nan_as_pandas() {
        // pandas Series([1, nan, 3]).ewm(alpha=0.5, adjust=False).mean() -> [1, 1, 2.3333333333333335]
        assert_same(&ewma(&[1.0, f64::NAN, 3.0], 0.5), &[1.0, 1.0, 7.0 / 3.0]);
        // pandas Series([nan, 2, 4]).ewm(alpha=0.5, adjust=False).mean() -> [nan, 2, 3]
        assert_same(&ewma(&[f64::NAN, 2.0, 4.0], 0.5), &[f64::NAN, 2.0, 3.0]);
        // A constant input stays constant.
        assert_same(&ewma(&[2.0, 2.0, 2.0], 0.3), &[2.0, 2.0, 2.0]);
    }

    #[test]
    fn series_with_null_does_not_become_zeros() {
        // pandas Series([1, None, 3]).expanding().sum() -> [1, 1, 4]
        let s = Series::new(vec![Value::Float(1.0), Value::Null, Value::Float(3.0)]);
        assert_same(
            &series_values(SeriesTimeSeriesExt::expanding_sum(&s)),
            &[1.0, 1.0, 4.0],
        );
        assert_same(
            &series_values(SeriesTimeSeriesExt::ewm(&s, 0.5)),
            &[1.0, 1.0, 7.0 / 3.0],
        );
    }

    #[test]
    fn expanding_std_keeps_precision_for_large_values() {
        // pandas Series([1e9, 1e9+1]).expanding(min_periods=2).std(ddof=0) -> [nan, 0.5]
        let got = expanding_std(&[1e9, 1e9 + 1.0, 1e9 + 2.0]);
        assert!(got[0].is_nan());
        assert!((got[1] - 0.5).abs() < 1e-9);
        assert!((got[2] - (2.0_f64 / 3.0).sqrt()).abs() < 1e-9);
    }

    #[test]
    fn expanding_std_skips_nan() {
        let got = expanding_std(&[f64::NAN, 1.0, f64::NAN, 2.0]);
        assert!(got[0].is_nan() && got[1].is_nan() && got[2].is_nan());
        assert!((got[3] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn ewma_of_empty_slice_is_empty() {
        assert!(ewma(&[], 0.5).is_empty());
    }

    fn series_values(s: Series) -> Vec<f64> {
        s.to_f64().unwrap()
    }

    fn assert_close(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() < 1e-12, "index {i}: got {g}, expected {w}");
        }
    }

    #[test]
    fn series_ewm_matches_recurrence() {
        // ewm[t] = 0.5 * x[t] + 0.5 * ewm[t-1], ewm[0] = x[0].
        let s = Series::new(vec![1.0, 2.0, 3.0, 4.0]);
        assert_close(
            &series_values(SeriesTimeSeriesExt::ewm(&s, 0.5)),
            &[1.0, 1.5, 2.25, 3.125],
        );
    }

    #[test]
    fn series_ewm_span_uses_alpha_two_over_span_plus_one() {
        // span = 3 gives alpha = 0.5, as pandas ewm(span=3, adjust=False).
        let s = Series::new(vec![1.0, 2.0, 3.0, 4.0]);
        assert_close(
            &series_values(SeriesTimeSeriesExt::ewm_span(&s, 3.0)),
            &[1.0, 1.5, 2.25, 3.125],
        );
    }

    #[test]
    fn series_expanding_mean_and_sum() {
        let s = Series::new(vec![2.0, 4.0, 6.0, 8.0]);
        assert_close(
            &series_values(SeriesTimeSeriesExt::expanding_mean(&s)),
            &[2.0, 3.0, 4.0, 5.0],
        );
        assert_close(
            &series_values(SeriesTimeSeriesExt::expanding_sum(&s)),
            &[2.0, 6.0, 12.0, 20.0],
        );
    }

    #[test]
    fn series_expanding_std_is_population_std_with_nan_first() {
        // Population std of [1, 2, 3] is sqrt(2/3); of [1, 2] it is 0.5.
        let s = Series::new(vec![1.0, 2.0, 3.0]);
        let got = series_values(SeriesTimeSeriesExt::expanding_std(&s));
        assert!(got[0].is_nan());
        assert!((got[1] - 0.5).abs() < 1e-12);
        assert!((got[2] - (2.0_f64 / 3.0).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn series_expanding_min_and_max() {
        let s = Series::new(vec![3.0, 1.0, 4.0, 1.0, 5.0]);
        assert_close(
            &series_values(SeriesTimeSeriesExt::expanding_min(&s)),
            &[3.0, 1.0, 1.0, 1.0, 1.0],
        );
        assert_close(
            &series_values(SeriesTimeSeriesExt::expanding_max(&s)),
            &[3.0, 3.0, 4.0, 4.0, 5.0],
        );
    }

    /// The sum of equal values has a rounding error. Their mean is the value (#1680).
    #[test]
    fn expanding_mean_of_equal_values_is_that_value() {
        assert_eq!(expanding_mean(&[0.1; 30]), [0.1; 30]);
        let got = expanding_mean(&[f64::NAN, 2.0, 2.0, 5.0, 2.0]);
        assert!(got[0].is_nan());
        assert_eq!(got[1..], [2.0, 2.0, 3.0, 2.75]);
    }
}
