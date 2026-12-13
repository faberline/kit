//! Seasonal decomposition of time series.
//!
//! Supports additive and multiplicative models using moving-average
//! trend extraction followed by seasonal averaging.

use super::error::{Result, TsError};

/// Decomposition model type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecomposeModel {
    /// The series is trend + seasonal + residual.
    Additive,
    /// The series is trend * seasonal * residual.
    Multiplicative,
}

/// Result of seasonal decomposition.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DecomposeResult {
    /// The input series.
    pub observed: Vec<f64>,
    /// Trend component. It holds NaN where the centered moving average has no full window.
    pub trend: Vec<f64>,
    /// Seasonal component, the same pattern repeated every `period` points.
    pub seasonal: Vec<f64>,
    /// Residual component. It holds NaN where the trend is NaN.
    pub residual: Vec<f64>,
    /// The model used for the decomposition.
    pub model: DecomposeModel,
    /// The seasonal period.
    pub period: usize,
}

/// Perform classical seasonal decomposition.
///
/// `period` is the seasonal period (e.g. 12 for monthly data with yearly cycle).
/// Uses centered moving average for trend extraction.
///
/// A NaN in `data` is a missing value. The trend and the residual are NaN at each point whose
/// window has it, and the seasonal component is the mean of the other points. A place in the
/// period without such a point has the seasonal component NaN, and the mean of the component is
/// the mean of the other places.
///
/// # Errors
///
/// - [`TsError::InvalidParameter`] when `period` is less than 2, when a value is infinite, and
///   when a multiplicative model gets a value that is 0 or less: such a model has no meaning
///   for it.
/// - [`TsError::InsufficientData`] when `data` has fewer than two periods.
pub fn seasonal_decompose(
    data: &[f64],
    period: usize,
    model: DecomposeModel,
) -> Result<DecomposeResult> {
    let n = data.len();
    if period < 2 {
        return Err(TsError::InvalidParameter("period must be >= 2".into()));
    }
    // A huge `period` saturates, so the check still fails.
    let need = period.saturating_mul(2);
    if n < need {
        return Err(TsError::InsufficientData { need, got: n });
    }
    if data.iter().any(|x| x.is_infinite()) {
        return Err(TsError::InvalidParameter(
            "the data must not hold an infinite value".into(),
        ));
    }
    if model == DecomposeModel::Multiplicative && data.iter().any(|&x| x <= 0.0) {
        return Err(TsError::InvalidParameter(
            "multiplicative seasonality requires positive data".into(),
        ));
    }
    Ok(decompose(data, period, model))
}

/// The decomposition of data that [`seasonal_decompose`] has checked.
fn decompose(data: &[f64], period: usize, model: DecomposeModel) -> DecomposeResult {
    let n = data.len();

    // Step 1: Extract trend via centered moving average
    let trend = centered_moving_average(data, period);

    // Step 2: Detrend
    let detrended = detrend(data, &trend, model);

    // Step 3: Compute seasonal component by averaging each position within period
    let seasonal_pattern = compute_seasonal_pattern(&detrended, period, model);

    // Tile the seasonal pattern across the full length
    let seasonal: Vec<f64> = (0..n).map(|i| seasonal_pattern[i % period]).collect();

    // Step 4: Compute residual
    let residual = compute_residual(data, &trend, &seasonal, model);

    DecomposeResult {
        observed: data.to_vec(),
        trend,
        seasonal,
        residual,
        model,
        period,
    }
}

/// Centered moving average for trend extraction.
///
/// For even period, uses a 2×period moving average (convolution).
fn centered_moving_average(data: &[f64], period: usize) -> Vec<f64> {
    let n = data.len();
    let mut trend = vec![f64::NAN; n];

    if period % 2 == 1 {
        // Odd period: simple centered MA
        let half = period / 2;
        for i in half..n - half {
            let sum: f64 = data[i - half..=i + half].iter().sum();
            trend[i] = sum / period as f64;
        }
    } else {
        // Even period: 2-step MA (first period-MA, then 2-MA to center)
        let half = period / 2;
        // First pass: period-MA
        let mut ma1 = vec![f64::NAN; n];
        for i in 0..n - period + 1 {
            let sum: f64 = data[i..i + period].iter().sum();
            ma1[i + half] = sum / period as f64;
        }
        // Second pass: 2-MA to center
        for i in 0..n - 1 {
            if !ma1[i].is_nan() && !ma1[i + 1].is_nan() {
                trend[i] = (ma1[i] + ma1[i + 1]) / 2.0;
            }
        }
    }

    trend
}

/// Remove trend from data.
fn detrend(data: &[f64], trend: &[f64], model: DecomposeModel) -> Vec<f64> {
    data.iter()
        .zip(trend.iter())
        .map(|(&d, &t)| {
            if t.is_nan() {
                f64::NAN
            } else {
                match model {
                    DecomposeModel::Additive => d - t,
                    DecomposeModel::Multiplicative => {
                        if t == 0.0 {
                            f64::NAN
                        } else {
                            d / t
                        }
                    }
                }
            }
        })
        .collect()
}

/// Average the detrended values at each position within the period.
fn compute_seasonal_pattern(detrended: &[f64], period: usize, model: DecomposeModel) -> Vec<f64> {
    let mut sums = vec![0.0; period];
    let mut counts = vec![0usize; period];

    for (i, &val) in detrended.iter().enumerate() {
        if !val.is_nan() {
            sums[i % period] += val;
            counts[i % period] += 1;
        }
    }

    let mut pattern: Vec<f64> = sums
        .iter()
        .zip(counts.iter())
        .map(|(&s, &c)| if c > 0 { s / c as f64 } else { f64::NAN })
        .collect();
    let known: Vec<f64> = pattern.iter().copied().filter(|v| !v.is_nan()).collect();
    let mean = known.iter().sum::<f64>() / known.len() as f64;

    // Normalize: additive → zero-mean, multiplicative → mean = 1
    match model {
        DecomposeModel::Additive => {
            for v in &mut pattern {
                *v -= mean;
            }
        }
        DecomposeModel::Multiplicative => {
            for v in &mut pattern {
                *v /= mean;
            }
        }
    }

    pattern
}

/// Compute residual = observed - trend - seasonal (additive)
///                  or observed / (trend * seasonal) (multiplicative).
fn compute_residual(
    data: &[f64],
    trend: &[f64],
    seasonal: &[f64],
    model: DecomposeModel,
) -> Vec<f64> {
    data.iter()
        .zip(trend.iter())
        .zip(seasonal.iter())
        .map(|((&d, &t), &s)| {
            if t.is_nan() {
                f64::NAN
            } else {
                match model {
                    DecomposeModel::Additive => d - t - s,
                    DecomposeModel::Multiplicative => {
                        let ts = t * s;
                        if ts == 0.0 {
                            f64::NAN
                        } else {
                            d / ts
                        }
                    }
                }
            }
        })
        .collect()
}

impl DecomposeResult {
    /// Computes the strength of the trend: `1 - Var(residual) / Var(trend + residual)`
    /// (additive), or `1 - Var(residual) / Var(trend * residual)` (multiplicative).
    ///
    /// This is the published definition (Wang, Smith and Hyndman 2006).
    /// NaN values are skipped. The result is at least 0. It is 0 when the variance is zero
    /// relative to the size of the values, so the result does not depend on the scale of the data.
    pub fn trend_strength(&self) -> f64 {
        let trend_plus_residual: Vec<f64> = self
            .trend
            .iter()
            .zip(self.residual.iter())
            .filter(|(t, r)| !t.is_nan() && !r.is_nan())
            .map(|(&t, &r)| match self.model {
                DecomposeModel::Additive => t + r,
                DecomposeModel::Multiplicative => t * r,
            })
            .collect();

        let residual_clean: Vec<f64> = self
            .residual
            .iter()
            .filter(|r| !r.is_nan())
            .copied()
            .collect();

        let var_r = variance(&residual_clean);
        let var_d = variance(&trend_plus_residual);

        if is_flat(&trend_plus_residual, var_d) {
            0.0
        } else {
            (1.0 - var_r / var_d).max(0.0)
        }
    }

    /// Computes the strength of the seasonality: `1 - Var(residual) / Var(residual + seasonal)`
    /// (additive), or the same with `residual * seasonal` (multiplicative).
    ///
    /// NaN residuals are skipped. The result is at least 0. It is 0 when the variance is zero
    /// relative to the size of the values, so the result does not depend on the scale of the data.
    pub fn seasonal_strength(&self) -> f64 {
        let resid_plus_seasonal: Vec<f64> = self
            .residual
            .iter()
            .zip(self.seasonal.iter())
            .filter(|(r, _)| !r.is_nan())
            .map(|(&r, &s)| match self.model {
                DecomposeModel::Additive => r + s,
                DecomposeModel::Multiplicative => r * s,
            })
            .collect();

        let residual_clean: Vec<f64> = self
            .residual
            .iter()
            .filter(|r| !r.is_nan())
            .copied()
            .collect();

        let var_r = variance(&residual_clean);
        let var_rs = variance(&resid_plus_seasonal);

        if is_flat(&resid_plus_seasonal, var_rs) {
            0.0
        } else {
            (1.0 - var_r / var_rs).max(0.0)
        }
    }
}

/// True when `var` (the variance of `data`) is zero up to rounding, relative to
/// the mean square of `data`. The test does not depend on the scale of `data`.
fn is_flat(data: &[f64], var: f64) -> bool {
    // Scale by the largest absolute value, so the squares cannot overflow.
    let scale = data.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if scale == 0.0 {
        return true;
    }
    let mean_sq = data.iter().map(|x| (x / scale).powi(2)).sum::<f64>() / data.len() as f64;
    // Same test as `var <= 1e-24 * mean_sq`, on the standard deviation.
    var.sqrt() / scale <= 1e-12 * mean_sq.sqrt()
}

fn variance(data: &[f64]) -> f64 {
    if data.len() < 2 {
        return 0.0;
    }
    // The deviations are from the exact mean (#1713).
    let (mean, rest) = crate::mean::mean_and_rest(data);
    let squares = data.iter().map(|x| (x - mean - rest).powi(2));
    squares.sum::<f64>() / data.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplicative_decompose_does_not_depend_on_the_scale() {
        let base = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0];
        let big = seasonal_decompose(&base, 2, DecomposeModel::Multiplicative).unwrap();
        let small_data: Vec<f64> = base.iter().map(|v| v * 1e-16).collect();
        let small = seasonal_decompose(&small_data, 2, DecomposeModel::Multiplicative).unwrap();
        assert!((small.seasonal[0] - 2.0 / 3.0).abs() < 1e-12);
        for (a, b) in big.seasonal.iter().zip(&small.seasonal) {
            assert!((a - b).abs() < 1e-12);
        }
        for (a, b) in big.residual.iter().zip(&small.residual) {
            assert!(a.is_nan() && b.is_nan() || (a - b).abs() < 1e-12);
        }
    }

    /// statsmodels gives an error for a value that is not finite.
    #[test]
    fn an_infinite_value_is_an_error() {
        for value in [f64::INFINITY, f64::NEG_INFINITY] {
            for model in [DecomposeModel::Additive, DecomposeModel::Multiplicative] {
                let error = seasonal_decompose(&[1.0, 2.0, value, 2.0], 2, model).unwrap_err();
                assert!(error.to_string().contains("infinite"), "{error}");
            }
        }
    }

    /// statsmodels: `ValueError: Multiplicative seasonality is not appropriate for zero and
    /// negative values`.
    #[test]
    fn multiplicative_decompose_needs_positive_data() {
        for bad in [0.0, -1.0] {
            let mut data = vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0];
            data[3] = bad;
            let error = seasonal_decompose(&data, 2, DecomposeModel::Multiplicative).unwrap_err();
            assert!(matches!(error, TsError::InvalidParameter(_)), "{error}");
            assert!(seasonal_decompose(&data, 2, DecomposeModel::Additive).is_ok());
        }
    }

    #[test]
    fn seasonal_decompose_returns_an_error_for_a_huge_period() {
        let data = vec![1.0; 10];
        let r = seasonal_decompose(&data, 1usize << 63, DecomposeModel::Additive);
        assert!(r.is_err());
    }

    fn make_seasonal_data(n: usize, period: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let trend = i as f64 * 0.5;
                let seasonal = (2.0 * std::f64::consts::PI * i as f64 / period as f64).sin() * 10.0;
                trend + seasonal + 100.0
            })
            .collect()
    }

    #[test]
    fn test_additive_decompose() {
        let data = make_seasonal_data(120, 12);
        let result = seasonal_decompose(&data, 12, DecomposeModel::Additive).unwrap();
        assert_eq!(result.observed.len(), 120);
        assert_eq!(result.trend.len(), 120);
        assert_eq!(result.seasonal.len(), 120);
        assert_eq!(result.residual.len(), 120);
        // Seasonal component should repeat with period 12
        for i in 12..108 {
            let diff = (result.seasonal[i] - result.seasonal[i % 12]).abs();
            assert!(
                diff < 1e-10,
                "seasonal not periodic at i={}: diff={}",
                i,
                diff
            );
        }
    }

    #[test]
    fn test_multiplicative_decompose() {
        let data: Vec<f64> = (0..60)
            .map(|i| {
                let trend = 100.0 + i as f64;
                let seasonal = 1.0 + 0.1 * (2.0 * std::f64::consts::PI * i as f64 / 12.0).sin();
                trend * seasonal
            })
            .collect();
        let result = seasonal_decompose(&data, 12, DecomposeModel::Multiplicative).unwrap();
        assert_eq!(result.model, DecomposeModel::Multiplicative);
        // Seasonal should be close to multiplicative factors (around 1.0)
        let mid = result.seasonal[30];
        assert!(mid > 0.5 && mid < 1.5);
    }

    #[test]
    fn test_trend_strength() {
        let data = make_seasonal_data(120, 12);
        let result = seasonal_decompose(&data, 12, DecomposeModel::Additive).unwrap();
        let ts = result.trend_strength();
        assert!(ts > 0.0 && ts <= 1.0);
    }

    #[test]
    fn test_seasonal_strength() {
        let data = make_seasonal_data(120, 12);
        let result = seasonal_decompose(&data, 12, DecomposeModel::Additive).unwrap();
        let ss = result.seasonal_strength();
        assert!(
            ss > 0.5,
            "seasonal_strength={} should be > 0.5 for strong seasonal data",
            ss
        );
    }

    #[test]
    fn test_insufficient_data() {
        assert!(seasonal_decompose(&[1.0, 2.0, 3.0], 4, DecomposeModel::Additive).is_err());
    }

    #[test]
    fn test_invalid_period() {
        assert!(seasonal_decompose(&[1.0; 20], 1, DecomposeModel::Additive).is_err());
    }

    /// A place in the period without data is NaN and does not change the other places (#1688).
    #[test]
    fn a_place_without_data_does_not_change_the_other_places() {
        let shape = [0.8, 1.3, 0.9, 1.0];
        for model in [DecomposeModel::Additive, DecomposeModel::Multiplicative] {
            let mut data: Vec<f64> = (0..12)
                .map(|i| match model {
                    DecomposeModel::Additive => 10.0 + shape[i % 4],
                    DecomposeModel::Multiplicative => 10.0 * shape[i % 4],
                })
                .collect();
            let full = seasonal_decompose(&data, 4, model).unwrap();
            // The windows of the points 4 to 8 have this value. Only 2, 3 and 9 are left.
            data[6] = f64::NAN;
            let cut = seasonal_decompose(&data, 4, model).unwrap();
            assert!(cut.seasonal[0].is_nan() && cut.seasonal[8].is_nan());
            assert!(cut.residual[8].is_nan());
            for (a, b) in [(1, 2), (2, 3)] {
                let step = |r: &DecomposeResult| match model {
                    DecomposeModel::Additive => r.seasonal[a] - r.seasonal[b],
                    DecomposeModel::Multiplicative => r.seasonal[a] / r.seasonal[b],
                };
                assert!((step(&cut) - step(&full)).abs() < 1e-12);
            }
            let mean = cut.seasonal[1..4].iter().sum::<f64>() / 3.0;
            let want = f64::from(model == DecomposeModel::Multiplicative);
            assert!((mean - want).abs() < 1e-12, "{model:?}: {mean}");
        }
    }

    #[test]
    fn multiplicative_decompose_of_zero_series_gives_nan_not_infinity() {
        // The trend of an all-zero series is 0 where it exists (index 1 and 2
        // for period 2), so detrending and the residual divide by zero. The
        // functions return NaN there. No place in the period has a value, so the
        // seasonal pattern is NaN too.
        let result = decompose(&[0.0; 4], 2, DecomposeModel::Multiplicative);
        assert!(result.trend[0].is_nan());
        assert_eq!(result.trend[1], 0.0);
        assert_eq!(result.trend[2], 0.0);
        assert!(result.trend[3].is_nan());
        assert!(result.seasonal.iter().all(|s| s.is_nan()));
        assert!(result.residual.iter().all(|r| r.is_nan()));
    }

    /// The trend is 0 at one place, and the seasonal part of that place comes from another period.
    #[test]
    fn a_zero_trend_gives_a_nan_residual_not_infinity() {
        let data = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0];
        let result = decompose(&data, 2, DecomposeModel::Multiplicative);
        assert_eq!(result.trend[4], 0.0);
        assert!(result.seasonal[4] > 0.0);
        assert!(result.residual[4].is_nan());
    }

    #[test]
    fn strengths_do_not_depend_on_the_scale_of_the_data() {
        let season = [0.5, -0.3, 0.1, -0.3];
        let data: Vec<f64> = (0..24).map(|i| i as f64 + season[i % 4]).collect();
        let small: Vec<f64> = data.iter().map(|x| x * 1e-9).collect();
        let a = seasonal_decompose(&data, 4, DecomposeModel::Additive).unwrap();
        let b = seasonal_decompose(&small, 4, DecomposeModel::Additive).unwrap();
        assert!(a.trend_strength() > 0.9);
        assert!((a.trend_strength() - b.trend_strength()).abs() < 1e-6);
        assert!(a.seasonal_strength() > 0.0);
        assert!((a.seasonal_strength() - b.seasonal_strength()).abs() < 1e-6);
        let large: Vec<f64> = (0..24)
            .map(|i| 2e154 + 1e150 * (i as f64 + season[i % 4]))
            .collect();
        let c = seasonal_decompose(&large, 4, DecomposeModel::Additive).unwrap();
        assert!(c.trend_strength() > 0.9);
    }

    #[test]
    fn strengths_are_zero_when_no_valid_residual_exists() {
        let result = decompose(&[0.0; 4], 2, DecomposeModel::Multiplicative);
        assert_eq!(result.trend_strength(), 0.0);
        assert_eq!(result.seasonal_strength(), 0.0);
    }

    /// The variance is that of the exact mean, also for values far from 0 (#1713).
    #[test]
    fn variance_of_values_far_from_zero_is_exact() {
        let x = 1.7e18;
        let got = variance(&[x, x + 256.0, x + 256.0]);
        let want = 2.0 / 9.0 * 256.0 * 256.0;
        assert!(((got - want) / want).abs() < 1e-12, "{got}");
    }

    #[test]
    fn variance_of_fewer_than_two_values_is_zero() {
        assert_eq!(variance(&[]), 0.0);
        assert_eq!(variance(&[5.0]), 0.0);
        // Population variance of [1, 3] is 1.
        assert!((variance(&[1.0, 3.0]) - 1.0).abs() < 1e-12);
    }
}
