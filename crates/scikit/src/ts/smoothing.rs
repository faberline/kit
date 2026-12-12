//! Exponential smoothing methods.
//!
//! - Simple Exponential Smoothing (SES)
//! - Double Exponential Smoothing (Holt's linear trend)
//! - Triple Exponential Smoothing (Holt-Winters, additive & multiplicative)

use super::error::{Result, TsError};

// ============================================================================
// Simple Exponential Smoothing
// ============================================================================

/// Simple exponential smoothing result.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SesResult {
    /// One-step prediction of each input point from the points before it, same length as
    /// the data, as `fittedvalues` of statsmodels. The first value is the first data point.
    /// `data[i] - fitted[i]` is the error of the prediction. For the smoothed series
    /// itself, use [`ewma`](crate::ts::ewma).
    pub fitted: Vec<f64>,
    /// The smoothing factor used.
    pub alpha: f64,
    /// Final level. [`SesResult::forecast`] repeats it.
    pub level: f64,
}

/// Simple exponential smoothing.
///
/// `alpha` ∈ (0, 1] controls the smoothing. Higher = more reactive.
///
/// # Errors
///
/// Returns an error if `alpha` is outside `[0, 1]` or if `data` is empty.
///
/// # Examples
///
/// ```
/// use scikit::ts::ses;
///
/// let r = ses(&[10.0, 20.0, 30.0], 0.5).unwrap();
/// assert_eq!(r.fitted.len(), 3);
/// // level: 10 -> 15 -> 22.5. Each fitted value is the level before its point.
/// assert_eq!(r.fitted, [10.0, 10.0, 15.0]);
/// assert!((r.level - 22.5).abs() < 1e-12);
/// assert_eq!(r.forecast(2), vec![r.level, r.level]);
/// ```
pub fn ses(data: &[f64], alpha: f64) -> Result<SesResult> {
    validate_alpha(alpha, "alpha")?;
    if data.is_empty() {
        return Err(TsError::InsufficientData { need: 1, got: 0 });
    }

    let mut fitted = Vec::with_capacity(data.len());
    let mut level = data[0];
    fitted.push(level);

    for &x in &data[1..] {
        fitted.push(level);
        level = alpha * x + (1.0 - alpha) * level;
    }

    Ok(SesResult {
        fitted,
        alpha,
        level,
    })
}

impl SesResult {
    /// Forecast `h` steps ahead (flat forecast for SES).
    ///
    /// # Panics
    ///
    /// Panics with `capacity overflow` if the `h` values would be larger than
    /// `isize::MAX` bytes, for example `h = usize::MAX`. If they are smaller
    /// than that but the allocator cannot provide the memory, the process
    /// aborts instead of panicking.
    pub fn forecast(&self, h: usize) -> Vec<f64> {
        vec![self.level; h]
    }
}

// ============================================================================
// Holt's Linear Trend (Double Exponential Smoothing)
// ============================================================================

/// Result of Holt's linear trend method.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct HoltResult {
    /// One-step prediction of each input point from the points before it (the level plus
    /// the trend), same length as the data. The first value is the first data point. The
    /// start trend is `data[1] - data[0]`, so the second value is `data[1]`.
    pub fitted: Vec<f64>,
    /// The level smoothing factor used.
    pub alpha: f64,
    /// The trend smoothing factor used.
    pub beta: f64,
    /// Final level.
    pub level: f64,
    /// Final trend (change per step).
    pub trend: f64,
}

/// Holt's linear trend method (double exponential smoothing).
///
/// - `alpha` controls level smoothing
/// - `beta` controls trend smoothing
pub fn holt(data: &[f64], alpha: f64, beta: f64) -> Result<HoltResult> {
    validate_alpha(alpha, "alpha")?;
    validate_alpha(beta, "beta")?;
    if data.len() < 2 {
        return Err(TsError::InsufficientData {
            need: 2,
            got: data.len(),
        });
    }

    let mut level = data[0];
    let mut trend = data[1] - data[0];
    let mut fitted = Vec::with_capacity(data.len());
    fitted.push(level);

    for &x in &data[1..] {
        fitted.push(level + trend);
        let prev_level = level;
        level = alpha * x + (1.0 - alpha) * (prev_level + trend);
        trend = beta * (level - prev_level) + (1.0 - beta) * trend;
    }

    Ok(HoltResult {
        fitted,
        alpha,
        beta,
        level,
        trend,
    })
}

impl HoltResult {
    /// Forecast `h` steps ahead using linear extrapolation.
    ///
    /// # Panics
    ///
    /// Panics with `capacity overflow` if the `h` values would be larger than
    /// `isize::MAX` bytes, for example `h = usize::MAX`. If they are smaller
    /// than that but the allocator cannot provide the memory, the process
    /// aborts instead of panicking.
    pub fn forecast(&self, h: usize) -> Vec<f64> {
        (1..=h)
            .map(|i| self.level + self.trend * i as f64)
            .collect()
    }
}

// ============================================================================
// Holt-Winters (Triple Exponential Smoothing)
// ============================================================================

/// Holt-Winters seasonal model type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HwSeasonal {
    /// Seasonal effect is added to the level and trend.
    Additive,
    /// Seasonal effect multiplies the level and trend. The data must be positive.
    Multiplicative,
}

/// Holt-Winters parameters.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct HoltWintersParams {
    /// Level smoothing factor, in `[0, 1]`.
    pub alpha: f64,
    /// Trend smoothing factor, in `[0, 1]`.
    pub beta: f64,
    /// Seasonal smoothing factor, in `[0, 1]`.
    pub gamma: f64,
    /// Seasonal period, at least 2.
    pub period: usize,
    /// Additive or multiplicative seasonality.
    pub seasonal: HwSeasonal,
}

impl HoltWintersParams {
    /// Build parameters from the three smoothing factors, the seasonal
    /// period and the seasonal model. The type has no default because the
    /// period depends on the data.
    pub fn new(alpha: f64, beta: f64, gamma: f64, period: usize, seasonal: HwSeasonal) -> Self {
        Self {
            alpha,
            beta,
            gamma,
            period,
            seasonal,
        }
    }

    /// Set [`Self::alpha`].
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set [`Self::beta`].
    pub fn with_beta(mut self, beta: f64) -> Self {
        self.beta = beta;
        self
    }

    /// Set [`Self::gamma`].
    pub fn with_gamma(mut self, gamma: f64) -> Self {
        self.gamma = gamma;
        self
    }

    /// Set [`Self::period`].
    pub fn with_period(mut self, period: usize) -> Self {
        self.period = period;
        self
    }

    /// Set [`Self::seasonal`].
    pub fn with_seasonal(mut self, seasonal: HwSeasonal) -> Self {
        self.seasonal = seasonal;
        self
    }
}

/// Result of Holt-Winters smoothing.
///
/// The fields are private, so a caller cannot make them disagree. Read them
/// with [`fitted`](Self::fitted), [`params`](Self::params),
/// [`level`](Self::level), [`trend`](Self::trend) and
/// [`seasonal_components`](Self::seasonal_components).
///
/// ```compile_fail
/// use scikit::ts::{holt_winters, HoltWintersParams, HwSeasonal};
/// let data: Vec<f64> = (0..16).map(|i| 10.0 + (i % 4) as f64).collect();
/// let params = HoltWintersParams::new(0.5, 0.5, 0.5, 4, HwSeasonal::Additive);
/// let mut r = holt_winters(&data, &params).unwrap();
/// r.params = HoltWintersParams::new(0.5, 0.5, 0.5, 0, HwSeasonal::Additive);
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct HoltWintersResult {
    fitted: Vec<f64>,
    params: HoltWintersParams,
    level: f64,
    trend: f64,
    seasonal_components: Vec<f64>,
}

/// Holt-Winters triple exponential smoothing.
pub fn holt_winters(data: &[f64], params: &HoltWintersParams) -> Result<HoltWintersResult> {
    validate_alpha(params.alpha, "alpha")?;
    validate_alpha(params.beta, "beta")?;
    validate_alpha(params.gamma, "gamma")?;

    let period = params.period;
    if period < 2 {
        return Err(TsError::InvalidParameter("period must be >= 2".into()));
    }
    // A huge `period` saturates, so the check still fails.
    let need = period.saturating_mul(2);
    if data.len() < need {
        return Err(TsError::InsufficientData {
            need,
            got: data.len(),
        });
    }

    match params.seasonal {
        HwSeasonal::Additive => hw_additive(data, params),
        HwSeasonal::Multiplicative => hw_multiplicative(data, params),
    }
}

fn hw_additive(data: &[f64], params: &HoltWintersParams) -> Result<HoltWintersResult> {
    let n = data.len();
    let m = params.period;
    let (alpha, beta, gamma) = (params.alpha, params.beta, params.gamma);

    // Initialize level and trend from first two periods
    let first_season_avg: f64 = data[..m].iter().sum::<f64>() / m as f64;
    let second_season_avg: f64 = data[m..2 * m].iter().sum::<f64>() / m as f64;
    let mut level = first_season_avg;
    let mut trend = (second_season_avg - first_season_avg) / m as f64;

    // Initialize seasonal components from first period
    let mut seasonal: Vec<f64> = (0..m).map(|i| data[i] - first_season_avg).collect();

    let mut fitted = Vec::with_capacity(n);
    // The start state is the state at the first point.
    fitted.push(level + seasonal[0]);

    for (i, &x) in data.iter().enumerate().skip(1) {
        let prev_level = level;
        let s_idx = i % m;
        fitted.push(level + trend + seasonal[s_idx]);

        level = alpha * (x - seasonal[s_idx]) + (1.0 - alpha) * (prev_level + trend);
        trend = beta * (level - prev_level) + (1.0 - beta) * trend;
        seasonal[s_idx] = gamma * (x - level) + (1.0 - gamma) * seasonal[s_idx];
    }

    Ok(HoltWintersResult {
        fitted,
        params: params.clone(),
        level,
        trend,
        seasonal_components: seasonal,
    })
}

fn hw_multiplicative(data: &[f64], params: &HoltWintersParams) -> Result<HoltWintersResult> {
    let n = data.len();
    let m = params.period;
    let (alpha, beta, gamma) = (params.alpha, params.beta, params.gamma);

    // Check for zeros/negatives (multiplicative needs positive data)
    if data.iter().any(|&x| x <= 0.0) {
        return Err(TsError::InvalidParameter(
            "multiplicative seasonality requires positive data".into(),
        ));
    }

    let first_season_avg: f64 = data[..m].iter().sum::<f64>() / m as f64;
    let second_season_avg: f64 = data[m..2 * m].iter().sum::<f64>() / m as f64;
    let mut level = first_season_avg;
    let mut trend = (second_season_avg - first_season_avg) / m as f64;

    // Initialize seasonal as ratios
    let mut seasonal: Vec<f64> = (0..m).map(|i| data[i] / first_season_avg).collect();

    let mut fitted = Vec::with_capacity(n);
    fitted.push(level * seasonal[0]);

    for (i, &x) in data.iter().enumerate().skip(1) {
        let prev_level = level;
        let s_idx = i % m;
        fitted.push((level + trend) * seasonal[s_idx]);

        level = alpha * (x / seasonal[s_idx]) + (1.0 - alpha) * (prev_level + trend);
        trend = beta * (level - prev_level) + (1.0 - beta) * trend;
        seasonal[s_idx] = gamma * (x / level) + (1.0 - gamma) * seasonal[s_idx];
    }

    Ok(HoltWintersResult {
        fitted,
        params: params.clone(),
        level,
        trend,
        seasonal_components: seasonal,
    })
}

impl HoltWintersResult {
    /// One-step prediction of each input point from the points before it, same length as
    /// the data. The first value is the first data point. The start state comes from the
    /// first two periods, so the values of these periods are not true forecasts.
    pub fn fitted(&self) -> &[f64] {
        &self.fitted
    }

    /// The parameters used.
    pub fn params(&self) -> &HoltWintersParams {
        &self.params
    }

    /// Final level.
    pub fn level(&self) -> f64 {
        self.level
    }

    /// Final trend (change per step).
    pub fn trend(&self) -> f64 {
        self.trend
    }

    /// Final seasonal components, `period` values. Value `k` is for the points `k`,
    /// `k + period`, `k + 2 * period` and so on.
    pub fn seasonal_components(&self) -> &[f64] {
        &self.seasonal_components
    }

    /// Forecast `h` steps ahead.
    ///
    /// # Panics
    ///
    /// Panics with `capacity overflow` if the `h` values would be larger than
    /// `isize::MAX` bytes, for example `h = usize::MAX`. If they are smaller
    /// than that but the allocator cannot provide the memory, the process
    /// aborts instead of panicking.
    pub fn forecast(&self, h: usize) -> Vec<f64> {
        let m = self.params.period;
        (1..=h)
            .map(|i| {
                let s = self.seasonal_components[(self.fitted.len() + i - 1) % m];
                let base = self.level + self.trend * i as f64;
                match self.params.seasonal {
                    HwSeasonal::Additive => base + s,
                    HwSeasonal::Multiplicative => base * s,
                }
            })
            .collect()
    }
}

fn validate_alpha(val: f64, name: &str) -> Result<()> {
    if !(0.0..=1.0).contains(&val) {
        Err(TsError::InvalidParameter(format!(
            "{} must be in [0, 1], got {}",
            name, val
        )))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "capacity overflow")]
    fn ses_forecast_panics_for_a_huge_horizon() {
        ses(&[1.0, 2.0], 0.5).unwrap().forecast(usize::MAX);
    }

    #[test]
    #[should_panic(expected = "capacity overflow")]
    fn holt_forecast_panics_for_a_huge_horizon() {
        holt(&[1.0, 2.0, 3.0], 0.5, 0.5)
            .unwrap()
            .forecast(usize::MAX);
    }

    #[test]
    #[should_panic(expected = "capacity overflow")]
    fn holt_winters_forecast_panics_for_a_huge_horizon() {
        let params = HoltWintersParams::new(0.5, 0.5, 0.5, 2, HwSeasonal::Additive);
        let data: Vec<f64> = (0..12).map(|i| i as f64 + (i % 2) as f64).collect();
        holt_winters(&data, &params).unwrap().forecast(usize::MAX);
    }

    #[test]
    fn holt_winters_returns_an_error_for_a_huge_period() {
        let data = vec![1.0; 10];
        for seasonal in [HwSeasonal::Additive, HwSeasonal::Multiplicative] {
            let params = HoltWintersParams::new(0.5, 0.5, 0.5, 1usize << 63, seasonal);
            assert!(holt_winters(&data, &params).is_err());
        }
    }

    #[test]
    fn test_ses_basic() {
        let data = vec![10.0, 12.0, 13.0, 14.0, 15.0];
        let result = ses(&data, 0.3).unwrap();
        assert_eq!(result.fitted.len(), 5);
        assert!((result.fitted[0] - 10.0).abs() < 1e-10);
    }

    /// A fitted value is the forecast that the points before it give.
    #[test]
    fn a_fitted_value_is_the_forecast_from_the_points_before_it() {
        let y: Vec<f64> = (0..30)
            .map(|i| 20.0 + 0.4 * i as f64 + [3.0, -1.0, 2.5, -4.0][i % 4] + (i * i % 7) as f64)
            .collect();
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} and {b}");
        let one = |n: usize| ses(&y[..n], 0.3).unwrap().forecast(1)[0];
        let two = |n: usize| holt(&y[..n], 0.3, 0.2).unwrap().forecast(1)[0];
        let (a, b) = (ses(&y, 0.3).unwrap(), holt(&y, 0.3, 0.2).unwrap());
        assert_eq!((a.fitted[0], b.fitted[0]), (y[0], y[0]));
        for i in 2..y.len() {
            close(a.fitted[i], one(i));
            close(b.fitted[i], two(i));
        }
        for seasonal in [HwSeasonal::Additive, HwSeasonal::Multiplicative] {
            let params = HoltWintersParams::new(0.3, 0.2, 0.4, 4, seasonal);
            let all = holt_winters(&y, &params).unwrap();
            assert_eq!(all.fitted().len(), y.len());
            close(all.fitted()[0], y[0]);
            for i in 8..y.len() {
                let before = holt_winters(&y[..i], &params).unwrap();
                close(all.fitted()[i], before.forecast(1)[0]);
            }
        }
    }

    #[test]
    fn test_ses_forecast() {
        let data = vec![10.0, 12.0, 14.0, 16.0];
        let result = ses(&data, 0.5).unwrap();
        let fc = result.forecast(3);
        assert_eq!(fc.len(), 3);
        // All forecasts should be the same (flat)
        assert!((fc[0] - fc[1]).abs() < 1e-10);
    }

    #[test]
    fn test_holt_trend() {
        let data: Vec<f64> = (0..20).map(|i| 10.0 + 2.0 * i as f64).collect();
        let result = holt(&data, 0.8, 0.2).unwrap();
        let fc = result.forecast(3);
        // Forecast should continue the upward trend
        assert!(fc[0] > data[19]);
        assert!(fc[1] > fc[0]);
    }

    #[test]
    fn test_holt_winters_additive() {
        let data: Vec<f64> = (0..48)
            .map(|i| {
                100.0 + i as f64 * 0.5 + 10.0 * (2.0 * std::f64::consts::PI * i as f64 / 12.0).sin()
            })
            .collect();
        let params = HoltWintersParams {
            alpha: 0.3,
            beta: 0.1,
            gamma: 0.3,
            period: 12,
            seasonal: HwSeasonal::Additive,
        };
        let result = holt_winters(&data, &params).unwrap();
        assert_eq!(result.fitted.len(), 48);
        let fc = result.forecast(12);
        assert_eq!(fc.len(), 12);
    }

    #[test]
    fn test_holt_winters_getters() {
        let data: Vec<f64> = (0..16).map(|i| 10.0 + (i % 4) as f64).collect();
        let params = HoltWintersParams::new(0.5, 0.5, 0.5, 4, HwSeasonal::Additive);
        let r = holt_winters(&data, &params).unwrap();
        assert_eq!(r.fitted().len(), 16);
        assert_eq!(r.params().period, 4);
        assert_eq!(r.seasonal_components().len(), 4);
        assert!(r.level().is_finite());
        assert!(r.trend().is_finite());
        assert_eq!(r.forecast(4).len(), 4);
    }

    #[test]
    fn test_holt_winters_multiplicative() {
        let data: Vec<f64> = (0..48)
            .map(|i| {
                let trend = 100.0 + i as f64;
                let seasonal = 1.0 + 0.2 * (2.0 * std::f64::consts::PI * i as f64 / 12.0).sin();
                trend * seasonal
            })
            .collect();
        let params = HoltWintersParams {
            alpha: 0.3,
            beta: 0.1,
            gamma: 0.3,
            period: 12,
            seasonal: HwSeasonal::Multiplicative,
        };
        let result = holt_winters(&data, &params).unwrap();
        assert_eq!(result.fitted.len(), 48);
    }

    #[test]
    fn test_invalid_alpha() {
        assert!(ses(&[1.0], 1.5).is_err());
        assert!(ses(&[1.0], -0.1).is_err());
    }

    #[test]
    fn test_insufficient_data_ses() {
        assert!(ses(&[], 0.5).is_err());
    }

    #[test]
    fn test_insufficient_data_holt() {
        assert!(holt(&[1.0], 0.5, 0.5).is_err());
    }

    #[test]
    fn test_insufficient_data_hw() {
        let params = HoltWintersParams {
            alpha: 0.3,
            beta: 0.1,
            gamma: 0.3,
            period: 12,
            seasonal: HwSeasonal::Additive,
        };
        assert!(holt_winters(&[1.0; 10], &params).is_err());
    }

    fn hw_params(period: usize, seasonal: HwSeasonal) -> HoltWintersParams {
        HoltWintersParams {
            alpha: 0.3,
            beta: 0.1,
            gamma: 0.3,
            period,
            seasonal,
        }
    }

    #[test]
    fn holt_winters_rejects_period_below_two() {
        for period in [0, 1] {
            let err =
                holt_winters(&[1.0; 10], &hw_params(period, HwSeasonal::Additive)).unwrap_err();
            assert!(
                matches!(&err, TsError::InvalidParameter(m) if m == "period must be >= 2"),
                "unexpected error: {err:?}"
            );
        }
    }

    #[test]
    fn holt_winters_multiplicative_rejects_zero_and_negative_data() {
        for bad in [0.0, -1.0] {
            let mut data = vec![1.0; 8];
            data[5] = bad;
            let err = holt_winters(&data, &hw_params(4, HwSeasonal::Multiplicative)).unwrap_err();
            assert!(
                matches!(&err, TsError::InvalidParameter(m)
                    if m == "multiplicative seasonality requires positive data"),
                "unexpected error: {err:?}"
            );
        }
    }
}
