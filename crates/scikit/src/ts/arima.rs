//! ARIMA(p, d, q) modeling.
//!
//! - AR coefficients estimated via Yule-Walker equations (uses `NdArray::solve`)
//! - MA coefficients estimated via conditional sum of squares (CSS) optimization
//! - Differencing for the I(d) part

use super::error::{Result, TsError};

/// An ARIMA(p, d, q) model.
///
/// The fields are private, so a caller cannot make a model whose orders and
/// coefficient vectors differ in length. Read them with [`ArimaModel::p`],
/// [`ArimaModel::d`], [`ArimaModel::q`], [`ArimaModel::ar_coeffs`],
/// [`ArimaModel::ma_coeffs`] and [`ArimaModel::intercept`].
///
/// ```compile_fail
/// use scikit::ts::{ArimaModel, ArimaOrder};
///
/// let data: Vec<f64> = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
/// let mut model = ArimaModel::fit(&data, ArimaOrder::new(1, 0, 0)).unwrap();
/// model.p = 3;
/// ```
#[derive(Debug, Clone)]
pub struct ArimaModel {
    p: usize,
    d: usize,
    q: usize,
    ar_coeffs: Vec<f64>,
    ma_coeffs: Vec<f64>,
    intercept: f64,
    diff_mean: f64,
}

/// ARIMA order specification.
#[derive(Debug, Clone, Copy)]
pub struct ArimaOrder {
    /// Order of the autoregressive part.
    pub p: usize,
    /// Number of times the series is differenced.
    pub d: usize,
    /// Order of the moving-average part.
    pub q: usize,
}

impl ArimaOrder {
    /// Creates an order from `p`, `d` and `q`.
    pub fn new(p: usize, d: usize, q: usize) -> Self {
        Self { p, d, q }
    }
}

/// Reserve room for `h` more values, or return an error when `h` is too large.
fn reserve_horizon(v: &mut Vec<f64>, h: usize) -> Result<()> {
    v.try_reserve_exact(h)
        .map_err(|_| TsError::InvalidParameter("forecast horizon is too large".into()))
}

impl ArimaModel {
    /// Returns the order of the autoregressive part.
    pub fn p(&self) -> usize {
        self.p
    }

    /// Returns the number of times the series is differenced.
    pub fn d(&self) -> usize {
        self.d
    }

    /// Returns the order of the moving-average part.
    pub fn q(&self) -> usize {
        self.q
    }

    /// Returns the AR coefficients, `p` values.
    pub fn ar_coeffs(&self) -> &[f64] {
        &self.ar_coeffs
    }

    /// Returns the MA coefficients, `q` values.
    pub fn ma_coeffs(&self) -> &[f64] {
        &self.ma_coeffs
    }

    /// Returns the mean of the differenced series.
    pub fn intercept(&self) -> f64 {
        self.intercept
    }

    /// Fit an ARIMA(p,d,q) model to the data.
    ///
    /// # Errors
    ///
    /// Returns [`TsError::InsufficientData`] if `data` has fewer than `p + d + q + 2`
    /// values. Other errors come from the coefficient estimation.
    ///
    /// # Examples
    ///
    /// ```
    /// use scikit::ts::{ArimaModel, ArimaOrder};
    ///
    /// let data: Vec<f64> = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
    /// let model = ArimaModel::fit(&data, ArimaOrder::new(1, 0, 0)).unwrap();
    /// assert_eq!(model.ar_coeffs().len(), 1);
    /// assert_eq!(model.forecast(&data, 3).unwrap().len(), 3);
    /// ```
    pub fn fit(data: &[f64], order: ArimaOrder) -> Result<Self> {
        let n = data.len();
        // A huge order saturates, so the check still fails.
        let min_needed = order
            .p
            .saturating_add(order.d)
            .saturating_add(order.q)
            .saturating_add(2);
        if n < min_needed {
            return Err(TsError::InsufficientData {
                need: min_needed,
                got: n,
            });
        }

        // Step 1: Difference the series
        let diffed = difference(data, order.d);
        let mean = diffed.iter().sum::<f64>() / diffed.len() as f64;

        // Center the data
        let centered: Vec<f64> = diffed.iter().map(|x| x - mean).collect();

        // Step 2: Estimate AR coefficients via Yule-Walker
        let ar_coeffs = if order.p > 0 {
            let scale = diffed.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            yule_walker(&centered, order.p, scale)?
        } else {
            Vec::new()
        };

        // Step 3: Estimate MA coefficients via CSS
        let ma_coeffs = if order.q > 0 {
            estimate_ma_css(&centered, &ar_coeffs, order.q)?
        } else {
            Vec::new()
        };

        Ok(ArimaModel {
            p: order.p,
            d: order.d,
            q: order.q,
            ar_coeffs,
            ma_coeffs,
            intercept: mean,
            diff_mean: mean,
        })
    }

    /// One-step-ahead predictions on the training data (in-sample).
    pub fn fitted_values(&self, data: &[f64]) -> Vec<f64> {
        undifference(&self.diff_predictions(data), data, self.d)
    }

    /// One-step-ahead predictions of the d-times differenced series.
    fn diff_predictions(&self, data: &[f64]) -> Vec<f64> {
        let diffed = difference(data, self.d);
        let n = diffed.len();
        let mut preds = vec![self.diff_mean; n];
        let mut residuals = vec![0.0; n];

        let start = self.p.max(self.q);
        for t in start..n {
            let mut val = self.intercept;
            // AR part
            for j in 0..self.p {
                val += self.ar_coeffs[j] * (diffed[t - 1 - j] - self.diff_mean);
            }
            // MA part
            for j in 0..self.q {
                val += self.ma_coeffs[j] * residuals[t - 1 - j];
            }
            preds[t] = val;
            residuals[t] = diffed[t] - val;
        }
        preds
    }

    /// Forecast `h` steps ahead.
    ///
    /// # Errors
    ///
    /// Returns [`TsError::InsufficientData`] if `data` has fewer than
    /// `d + max(p, q)` values. The forecast needs that many past values.
    /// Returns [`TsError::InvalidParameter`] if `h` values do not fit in memory.
    pub fn forecast(&self, data: &[f64], h: usize) -> Result<Vec<f64>> {
        let need = self.d + self.p.max(self.q);
        if data.len() < need {
            return Err(TsError::InsufficientData {
                need,
                got: data.len(),
            });
        }
        let diffed = difference(data, self.d);
        let n = diffed.len();

        // Build residuals from in-sample
        let mut residuals = vec![0.0; n];
        let start = self.p.max(self.q);
        for t in start..n {
            let mut val = self.intercept;
            for j in 0..self.p {
                val += self.ar_coeffs[j] * (diffed[t - 1 - j] - self.diff_mean);
            }
            for j in 0..self.q {
                val += self.ma_coeffs[j] * residuals[t - 1 - j];
            }
            residuals[t] = diffed[t] - val;
        }

        // Extend series for forecasting
        let mut extended = diffed.clone();
        reserve_horizon(&mut extended, h)?;
        let mut ext_resid = residuals;
        reserve_horizon(&mut ext_resid, h)?;

        for _ in 0..h {
            let t = extended.len();
            let mut val = self.intercept;
            for j in 0..self.p {
                val += self.ar_coeffs[j] * (extended[t - 1 - j] - self.diff_mean);
            }
            for j in 0..self.q {
                if t - 1 - j < ext_resid.len() {
                    val += self.ma_coeffs[j] * ext_resid[t - 1 - j];
                }
                // Future residuals are 0 (expected value)
            }
            extended.push(val);
            ext_resid.push(0.0);
        }

        // Extract forecast portion and undifference
        let forecast_diff: Vec<f64> = extended[n..].to_vec();
        Ok(undifference_forecast(&forecast_diff, data, self.d))
    }

    /// Compute AIC for model comparison.
    ///
    /// The AIC is infinite when `data` leave no residual, that is when they
    /// hold at most `d + max(p, q)` values.
    ///
    /// AIC = n * ln(RSS/n) + 2 * k, where k = p + q + 1
    pub fn aic(&self, data: &[f64]) -> f64 {
        let diffed = difference(data, self.d);
        let fitted_diff = self.diff_predictions(data);

        let n = diffed.len();
        let start = self.p.max(self.q);
        let effective_n = n.saturating_sub(start);
        if effective_n == 0 {
            return f64::INFINITY;
        }

        let rss: f64 = (start..n)
            .map(|i| (diffed[i] - fitted_diff[i]).powi(2))
            .sum();

        let k = (self.p + self.q + 1) as f64;
        effective_n as f64 * (rss / effective_n as f64).ln() + 2.0 * k
    }
}

// ============================================================================
// Differencing
// ============================================================================

/// Apply d-th order differencing.
///
/// Each pass removes one value. The result is empty when `d >= data.len()`.
pub fn difference(data: &[f64], d: usize) -> Vec<f64> {
    let mut result = data.to_vec();
    for _ in 0..d.min(data.len()) {
        let prev = result.clone();
        result = prev.windows(2).map(|w| w[1] - w[0]).collect();
    }
    result
}

/// Undifference in-sample predictions.
///
/// `fitted[t] = pred_diff[t - d] + sum_{k=1..d} (-1)^(k+1) C(d, k) original[t - k]`
/// for `t >= d`, and `fitted[t] = original[t]` for `t < d`.
fn undifference(preds_diff: &[f64], original: &[f64], d: usize) -> Vec<f64> {
    if d == 0 {
        return preds_diff.to_vec();
    }

    // For t < d there is no prediction: use the observed level.
    let mut result: Vec<f64> = original.iter().take(d).copied().collect();
    for t in d..original.len() {
        // sum_{k=1..d} (-1)^(k+1) * C(d, k) * original[t - k]
        let mut binom = 1.0;
        let mut base = 0.0;
        for k in 1..=d {
            binom *= (d - k + 1) as f64 / k as f64;
            let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
            base += sign * binom * original[t - k];
        }
        result.push(preds_diff[t - d] + base);
    }
    result
}

/// Undifference forecast values.
fn undifference_forecast(forecast_diff: &[f64], original: &[f64], d: usize) -> Vec<f64> {
    if d == 0 {
        return forecast_diff.to_vec();
    }

    let mut result = forecast_diff.to_vec();
    for dd in 0..d {
        // Anchor: last value of the (d - 1 - dd)-th difference of the data.
        // The first pass integrates the last (d-1)-th difference, and the
        // last pass integrates back to the levels.
        let anchor = *difference(original, d - 1 - dd).last().unwrap();
        let mut prev = anchor;
        let mut undiffed = Vec::with_capacity(result.len());
        for &r in &result {
            prev += r;
            undiffed.push(prev);
        }
        result = undiffed;
    }
    result
}

// ============================================================================
// Yule-Walker AR estimation
// ============================================================================

/// Estimate AR coefficients via Yule-Walker using Durbin-Levinson recursion.
///
/// More numerically stable than solving the full Toeplitz system directly.
///
/// `scale` is the largest absolute value of the series before centering. It
/// sets the limit under which the variance is only rounding noise.
fn yule_walker(data: &[f64], p: usize, scale: f64) -> Result<Vec<f64>> {
    let n = data.len();
    if n < p + 1 {
        return Err(TsError::InsufficientData {
            need: p + 1,
            got: n,
        });
    }

    // Compute autocorrelations r(0)..r(p)
    let mean = data.iter().sum::<f64>() / n as f64;
    let centered: Vec<f64> = data.iter().map(|x| x - mean).collect();

    let mut r = vec![0.0; p + 1];
    for k in 0..=p {
        for i in 0..n - k {
            r[k] += centered[i] * centered[i + k];
        }
        r[k] /= n as f64;
    }

    if super::acf::is_constant(r[0], scale, n) {
        return Ok(vec![0.0; p]);
    }

    // Normalize to autocorrelation (r[k] / r[0])
    let acf: Vec<f64> = r.iter().map(|&x| x / r[0]).collect();

    Ok(durbin_levinson(&acf, p))
}

/// Durbin-Levinson recursion on the autocorrelations `acf[0..=p]`.
/// It stops early and returns the lower-order coefficients, padded with zeros,
/// when the denominator is near zero.
fn durbin_levinson(acf: &[f64], p: usize) -> Vec<f64> {
    let mut phi = vec![vec![0.0; p + 1]; p + 1];
    phi[1][1] = acf[1];

    for k in 2..=p {
        let num = acf[k] - (1..k).map(|j| phi[k - 1][j] * acf[k - j]).sum::<f64>();
        let den = 1.0 - (1..k).map(|j| phi[k - 1][j] * acf[j]).sum::<f64>();

        if den.abs() < 1e-15 {
            // Near-singular: return what we have so far
            let mut coeffs = vec![0.0; p];
            coeffs[..k - 1].copy_from_slice(&phi[k - 1][1..k]);
            return coeffs;
        }

        phi[k][k] = num / den;
        for j in 1..k {
            phi[k][j] = phi[k - 1][j] - phi[k][k] * phi[k - 1][k - j];
        }
    }

    (1..=p).map(|j| phi[p][j]).collect()
}

// ============================================================================
// MA estimation via Conditional Sum of Squares
// ============================================================================

/// Estimate MA coefficients using CSS (grid search + refinement).
///
/// This is a simplified approach: iterate over the residuals and
/// use gradient-free optimization.
fn estimate_ma_css(data: &[f64], ar_coeffs: &[f64], q: usize) -> Result<Vec<f64>> {
    let p = ar_coeffs.len();
    let n = data.len();
    let start = p.max(q);

    if n <= start {
        return Ok(vec![0.0; q]);
    }

    // Initial MA coefficients = 0
    let mut ma = vec![0.0; q];
    let step_sizes = [0.1, 0.01, 0.001];
    let max_iters = 100;

    for &step in &step_sizes {
        for _ in 0..max_iters {
            let base_css = compute_css(data, ar_coeffs, &ma, start);
            let mut improved = false;

            for j in 0..q {
                // Try +step
                ma[j] += step;
                let css_plus = compute_css(data, ar_coeffs, &ma, start);
                ma[j] -= step;

                // Try -step
                ma[j] -= step;
                let css_minus = compute_css(data, ar_coeffs, &ma, start);
                ma[j] += step;

                if css_plus < base_css && css_plus <= css_minus {
                    ma[j] += step;
                    improved = true;
                } else if css_minus < base_css {
                    ma[j] -= step;
                    improved = true;
                }
            }

            if !improved {
                break;
            }
        }
    }

    // Clamp MA coefficients to invertibility region
    for coeff in &mut ma {
        *coeff = coeff.clamp(-0.99, 0.99);
    }

    Ok(ma)
}

/// Compute conditional sum of squares for given AR and MA coefficients.
fn compute_css(data: &[f64], ar: &[f64], ma: &[f64], start: usize) -> f64 {
    let n = data.len();
    let p = ar.len();
    let q = ma.len();
    let mut residuals = vec![0.0; n];
    let mut css = 0.0;

    for t in start..n {
        let mut pred = 0.0;
        for j in 0..p {
            pred += ar[j] * data[t - 1 - j];
        }
        for j in 0..q {
            pred += ma[j] * residuals[t - 1 - j];
        }
        residuals[t] = data[t] - pred;
        css += residuals[t] * residuals[t];
    }
    css
}

#[cfg(test)]
mod tests {
    #[test]
    fn difference_huge_d_returns_empty() {
        assert!(super::difference(&[1.0, 2.0], usize::MAX).is_empty());
        assert_eq!(super::difference(&[1.0, 4.0, 9.0], 1), vec![3.0, 5.0]);
    }

    #[test]
    fn forecast_returns_an_error_for_a_huge_horizon() {
        let data: Vec<f64> = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
        let model = super::ArimaModel::fit(&data, super::ArimaOrder::new(1, 0, 1)).unwrap();
        assert!(model.forecast(&data, usize::MAX).is_err());
        assert!(model.forecast(&data, usize::MAX - 5).is_err());
    }

    #[test]
    fn fit_returns_an_error_for_a_huge_order() {
        let data: Vec<f64> = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
        for order in [
            super::ArimaOrder::new(usize::MAX, 0, 0),
            super::ArimaOrder::new(0, usize::MAX, 0),
            super::ArimaOrder::new(0, 0, usize::MAX),
        ] {
            assert!(super::ArimaModel::fit(&data, order).is_err());
        }
    }

    #[test]
    fn durbin_levinson_stops_at_a_singular_step() {
        // Fully correlated series: the denominator at order 2 is 0.
        let coeffs = super::durbin_levinson(&[1.0, 1.0, 1.0, 1.0], 3);
        assert_eq!(coeffs, vec![1.0, 0.0, 0.0]);
    }

    use super::*;

    #[test]
    fn test_difference_d1() {
        let data = vec![1.0, 3.0, 6.0, 10.0];
        let d = difference(&data, 1);
        assert_eq!(d.len(), 3);
        assert!((d[0] - 2.0).abs() < 1e-10);
        assert!((d[1] - 3.0).abs() < 1e-10);
        assert!((d[2] - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_difference_d2() {
        let data = vec![1.0, 3.0, 6.0, 10.0, 15.0];
        let d = difference(&data, 2);
        assert_eq!(d.len(), 3);
        // First diff: [2, 3, 4, 5], second diff: [1, 1, 1]
        assert!((d[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn accessors_return_the_fitted_state() {
        let data: Vec<f64> = (0..60)
            .map(|i| (i as f64 * 0.7).sin() + i as f64 * 0.1)
            .collect();
        let model = ArimaModel::fit(&data, ArimaOrder::new(2, 1, 1)).unwrap();
        assert_eq!((model.p(), model.d(), model.q()), (2, 1, 1));
        assert_eq!(model.ar_coeffs().len(), 2);
        assert_eq!(model.ma_coeffs().len(), 1);
        assert!(model.intercept().is_finite());
    }

    #[test]
    fn test_ar1_fit() {
        // Generate AR(1) process: x[t] = 0.7 * x[t-1] + noise
        let mut data = vec![0.0; 500];
        let mut rng = 42u64;
        for i in 1..500 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((rng >> 33) as f64 / u32::MAX as f64 - 0.5) * 0.5;
            data[i] = 0.7 * data[i - 1] + noise;
        }

        let model = ArimaModel::fit(&data, ArimaOrder::new(1, 0, 0)).unwrap();
        assert_eq!(model.ar_coeffs.len(), 1);
        // AR(1) coefficient should be close to 0.7
        let phi = model.ar_coeffs[0];
        assert!(
            (phi - 0.7).abs() < 0.15,
            "AR(1) coeff = {phi}, expected ~0.7"
        );
    }

    #[test]
    fn ar_fit_of_small_scale_data_matches_unscaled_data() {
        let mut data = vec![0.0; 200];
        let mut rng = 7u64;
        for i in 1..200 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((rng >> 33) as f64 / u32::MAX as f64 - 0.5) * 0.5;
            data[i] = 0.7 * data[i - 1] + noise;
        }
        let small: Vec<f64> = data.iter().map(|x| x * 1e-9).collect();
        let a = ArimaModel::fit(&data, ArimaOrder::new(1, 0, 0)).unwrap();
        let b = ArimaModel::fit(&small, ArimaOrder::new(1, 0, 0)).unwrap();
        assert!(a.ar_coeffs[0].abs() > 0.3);
        assert!((a.ar_coeffs[0] - b.ar_coeffs[0]).abs() < 1e-9);
    }

    #[test]
    fn ar_fit_of_constant_series_gives_zero_coefficients() {
        let model = ArimaModel::fit(&[0.1; 20], ArimaOrder::new(2, 0, 0)).unwrap();
        assert_eq!(model.ar_coeffs, vec![0.0, 0.0]);
    }

    #[test]
    fn test_arima_forecast() {
        let data: Vec<f64> = (0..100).map(|i| 50.0 + 2.0 * i as f64).collect();
        let model = ArimaModel::fit(&data, ArimaOrder::new(1, 1, 0)).unwrap();
        let forecast = model.forecast(&data, 5).unwrap();
        assert_eq!(forecast.len(), 5);
        // Forecast should continue the upward trend
        assert!(forecast[0] > data[99]);
    }

    #[test]
    fn test_arima_fitted() {
        let data: Vec<f64> = (0..50).map(|i| 10.0 + i as f64).collect();
        let model = ArimaModel::fit(&data, ArimaOrder::new(1, 1, 0)).unwrap();
        let fitted = model.fitted_values(&data);
        assert_eq!(fitted.len(), 50);
    }

    #[test]
    fn fitted_values_d1_closed_form() {
        // Differences [3, -2, 6, -5], mean 0.5; with p = q = 0 every prediction is 0.5.
        let data = [2.0, 5.0, 3.0, 9.0, 4.0];
        let model = ArimaModel::fit(&data, ArimaOrder::new(0, 1, 0)).unwrap();
        let want = [2.0, 2.5, 5.5, 3.5, 9.5];
        let got = model.fitted_values(&data);
        assert_eq!(got.len(), want.len());
        for (i, (a, e)) in got.iter().zip(want.iter()).enumerate() {
            assert!((a - e).abs() < 1e-12, "fitted[{i}] = {a}, expected {e}");
        }
    }

    #[test]
    fn fitted_values_d2_closed_form() {
        // Second differences [-5, 8, -9, 5], mean -0.25.
        // fitted[t] = -0.25 + 2 * data[t-1] - data[t-2] for t >= 2.
        let data = [1.0, 4.0, 2.0, 8.0, 5.0, 7.0];
        let model = ArimaModel::fit(&data, ArimaOrder::new(0, 2, 0)).unwrap();
        let want = [1.0, 4.0, 6.75, -0.25, 13.75, 1.75];
        let got = model.fitted_values(&data);
        assert_eq!(got.len(), want.len());
        for (i, (a, e)) in got.iter().zip(want.iter()).enumerate() {
            assert!((a - e).abs() < 1e-12, "fitted[{i}] = {a}, expected {e}");
        }
    }

    #[test]
    fn fitted_values_d2_quadratic_is_exact() {
        // The second difference of i^2 is the constant 2, so the prediction is exact.
        let data: Vec<f64> = (0..30).map(|i| (i * i) as f64).collect();
        let model = ArimaModel::fit(&data, ArimaOrder::new(0, 2, 0)).unwrap();
        let got = model.fitted_values(&data);
        assert_eq!(got[0], data[0]);
        assert_eq!(got[1], data[1]);
        for t in 2..data.len() {
            let (g, d) = (got[t], data[t]);
            assert!((g - d).abs() < 1e-9, "fitted[{t}] = {g}, expected {d}");
        }
    }

    #[test]
    fn test_insufficient_data() {
        assert!(ArimaModel::fit(&[1.0, 2.0], ArimaOrder::new(3, 1, 1)).is_err());
    }

    #[test]
    fn test_arma_with_ma() {
        // Simple test that ARMA(1,1) doesn't panic
        let mut data = vec![0.0; 200];
        let mut rng = 99u64;
        for i in 1..200 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((rng >> 33) as f64 / u32::MAX as f64 - 0.5) * 1.0;
            data[i] = 0.5 * data[i - 1] + noise;
        }
        let model = ArimaModel::fit(&data, ArimaOrder::new(1, 0, 1)).unwrap();
        assert_eq!(model.ma_coeffs.len(), 1);
        let fc = model.forecast(&data, 3).unwrap();
        assert_eq!(fc.len(), 3);
    }

    #[test]
    fn test_aic() {
        let data: Vec<f64> = (0..100).map(|i| (i as f64 * 0.1).sin() * 10.0).collect();
        let m1 = ArimaModel::fit(&data, ArimaOrder::new(1, 0, 0)).unwrap();
        let m2 = ArimaModel::fit(&data, ArimaOrder::new(2, 0, 0)).unwrap();
        let aic1 = m1.aic(&data);
        let aic2 = m2.aic(&data);
        // Both should be finite
        assert!(aic1.is_finite());
        assert!(aic2.is_finite());
    }

    #[test]
    fn undifference_forecast_d2_quadratic() {
        // Data i*i has constant second differences of 2.
        let data: Vec<f64> = (0..30).map(|i| (i * i) as f64).collect();
        let out = undifference_forecast(&[2.0, 2.0, 2.0], &data, 2);
        let expected = [900.0, 961.0, 1024.0];
        for (o, e) in out.iter().zip(expected.iter()) {
            assert!((o - e).abs() < 1e-9, "got {o}, expected {e}");
        }
    }

    #[test]
    fn undifference_forecast_d1() {
        let data = [1.0, 3.0, 6.0];
        let out = undifference_forecast(&[1.0, 1.0], &data, 1);
        assert!((out[0] - 7.0).abs() < 1e-9);
        assert!((out[1] - 8.0).abs() < 1e-9);
    }

    #[test]
    fn arima_020_forecast_continues_quadratic() {
        let data: Vec<f64> = (0..30).map(|i| (i * i) as f64).collect();
        let fc = ArimaModel::fit(&data, ArimaOrder::new(0, 2, 0))
            .unwrap()
            .forecast(&data, 3)
            .unwrap();
        let expected = [900.0, 961.0, 1024.0];
        for (o, e) in fc.iter().zip(expected.iter()) {
            assert!((o - e).abs() < 1e-6, "got {o}, expected {e}");
        }
    }

    fn ma1_model(ma: f64, mean: f64) -> ArimaModel {
        ArimaModel {
            p: 0,
            d: 0,
            q: 1,
            ar_coeffs: Vec::new(),
            ma_coeffs: vec![ma],
            intercept: mean,
            diff_mean: mean,
        }
    }

    #[test]
    fn fitted_values_apply_ma_term_to_previous_residual() {
        // Model: pred[t] = mean + 0.5 * resid[t-1]; resid[t] = x[t] - pred[t].
        // The first start = max(p, q) = 1 predictions are the mean.
        let data = [1.0, 2.0, 3.0];

        // mean 0: pred = [0, 0 + 0.5 * 0, 0 + 0.5 * 2] = [0, 0, 1].
        let got = ma1_model(0.5, 0.0).fitted_values(&data);
        assert_eq!(got, vec![0.0, 0.0, 1.0]);

        // mean 1: pred = [1, 1 + 0.5 * 0, 1 + 0.5 * (2 - 1)] = [1, 1, 1.5].
        let got = ma1_model(0.5, 1.0).fitted_values(&data);
        assert_eq!(got, vec![1.0, 1.0, 1.5]);
    }

    #[test]
    fn aic_uses_residuals_of_ma_model() {
        // With mean 0 and ma 0.5 the residuals at t = 1, 2 are 2 and 2.
        // RSS = 8, effective n = 2, k = 2: AIC = 2 * ln(8 / 2) + 2 * 2.
        let data = [1.0, 2.0, 3.0];
        let want = 2.0 * 4.0_f64.ln() + 4.0;
        let got = ma1_model(0.5, 0.0).aic(&data);
        assert!((got - want).abs() < 1e-12, "got {got}, expected {want}");
    }

    #[test]
    fn aic_is_infinite_without_effective_observations() {
        // One observation and p = 1 leave no residual, so AIC is infinite.
        let model = ArimaModel {
            p: 1,
            d: 0,
            q: 0,
            ar_coeffs: vec![0.5],
            ma_coeffs: Vec::new(),
            intercept: 0.0,
            diff_mean: 0.0,
        };
        assert_eq!(model.aic(&[1.0]), f64::INFINITY);
    }

    fn short_data_model(p: usize, d: usize, q: usize) -> ArimaModel {
        ArimaModel {
            p,
            d,
            q,
            ar_coeffs: vec![0.5; p],
            ma_coeffs: vec![0.3; q],
            intercept: 0.0,
            diff_mean: 0.0,
        }
    }

    #[test]
    fn forecast_rejects_data_shorter_than_the_order() {
        let err = short_data_model(2, 0, 0).forecast(&[1.0], 3).unwrap_err();
        assert!(matches!(err, TsError::InsufficientData { need: 2, got: 1 }));
        let err = short_data_model(0, 1, 0).forecast(&[], 1).unwrap_err();
        assert!(matches!(err, TsError::InsufficientData { need: 1, got: 0 }));
        let err = short_data_model(0, 0, 2).forecast(&[], 1).unwrap_err();
        assert!(matches!(err, TsError::InsufficientData { need: 2, got: 0 }));
        // Exactly d + max(p, q) values are enough.
        let fc = short_data_model(2, 1, 0).forecast(&[1.0, 2.0, 4.0], 2);
        assert_eq!(fc.unwrap().len(), 2);
    }

    #[test]
    fn aic_is_infinite_for_data_shorter_than_the_order() {
        let model = ArimaModel {
            p: 2,
            d: 0,
            q: 0,
            ar_coeffs: vec![0.5, 0.2],
            ma_coeffs: Vec::new(),
            intercept: 0.0,
            diff_mean: 0.0,
        };
        assert_eq!(model.aic(&[1.0]), f64::INFINITY);
        assert_eq!(model.aic(&[]), f64::INFINITY);
    }

    #[test]
    fn yule_walker_rejects_series_shorter_than_order_plus_one() {
        let err = yule_walker(&[1.0, 2.0], 2, 2.0).unwrap_err();
        assert!(
            matches!(err, TsError::InsufficientData { need: 3, got: 2 }),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn estimate_ma_css_returns_zeros_when_series_is_not_longer_than_start() {
        // n = 2 <= start = max(0, 2): no residual can be computed.
        let ma = estimate_ma_css(&[1.0, 2.0], &[], 2).unwrap();
        assert_eq!(ma, vec![0.0, 0.0]);
    }
}
