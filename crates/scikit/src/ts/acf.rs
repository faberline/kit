//! Autocorrelation (ACF), partial autocorrelation (PACF), and Ljung-Box test.

use super::error::{Result, TsError};

// ============================================================================
// ACF
// ============================================================================

/// Tell if a variance is only rounding noise of a constant series.
///
/// `scale` is the largest absolute value of the series. The limit depends on the scale, so a
/// series of tiny values is not constant. The limit is the error of a rounded mean, about
/// `eps * scale`: deviations that small are only rounding. The limit does not grow with the
/// length: before, a long series far from 0, such as one million Unix times, was constant
/// (#1713).
pub(super) fn is_constant(var: f64, scale: f64) -> bool {
    var <= (2.0 * f64::EPSILON * scale).powi(2)
}

/// Compute the autocorrelation function for lags 0..=max_lag.
///
/// Returns a vector of length `max_lag + 1` where `result[k]` is the
/// autocorrelation at lag k. `result[0]` is always 1.0.
///
/// A series of `n` values has no lag above `n - 1`, so a larger `max_lag` gives `n` values, as
/// in statsmodels. A constant series gives 0 for each lag above 0; statsmodels gives NaN.
pub fn acf(data: &[f64], max_lag: usize) -> Result<Vec<f64>> {
    let n = data.len();
    if n < 2 {
        return Err(TsError::InsufficientData { need: 2, got: n });
    }
    let max_lag = max_lag.min(n - 1);

    // Far from 0 the rounded mean has an error as large as the deviations. `rest` is that error.
    let (mean, rest) = crate::mean::mean_and_rest(data);
    let dev = |x: f64| x - mean - rest;
    let var: f64 = data.iter().map(|&x| dev(x).powi(2)).sum::<f64>() / n as f64;

    let scale = data.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if is_constant(var, scale) {
        // Constant series
        let mut result = vec![0.0; max_lag + 1];
        result[0] = 1.0;
        return Ok(result);
    }

    let mut result = Vec::with_capacity(max_lag + 1);
    for k in 0..=max_lag {
        let cov: f64 = (0..n - k)
            .map(|i| dev(data[i]) * dev(data[i + k]))
            .sum::<f64>()
            / n as f64;
        result.push(cov / var);
    }
    Ok(result)
}

// ============================================================================
// PACF (Durbin-Levinson recursion)
// ============================================================================

/// Compute the partial autocorrelation function for lags 1..=max_lag.
///
/// Uses the Durbin-Levinson algorithm.
/// Returns a vector of length `max_lag` where `result[k-1]` is the PACF at lag k.
/// A `max_lag` above `n - 1` counts as `n - 1`, as in [`acf`].
pub fn pacf(data: &[f64], max_lag: usize) -> Result<Vec<f64>> {
    let acf_vals = acf(data, max_lag)?;
    pacf_from_acf(&acf_vals)
}

/// Compute PACF from pre-computed ACF values using Durbin-Levinson.
///
/// # Errors
///
/// Returns [`TsError::InsufficientData`] if `acf_vals` is empty. It must hold
/// at least the lag-0 value.
pub fn pacf_from_acf(acf_vals: &[f64]) -> Result<Vec<f64>> {
    if acf_vals.is_empty() {
        return Err(TsError::InsufficientData { need: 1, got: 0 });
    }
    let max_lag = acf_vals.len() - 1; // acf_vals[0] = 1.0
    if max_lag == 0 {
        return Ok(Vec::new());
    }

    let mut pacf_result = Vec::with_capacity(max_lag);
    // Durbin-Levinson reads only the coefficients of the last order. Two
    // rolling rows give O(max_lag) memory.
    let mut prev = vec![0.0; max_lag + 1];
    let mut cur = vec![0.0; max_lag + 1];

    // Order 1
    prev[1] = acf_vals[1];
    pacf_result.push(prev[1]);

    for k in 2..=max_lag {
        // Numerator: r(k) - sum_{j=1}^{k-1} phi[k-1][j] * r(k-j)
        let num = acf_vals[k] - (1..k).map(|j| prev[j] * acf_vals[k - j]).sum::<f64>();
        // Denominator: 1 - sum_{j=1}^{k-1} phi[k-1][j] * r(j)
        let den = 1.0 - (1..k).map(|j| prev[j] * acf_vals[j]).sum::<f64>();

        if den.abs() < 1e-15 {
            // Degenerate: the division by zero has no value. statsmodels
            // gives NaN here and for every later lag (issue #542).
            pacf_result.resize(max_lag, f64::NAN);
            return Ok(pacf_result);
        }

        let phi_kk = num / den;
        cur[k] = phi_kk;
        pacf_result.push(phi_kk);

        // Update lower-order coefficients
        for j in 1..k {
            cur[j] = prev[j] - phi_kk * prev[k - j];
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    Ok(pacf_result)
}

// ============================================================================
// Ljung-Box test
// ============================================================================

/// Result of the Ljung-Box test.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LjungBoxResult {
    /// The Q test statistic.
    pub statistic: f64,
    /// The p-value of the test.
    pub p_value: f64,
    /// Number of lags in the test.
    pub lags: usize,
}

impl LjungBoxResult {
    /// Build a result from its parts, for example to test code that reads one.
    pub fn new(statistic: f64, p_value: f64, lags: usize) -> Self {
        Self {
            statistic,
            p_value,
            lags,
        }
    }

    /// Returns `true` if `p_value` is below `alpha`. Then the test rejects the no-autocorrelation hypothesis.
    pub fn is_significant(&self, alpha: f64) -> bool {
        self.p_value < alpha
    }
}

/// Perform the Ljung-Box test for autocorrelation.
///
/// Tests H0: the data are independently distributed (no autocorrelation).
/// `lags` is the number of lags to include in the test.
///
/// Uses chi-squared CDF approximation for p-value.
pub fn ljung_box(data: &[f64], lags: usize) -> Result<LjungBoxResult> {
    let n = data.len();
    // A huge `lags` saturates, so the check still fails.
    let need = lags.saturating_add(1);
    if n < need {
        return Err(TsError::InsufficientData { need, got: n });
    }

    let acf_vals = acf(data, lags)?;
    let nf = n as f64;

    let q: f64 = (1..=lags)
        .map(|k| {
            let r_k = acf_vals[k];
            r_k * r_k / (nf - k as f64)
        })
        .sum::<f64>()
        * nf
        * (nf + 2.0);

    let p_value = chi2_survival(q, lags as f64);

    Ok(LjungBoxResult {
        statistic: q,
        p_value,
        lags,
    })
}

// ============================================================================
// Chi-squared survival function (1 - CDF) approximation
// ============================================================================

/// Approximate chi-squared survival function P(X > x) for X ~ chi2(df).
///
/// Uses the regularized incomplete gamma function.
fn chi2_survival(x: f64, df: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    let (a, half_x) = (df / 2.0, x / 2.0);
    if half_x < a + 1.0 {
        1.0 - regularized_lower_gamma(a, half_x)
    } else {
        // The continued fraction gives the upper tail, so a tiny tail does not
        // round to zero.
        gamma_cf(a, half_x)
    }
}

/// Regularized lower incomplete gamma function P(a, x) = gamma(a, x) / Gamma(a).
///
/// Uses series expansion for small x, continued fraction for large x.
fn regularized_lower_gamma(a: f64, x: f64) -> f64 {
    if x < 0.0 {
        return 0.0;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        gamma_series(a, x)
    } else {
        1.0 - gamma_cf(a, x)
    }
}

/// Series representation for P(a, x).
fn gamma_series(a: f64, x: f64) -> f64 {
    let ln_gamma_a = ln_gamma(a);
    let mut sum = 1.0 / a;
    let mut term = 1.0 / a;
    // The number of terms grows with the square root of `a`.
    for n in 1..1_000_000 {
        term *= x / (a + n as f64);
        sum += term;
        if term.abs() < sum.abs() * 1e-14 {
            break;
        }
    }
    sum * (-x + a * x.ln() - ln_gamma_a).exp()
}

/// Lentz method: replace a value that is nearer to zero than `1e-30` with `1e-30`.
fn floor_tiny(x: f64) -> f64 {
    if x.abs() < 1e-30 {
        1e-30
    } else {
        x
    }
}

/// Continued fraction representation for Q(a, x) = 1 - P(a, x).
fn gamma_cf(a: f64, x: f64) -> f64 {
    let ln_gamma_a = ln_gamma(a);
    let mut c = 1e30_f64;

    // Modified Lentz's method
    let b0 = x + 1.0 - a;
    let mut d = 1.0 / b0;
    let mut f = d;

    for i in 1..1_000_000 {
        let an = -(i as f64) * (i as f64 - a);
        let bn = x + (2 * i + 1) as f64 - a;
        d = bn + an * d;
        d = floor_tiny(d);
        c = bn + an / c;
        c = floor_tiny(c);
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-14 {
            break;
        }
    }

    f * (-x + a * x.ln() - ln_gamma_a).exp()
}

/// Lanczos approximation for ln(Gamma(x)).
fn ln_gamma(x: f64) -> f64 {
    let coeffs = [
        76.18009172947146,
        -86.50532032941677,
        24.01409824083091,
        -1.231739572450155,
        0.1208650973866179e-2,
        -0.5395239384953e-5,
    ];
    let y = x;
    let tmp = x + 5.5;
    let tmp = tmp - (x + 0.5) * tmp.ln();
    let mut ser = 1.000000000190015;
    for (i, &c) in coeffs.iter().enumerate() {
        ser += c / (y + 1.0 + i as f64);
    }
    -tmp + (2.5066282746310005 * ser / x).ln()
}

#[cfg(test)]
mod tests {
    /// The full-matrix Durbin-Levinson that `pacf_from_acf` used before.
    fn pacf_full_matrix(acf_vals: &[f64]) -> Vec<f64> {
        let max_lag = acf_vals.len() - 1;
        let mut out = Vec::new();
        let mut phi = vec![vec![0.0; max_lag + 1]; max_lag + 1];
        phi[1][1] = acf_vals[1];
        out.push(phi[1][1]);
        for k in 2..=max_lag {
            let num = acf_vals[k] - (1..k).map(|j| phi[k - 1][j] * acf_vals[k - j]).sum::<f64>();
            let den = 1.0 - (1..k).map(|j| phi[k - 1][j] * acf_vals[j]).sum::<f64>();
            phi[k][k] = num / den;
            out.push(phi[k][k]);
            for j in 1..k {
                phi[k][j] = phi[k - 1][j] - phi[k][k] * phi[k - 1][k - j];
            }
        }
        out
    }

    #[test]
    fn pacf_matches_the_full_matrix_recursion() {
        let data: Vec<f64> = (0..500)
            .map(|i| (i as f64 * 0.3).sin() + ((i * 7919) % 13) as f64 * 0.1)
            .collect();
        let acf_vals = super::acf(&data, 100).unwrap();
        let expected = pacf_full_matrix(&acf_vals);
        let got = super::pacf_from_acf(&acf_vals).unwrap();
        assert_eq!(got.len(), 100);
        for (g, e) in got.iter().zip(&expected) {
            assert!((g - e).abs() < 1e-12, "{g} vs {e}");
        }
    }

    #[test]
    fn ljung_box_returns_an_error_for_a_huge_lags() {
        let r = super::ljung_box(&[1.0, 2.0, 3.0], usize::MAX);
        assert!(matches!(
            r,
            Err(super::TsError::InsufficientData {
                need: usize::MAX,
                got: 3
            })
        ));
    }

    #[test]
    fn floor_tiny_replaces_values_near_zero() {
        assert_eq!(super::floor_tiny(0.0), 1e-30);
        assert_eq!(super::floor_tiny(-1e-31), 1e-30);
        assert_eq!(super::floor_tiny(-2.0), -2.0);
    }

    use super::*;

    #[test]
    fn test_acf_constant() {
        let data = vec![5.0; 10];
        let result = acf(&data, 3).unwrap();
        assert!((result[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_acf_sine() {
        // Sine wave should have periodic ACF
        let data: Vec<f64> = (0..100)
            .map(|i| (i as f64 * std::f64::consts::PI / 5.0).sin())
            .collect();
        let result = acf(&data, 20).unwrap();
        assert!((result[0] - 1.0).abs() < 1e-10);
        // ACF at lag 10 should be close to 1 (period = 10)
        assert!(result[10] > 0.8);
    }

    #[test]
    fn test_pacf_ar1() {
        // AR(1) process: x[t] = 0.7 * x[t-1] + noise
        let mut data = vec![0.0; 200];
        let mut rng = 42u64;
        for i in 1..200 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((rng >> 33) as f64 / u32::MAX as f64 - 0.5) * 0.3;
            data[i] = 0.7 * data[i - 1] + noise;
        }
        let result = pacf(&data, 5).unwrap();
        // PACF at lag 1 should be close to 0.7
        assert!((result[0] - 0.7).abs() < 0.15);
        // PACF at lag 2+ should be close to 0
        assert!(result[1].abs() < 0.2);
    }

    #[test]
    fn test_ljung_box_white_noise() {
        // White noise should not be significant
        let mut data = Vec::with_capacity(500);
        let mut rng = 123u64;
        for _ in 0..500 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            data.push((rng >> 33) as f64 / u32::MAX as f64 - 0.5);
        }
        let result = ljung_box(&data, 10).unwrap();
        // p-value should be > 0.05 for white noise (usually)
        assert!(result.p_value > 0.01);
    }

    #[test]
    fn test_ljung_box_autocorrelated() {
        // Highly autocorrelated: cumulative sum
        let mut data = vec![0.0; 100];
        for i in 1..100 {
            data[i] = data[i - 1] + 1.0;
        }
        let result = ljung_box(&data, 5).unwrap();
        assert!(result.is_significant(0.05));
    }

    #[test]
    fn test_insufficient_data() {
        assert!(acf(&[1.0], 1).is_err());
        assert!(ljung_box(&[1.0, 2.0], 5).is_err());
    }

    #[test]
    fn acf_of_small_scale_data_matches_unscaled_data() {
        // statsmodels.tsa.stattools.acf([1, 2, 3, 4], nlags=1) = [1.0, 0.25]
        let got = acf(&[1e-9, 2e-9, 3e-9, 4e-9], 1).unwrap();
        assert!((got[0] - 1.0).abs() < 1e-12);
        assert!((got[1] - 0.25).abs() < 1e-12, "got {got:?}");
        let q = ljung_box(&[1e-9, 2e-9, 3e-9, 4e-9, 5e-9, 6e-9], 2).unwrap();
        assert!(q.statistic > 0.0);
    }

    #[test]
    fn acf_of_constant_series_with_rounding_noise_is_zero_after_lag_0() {
        let got = acf(&[0.1; 7], 2).unwrap();
        assert_eq!(got, vec![1.0, 0.0, 0.0]);
        // Equal values far from 0 are constant too, also many of them.
        let got = acf(&vec![1.7e9 + 0.1; 1_000_000], 2).unwrap();
        assert_eq!(got, vec![1.0, 0.0, 0.0]);
    }

    /// The limit of a constant series grew with the length, so a long series far from 0 was
    /// constant (#1713). The deviations are exactly -0.25 and 0.25.
    #[test]
    fn a_long_series_far_from_0_is_not_constant() {
        let n = 1_000_000;
        let data: Vec<f64> = (0..n).map(|i| 1.7e9 + 0.5 * (i % 2) as f64).collect();
        let got = acf(&data, 2).unwrap();
        let n = n as f64;
        let want = [1.0, -(n - 1.0) / n, (n - 2.0) / n];
        for (got, want) in got.iter().zip(want) {
            assert!((got - want).abs() < 1e-12, "{got}, expected {want}");
        }
    }

    /// Far from 0 the mean is rounded by up to half a step of 256. The deviations take back the
    /// part that the rounding removed (#1713). The expected values come from rational
    /// arithmetic on the same floats.
    #[test]
    fn acf_far_from_0_keeps_the_rounded_part_of_the_mean() {
        let data = [0.0, 30.0, 30.0, 30.0, 71.0].map(|k| 1.7e18 + 256.0 * k);
        let got = acf(&data, 2).unwrap();
        let want = [1.0, -0.001_892_991_239_048_811, -0.003_785_982_478_097_622];
        for (got, want) in got.iter().zip(want) {
            assert!((got - want).abs() < 1e-15, "{got}, expected {want}");
        }
    }

    #[test]
    fn pacf_from_acf_of_no_values_is_an_error() {
        assert!(matches!(
            pacf_from_acf(&[]),
            Err(TsError::InsufficientData { need: 1, got: 0 })
        ));
    }

    #[test]
    fn pacf_from_acf_with_only_lag_zero_is_empty() {
        assert!(pacf_from_acf(&[1.0]).unwrap().is_empty());
    }

    #[test]
    fn pacf_from_acf_gives_nan_when_recursion_is_degenerate() {
        // r(1) = 1 gives 1 - phi(1,1) * r(1) = 0 at lag 2. The division has no
        // value, so lag 2 and every later lag is NaN, as in statsmodels.
        let got = pacf_from_acf(&[1.0, 1.0, 1.0, 1.0]).unwrap();
        assert_eq!(got.len(), 3);
        assert_eq!(got[0], 1.0);
        assert!(got[1].is_nan());
        assert!(got[2].is_nan());
    }

    #[test]
    fn ljung_box_of_constant_series_has_zero_statistic_and_p_one() {
        // A constant series has ACF [1, 0, 0, ...], so Q = 0 and p = 1.
        let result = ljung_box(&[3.0; 12], 3).unwrap();
        assert_eq!(result.statistic, 0.0);
        assert_eq!(result.p_value, 1.0);
        assert_eq!(result.lags, 3);
    }

    #[test]
    fn chi2_survival_is_one_for_non_positive_x() {
        assert_eq!(chi2_survival(0.0, 3.0), 1.0);
        assert_eq!(chi2_survival(-2.0, 3.0), 1.0);
    }

    /// Many lags need more than 200 terms (#1651).
    #[test]
    fn chi2_survival_converges_for_many_degrees_of_freedom() {
        use crate::stats::{ChiSquared, ContinuousDistribution};
        for df in [10.0_f64, 1e3, 1e4, 1e6] {
            for z in [-3.0, -0.5, 0.0, 0.5, 3.0_f64] {
                let x = df + z * (2.0 * df).sqrt();
                let want = 1.0 - ChiSquared::new(df).cdf(x);
                let got = chi2_survival(x, df);
                assert!((got / want - 1.0).abs() < 1e-7, "{df} {z}: {got} {want}");
            }
        }
    }

    #[test]
    fn chi2_survival_keeps_a_tiny_upper_tail() {
        // For df = 2 the survival function is exp(-x / 2).
        let p = chi2_survival(200.0, 2.0);
        assert!(((p - (-100.0_f64).exp()) / p).abs() < 1e-9, "p = {p}");
        let p = chi2_survival(1.0, 2.0);
        assert!((p - (-0.5_f64).exp()).abs() < 1e-12, "p = {p}");
    }

    #[test]
    fn regularized_lower_gamma_uses_the_continued_fraction_for_large_x() {
        // P(1, x) = 1 - exp(-x).
        let p = regularized_lower_gamma(1.0, 5.0);
        assert!((p - (1.0 - (-5.0_f64).exp())).abs() < 1e-12, "p = {p}");
    }

    #[test]
    fn regularized_lower_gamma_is_zero_for_non_positive_x() {
        assert_eq!(regularized_lower_gamma(1.0, -1.0), 0.0);
        assert_eq!(regularized_lower_gamma(1.0, 0.0), 0.0);
    }
}
