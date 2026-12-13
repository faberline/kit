//! ARIMA(p, d, q) modeling.
//!
//! - A pure AR model: coefficients from the Yule-Walker equations
//! - A model with an MA part: all coefficients together, from the least conditional sum
//!   of squares (CSS)
//! - Differencing for the I(d) part

use super::error::{Result, TsError};
use crate::mean::mean_of;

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
    /// With `q = 0` the AR coefficients come from the Yule-Walker equations. With
    /// `q > 0` all coefficients come from one fit, which minimizes the conditional sum
    /// of squares of the one-step errors. The AR part is stationary and the MA part is
    /// invertible. The mean of the differenced series is its sample mean. This is not
    /// exact maximum likelihood, so a short series gives other coefficients than the
    /// default fit of statsmodels.
    ///
    /// # Errors
    ///
    /// Returns [`TsError::InsufficientData`] if `data` has fewer than `p + d + q + 2`
    /// values, and [`TsError::InvalidParameter`] if `data` or its differences hold a value
    /// that is not finite. With `q > 0`, returns [`TsError::ConvergenceFailed`] if the
    /// search finds no optimum.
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
        // Far from 0 the rounded mean has an error as large as the deviations. `rest` is
        // that error, so the centered data have the mean 0 (#1713).
        let (mean, rest) = crate::mean::mean_and_rest(&diffed);

        // Center the data and divide by the largest value. The coefficients do not
        // depend on the unit, and the squares stay in the range of `f64`.
        let scale = diffed.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let unit = if scale > 0.0 { scale } else { 1.0 };
        let centered: Vec<f64> = diffed.iter().map(|x| (x - mean - rest) / unit).collect();
        if centered.iter().any(|x| !x.is_finite()) {
            return Err(TsError::InvalidParameter(
                "the data or the differences hold a value that is not finite".into(),
            ));
        }

        // Step 2: Yule-Walker for a pure AR model, and a joint CSS fit with an MA part.
        let (ar_coeffs, ma_coeffs) = match (order.p, order.q) {
            (0, 0) => (Vec::new(), Vec::new()),
            (p, 0) => (yule_walker(&centered, p, 1.0)?, Vec::new()),
            (p, q) => fit_arma_css(&centered, p, q, 1.0)?,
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
    let mean = mean_of(data);
    let centered: Vec<f64> = data.iter().map(|x| x - mean).collect();

    let mut r = vec![0.0; p + 1];
    for k in 0..=p {
        for i in 0..n - k {
            r[k] += centered[i] * centered[i + k];
        }
        r[k] /= n as f64;
    }

    if super::acf::is_constant(r[0], scale) {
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
// ARMA estimation via Conditional Sum of Squares
// ============================================================================

/// Largest absolute value of a partial autocorrelation in the search. It keeps the AR
/// part stationary and the MA part invertible.
const MAX_PARTIAL: f64 = 0.999;

/// Iteration limit of the first search, from each start point.
const COARSE_ITERATIONS: usize = 20;

/// Iteration limit of the second search, from the best points of the first one.
const MAX_ITERATIONS: usize = 1000;

/// The search has an optimum when the cosine of the angle between the residuals and
/// each free derivative is below this value.
const GRADIENT_TOL: f64 = 1e-6;

/// The search has an optimum too when the sum fell by less than this part of it in
/// [`STALL_ITERATIONS`] iterations. Two parameters can have almost the same effect, and
/// then the sum is flat along a line.
const SUM_TOL: f64 = 1e-8;

/// See [`SUM_TOL`].
const STALL_ITERATIONS: usize = 50;

/// Largest `p + q` for which the second search uses the true second derivatives. Their
/// cost grows with the third power of `p + q`.
const MAX_NEWTON_ORDER: usize = 12;

/// Coefficients of the AR polynomial with these partial autocorrelations.
/// Each set of values in (-1, 1) gives a stationary polynomial, and the other way round.
fn coeffs_from_partials(partials: &[f64]) -> Vec<f64> {
    let mut phi: Vec<f64> = Vec::with_capacity(partials.len());
    for &r in partials {
        let prev = phi.clone();
        for (c, back) in phi.iter_mut().zip(prev.iter().rev()) {
            *c -= r * back;
        }
        phi.push(r);
    }
    phi
}

/// The reverse of [`coeffs_from_partials`]. A value outside the limit moves to the limit.
fn partials_from_coeffs(coeffs: &[f64]) -> Vec<f64> {
    let mut phi = coeffs.to_vec();
    let mut partials = vec![0.0; coeffs.len()];
    for k in (0..coeffs.len()).rev() {
        let last = phi.pop().unwrap_or(0.0);
        let r = if last.is_finite() { last } else { 0.0 };
        let r = r.clamp(-MAX_PARTIAL, MAX_PARTIAL);
        partials[k] = r;
        let prev = phi.clone();
        for (c, back) in phi.iter_mut().zip(prev.iter().rev()) {
            *c = (*c + r * back) / (1.0 - r * r);
        }
    }
    partials
}

/// The joint fit of the AR and the MA part to a centered series.
///
/// The parameters of the search are the partial autocorrelations of the AR part, then
/// the ones of the MA part with the sign reversed.
struct ArmaCss<'a> {
    data: &'a [f64],
    p: usize,
    q: usize,
}

/// The normal equations at one point of the search.
struct Normal {
    css: f64,
    /// `J^T J`, row by row.
    jtj: Vec<f64>,
    /// `J^T e`.
    jte: Vec<f64>,
}

/// The end of one search.
struct CssFit {
    params: Vec<f64>,
    css: f64,
    converged: bool,
}

impl Normal {
    /// The largest cosine of the angle between the residuals and the derivative of a
    /// free parameter. It is 0 at an optimum.
    fn slope(&self, params: &[f64]) -> f64 {
        let k = params.len();
        let free = free_params(params, &self.jte);
        (0..k)
            .filter(|&i| free[i] && self.jte[i] != 0.0)
            .map(|i| self.jte[i].abs() / (self.jtj[i * k + i] * self.css).sqrt())
            .fold(0.0, f64::max)
    }
}

impl ArmaCss<'_> {
    fn start(&self) -> usize {
        self.p.max(self.q)
    }

    /// The AR and the MA coefficients of `params`.
    fn coeffs(&self, params: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let ar = coeffs_from_partials(&params[..self.p]);
        let ma = coeffs_from_partials(&params[self.p..])
            .iter()
            .map(|c| -c)
            .collect();
        (ar, ma)
    }

    /// Residuals for `params`. The ones before the start are 0.
    fn css(&self, params: &[f64]) -> f64 {
        let (ar, ma) = self.coeffs(params);
        compute_css(self.data, &ar, &ma, self.start())
    }

    /// `J^T J` and `J^T e` in the parameters of the search.
    fn normal(&self, params: &[f64]) -> Normal {
        let (p, q, k) = (self.p, self.q, self.p + self.q);
        let (ar, ma) = self.coeffs(params);
        let x = self.data;
        // The last `q` residuals and their derivatives, the newest first.
        let mut past_e = vec![0.0; q];
        let mut past_d = vec![vec![0.0; k]; q];
        let mut row = vec![0.0; k];
        let (mut css, mut jtj, mut jte) = (0.0, vec![0.0; k * k], vec![0.0; k]);
        for t in self.start()..x.len() {
            let mut e = x[t];
            for j in 0..p {
                e -= ar[j] * x[t - 1 - j];
                row[j] = -x[t - 1 - j];
            }
            for j in 0..q {
                e -= ma[j] * past_e[j];
                row[p + j] = -past_e[j];
            }
            for (theta, d) in ma.iter().zip(&past_d) {
                for (r, v) in row.iter_mut().zip(d) {
                    *r -= theta * v;
                }
            }
            css += e * e;
            for a in 0..k {
                jte[a] += row[a] * e;
                for b in 0..=a {
                    jtj[a * k + b] += row[a] * row[b];
                }
            }
            if q > 0 {
                past_e.rotate_right(1);
                past_e[0] = e;
                past_d.rotate_right(1);
                past_d[0].copy_from_slice(&row);
            }
        }
        for a in 0..k {
            for b in a + 1..k {
                jtj[a * k + b] = jtj[b * k + a];
            }
        }

        // Change the variables: `chain[a][c]` is d coefficient a / d parameter c.
        // A coefficient is linear in each single partial autocorrelation, so the
        // difference of the values at 1 and at 0 is the exact derivative.
        let mut chain = vec![0.0; k * k];
        for c in 0..k {
            let mut at = params.to_vec();
            at[c] = 1.0;
            let one = self.coeffs(&at);
            at[c] = 0.0;
            let zero = self.coeffs(&at);
            let (from, to) = if c < p { (0, p) } else { (p, k) };
            for a in from..to {
                chain[a * k + c] = if c < p {
                    one.0[a] - zero.0[a]
                } else {
                    one.1[a - p] - zero.1[a - p]
                };
            }
        }
        let times_chain = |m: &[f64]| -> Vec<f64> {
            // `chain^T m`, for a matrix with `k` rows.
            let cols = m.len() / k;
            (0..k * cols)
                .map(|i| {
                    (0..k)
                        .map(|a| chain[a * k + i / cols] * m[a * cols + i % cols])
                        .sum()
                })
                .collect()
        };
        let half = times_chain(&jtj);
        let half_t: Vec<f64> = (0..k * k).map(|i| half[i % k * k + i / k]).collect();
        Normal {
            css,
            jtj: times_chain(&half_t),
            jte: times_chain(&jte),
        }
    }

    /// The second derivatives of half the sum, from differences of its gradient.
    fn hessian(&self, params: &[f64]) -> Vec<f64> {
        let k = params.len();
        let mut h = vec![0.0; k * k];
        for j in 0..k {
            let side = |step: f64| {
                let mut at = params.to_vec();
                at[j] += step;
                self.normal(&at).jte
            };
            // The limit of a parameter is farther from 1 than this step.
            let step = 1e-5;
            let (up, down) = (side(step), side(-step));
            for i in 0..k {
                // Half to each side, so that the matrix is symmetric.
                let d = (up[i] - down[i]) / (4.0 * step);
                h[i * k + j] += d;
                h[j * k + i] += d;
            }
        }
        h
    }

    /// Search for the least sum from `params`, inside the limits of the parameters.
    ///
    /// The steps are the ones of Levenberg and Marquardt. With `newton` the matrix holds
    /// the true second derivatives. That is slower for one step, but it also converges
    /// when the sum is flat.
    fn search(&self, mut params: Vec<f64>, limit: usize, newton: bool) -> CssFit {
        let curvature = |at: &Normal, params: &[f64]| {
            if newton {
                self.hessian(params)
            } else {
                at.jtj.clone()
            }
        };
        let mut at = self.normal(&params);
        let mut matrix = curvature(&at, &params);
        let mut lambda = 1e-3;
        let mut css_before = at.css;
        let mut stalled = false;
        for i in 1..=limit {
            if i % STALL_ITERATIONS == 0 {
                stalled = css_before - at.css <= SUM_TOL * at.css;
                css_before = at.css;
            }
            if stalled || at.slope(&params) < 1e-13 || lambda > 1e12 {
                break;
            }
            let next = damped_step(&at, &matrix, &params, lambda);
            // Near the optimum the sum changes by less than its rounding error. There
            // a step is good only when it makes the gradient smaller.
            let good = next.and_then(|next| {
                let css = self.css(&next);
                if css > at.css * (1.0 + 1e-13) {
                    return None;
                }
                let new = self.normal(&next);
                let less = css < at.css * (1.0 - 1e-13) || new.slope(&next) < at.slope(&params);
                less.then_some((next, new))
            });
            if let Some((next, new)) = good {
                params = next;
                at = new;
                matrix = curvature(&at, &params);
                lambda = (lambda * 0.1).max(1e-15);
            } else {
                lambda = (lambda * 10.0).max(1e-9);
            }
        }
        let total: f64 = self.data.iter().map(|x| x * x).sum();
        CssFit {
            converged: at.slope(&params) <= GRADIENT_TOL || stalled || at.css <= 1e-20 * total,
            css: at.css,
            params,
        }
    }

    /// Start points: the two-step estimate, and the best points of a grid over the first
    /// two partial autocorrelations of each part. The sum can have more than one local
    /// minimum.
    fn starts(&self) -> Vec<Vec<f64>> {
        let (p, q) = (self.p, self.q);
        let mut grid = vec![vec![0.0; p + q]];
        for i in (0..p.min(2)).chain(p..p + q.min(2)) {
            let other = [-0.9, -0.5, 0.5, 0.9].map(|v| {
                grid.iter().cloned().map(move |mut point| {
                    point[i] = v;
                    point
                })
            });
            let other: Vec<_> = other.into_iter().flatten().collect();
            grid.extend(other);
        }
        let mut ranked: Vec<(f64, Vec<f64>)> = grid
            .into_iter()
            .map(|point| (self.css(&point), point))
            .collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut starts: Vec<_> = ranked
            .into_iter()
            .take(40)
            .map(|(_, point)| point)
            .collect();
        if let Some((ar, ma)) = hannan_rissanen(self.data, p, q) {
            let ma: Vec<f64> = ma.iter().map(|c| -c).collect();
            let mut start = partials_from_coeffs(&ar);
            start.extend(partials_from_coeffs(&ma));
            starts.push(start);
        }
        starts
    }

    /// The best end of all searches, or `None` when it is not an optimum.
    fn fit(&self) -> Option<Vec<f64>> {
        self.best_of(self.starts(), MAX_ITERATIONS)
    }

    /// [`ArmaCss::fit`] from these start points, with this limit for the second search.
    fn best_of(&self, starts: Vec<Vec<f64>>, limit: usize) -> Option<Vec<f64>> {
        let by_css = |a: &CssFit, b: &CssFit| a.css.total_cmp(&b.css);
        let mut coarse: Vec<_> = starts
            .into_iter()
            .map(|s| self.search(s, COARSE_ITERATIONS, false))
            .collect();
        coarse.sort_by(by_css);
        // Starts that end in the same point need one more search only.
        coarse.dedup_by(|a, b| a.css - b.css <= 1e-9 * b.css);
        let fine = coarse.into_iter().take(6);
        let best = fine
            .map(|c| self.search(c.params, limit, self.p + self.q <= MAX_NEWTON_ORDER))
            .min_by(by_css)?;
        (best.converged && best.css.is_finite()).then_some(best.params)
    }
}

/// A parameter at its limit is not free when the sum falls only outside the limit.
fn free_params(params: &[f64], jte: &[f64]) -> Vec<bool> {
    let pairs = params.iter().zip(jte);
    pairs
        .map(|(x, g)| x.abs() < MAX_PARTIAL || x * g > 0.0)
        .collect()
}

/// The point after the step `-(matrix + lambda diag(J^T J))^-1 J^T e`, or `None` when the
/// damped matrix is not positive definite. A parameter that would cross its limit stops
/// there, and the step of the others is computed again for that.
fn damped_step(at: &Normal, matrix: &[f64], params: &[f64], lambda: f64) -> Option<Vec<f64>> {
    let k = params.len();
    let mut free = free_params(params, &at.jte);
    let mut fixed = vec![0.0; k];
    loop {
        let mut a = vec![0.0; k * k];
        let mut g = fixed.clone();
        for i in 0..k {
            if !free[i] || at.jtj[i * k + i] <= 0.0 {
                a[i * k + i] = 1.0;
                continue;
            }
            g[i] = -at.jte[i];
            for j in 0..k {
                if free[j] {
                    a[i * k + j] = matrix[i * k + j];
                } else {
                    g[i] -= matrix[i * k + j] * fixed[j];
                }
            }
            a[i * k + i] += lambda * at.jtj[i * k + i];
        }
        let step = solve_spd(a, g)?;
        let next: Vec<f64> = params.iter().zip(&step).map(|(x, d)| x + d).collect();
        let crossed: Vec<usize> = (0..k)
            .filter(|&i| free[i] && next[i].abs() > MAX_PARTIAL)
            .collect();
        if crossed.is_empty() {
            let inside = next.iter().map(|x| x.clamp(-MAX_PARTIAL, MAX_PARTIAL));
            return Some(inside.collect());
        }
        for i in crossed {
            free[i] = false;
            fixed[i] = MAX_PARTIAL.copysign(next[i]) - params[i];
        }
    }
}

/// Solve `a x = b` for a symmetric positive definite matrix with the Cholesky method.
/// Returns `None` for a matrix that is not positive definite.
fn solve_spd(mut a: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        for j in 0..=i {
            let dot: f64 = (0..j).map(|m| a[i * n + m] * a[j * n + m]).sum();
            let rest = a[i * n + j] - dot;
            if i > j {
                a[i * n + j] = rest / a[j * n + j];
            } else if rest > 1e-15 * a[i * n + i] {
                a[i * n + i] = rest.sqrt();
            } else {
                return None;
            }
        }
    }
    for i in 0..n {
        let dot: f64 = (0..i).map(|m| a[i * n + m] * b[m]).sum();
        b[i] = (b[i] - dot) / a[i * n + i];
    }
    for i in (0..n).rev() {
        let dot: f64 = (i + 1..n).map(|m| a[m * n + i] * b[m]).sum();
        b[i] = (b[i] - dot) / a[i * n + i];
    }
    Some(b)
}

/// The two-step estimate of Hannan and Rissanen: the residuals of a long AR model take
/// the place of the unknown ones, and a linear regression gives the coefficients.
fn hannan_rissanen(data: &[f64], p: usize, q: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = data.len();
    let k = p + q;
    let long = (p.max(q) + (10.0 * (n as f64).log10()) as usize).min(n / 4);
    let first = long + q.max(p);
    if long == 0 || n < first + 2 * k {
        return None;
    }
    let ar = yule_walker(data, long, 0.0).ok()?;
    let mut e = vec![0.0; n];
    for t in long..n {
        e[t] = data[t] - (0..long).map(|j| ar[j] * data[t - 1 - j]).sum::<f64>();
    }
    let (mut a, mut b) = (vec![0.0; k * k], vec![0.0; k]);
    for t in first..n {
        let lag = |i: usize| {
            if i < p {
                data[t - 1 - i]
            } else {
                e[t - 1 - (i - p)]
            }
        };
        for i in 0..k {
            b[i] += lag(i) * data[t];
            for j in 0..k {
                a[i * k + j] += lag(i) * lag(j);
            }
        }
    }
    let mut ar = solve_spd(a, b)?;
    let ma = ar.split_off(p);
    Some((ar, ma))
}

/// Fit the AR and the MA coefficients together: the least conditional sum of squares of
/// the one-step errors, with the errors before the start at 0.
///
/// `scale` is the largest absolute value of the series before centering, as for
/// [`yule_walker`].
fn fit_arma_css(data: &[f64], p: usize, q: usize, scale: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = data.len();
    let variance = data.iter().map(|x| x * x).sum::<f64>() / n as f64;
    if n <= p.max(q) || super::acf::is_constant(variance, scale) {
        return Ok((vec![0.0; p], vec![0.0; q]));
    }
    let problem = ArmaCss { data, p, q };
    let params = problem
        .fit()
        .ok_or(TsError::ConvergenceFailed(MAX_ITERATIONS))?;
    Ok(problem.coeffs(&params))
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
    fn data_that_is_not_finite_is_an_error_for_each_order() {
        for (p, d, q) in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 0, 1)] {
            for value in [f64::NAN, f64::INFINITY] {
                let mut data: Vec<f64> = (0..20).map(|i| (i as f64).sin()).collect();
                data[4] = value;
                let fit = ArimaModel::fit(&data, ArimaOrder::new(p, d, q));
                assert!(
                    matches!(fit, Err(TsError::InvalidParameter(_))),
                    "{p} {d} {q}"
                );
            }
        }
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

    /// `n` values of an ARMA series with normal noise of variance 1 and the mean 5.
    fn simulate(ar: &[f64], ma: &[f64], n: usize) -> Vec<f64> {
        let mut state = 11_u64;
        let mut uniform = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
        };
        let (mut x, mut e) = (
            vec![0.0; ar.len() + ma.len()],
            vec![0.0; ar.len() + ma.len()],
        );
        for _ in 0..n + 200 {
            let noise = (-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos();
            let past = |c: &[f64], v: &[f64]| -> f64 {
                c.iter().zip(v.iter().rev()).map(|(c, v)| c * v).sum()
            };
            let next = noise + past(ar, &x) + past(ma, &e);
            x.push(next);
            e.push(noise);
        }
        x[x.len() - n..].iter().map(|v| v + 5.0).collect()
    }

    /// A long series gives back its own coefficients (#1669). Before, the AR part came
    /// from Yule-Walker without the MA part: 0.73 in place of 0.6 for the first case.
    /// And each MA coefficient was at most 0.99.
    #[test]
    fn the_fit_of_a_long_series_gives_the_true_coefficients() {
        let cases: [(&[f64], &[f64]); 6] = [
            (&[0.6], &[0.4]),
            (&[0.6], &[-0.3]),
            (&[-0.5], &[0.8]),
            (&[], &[1.5, 0.7]),
            (&[0.5, -0.3], &[0.6, 0.2]),
            (&[0.3, 0.2, -0.4], &[0.5]),
        ];
        for (ar, ma) in cases {
            let data = simulate(ar, ma, 20_000);
            let order = ArimaOrder::new(ar.len(), 0, ma.len());
            let model = ArimaModel::fit(&data, order).unwrap();
            let got = model.ar_coeffs().iter().chain(model.ma_coeffs());
            for (got, want) in got.zip(ar.iter().chain(ma)) {
                assert!((got - want).abs() < 0.05, "{ar:?} {ma:?}: {model:?}");
            }
        }
    }

    /// The differences of a random walk with ARMA steps, and their forecast.
    #[test]
    fn an_arima_111_model_forecasts_the_steps_of_the_series() {
        let steps = simulate(&[0.6], &[0.4], 20_000);
        let mut level = 100.0;
        let data: Vec<f64> = steps
            .iter()
            .map(|s| {
                level += s;
                level
            })
            .collect();
        let model = ArimaModel::fit(&data, ArimaOrder::new(1, 1, 1)).unwrap();
        assert!((model.ar_coeffs()[0] - 0.6).abs() < 0.05, "{model:?}");
        assert!((model.ma_coeffs()[0] - 0.4).abs() < 0.05, "{model:?}");
        // Far ahead the step is the mean of the steps.
        let forecast = model.forecast(&data, 60).unwrap();
        let last = forecast[59] - forecast[58];
        assert!((last - model.intercept()).abs() < 1e-6, "{last}");
        assert!((last - 5.0).abs() < 0.1, "{last}");
    }

    #[test]
    fn partial_autocorrelations_and_coefficients_are_the_same_model() {
        for partials in [vec![0.5], vec![0.9, -0.7], vec![-0.3, 0.99, 0.2, -0.8]] {
            let back = partials_from_coeffs(&coeffs_from_partials(&partials));
            for (a, b) in partials.iter().zip(&back) {
                assert!((a - b).abs() < 1e-10, "{partials:?} {back:?}");
            }
        }
        // A model that is not stationary moves to the limit.
        assert_eq!(partials_from_coeffs(&[3.0]), [MAX_PARTIAL]);
        assert_eq!(partials_from_coeffs(&[f64::NAN]), [0.0]);
    }

    /// Without the second derivatives the search is slow along a flat line. It ends when
    /// the sum does not fall any more, at the same point as the search with them.
    #[test]
    fn a_search_that_makes_no_progress_ends() {
        let noise: Vec<f64> = simulate(&[], &[], 300).iter().map(|x| x - 5.0).collect();
        let problem = ArmaCss {
            data: &noise,
            p: 2,
            q: 1,
        };
        let slow = problem.search(vec![0.5; 3], MAX_ITERATIONS, false);
        let fast = problem.search(vec![0.5; 3], MAX_ITERATIONS, true);
        assert!(slow.converged && fast.converged);
        assert!((slow.css / fast.css - 1.0).abs() < 1e-8);
        for (a, b) in slow.params.iter().zip(&fast.params) {
            assert!((a - b).abs() < 1e-3, "{:?} {:?}", slow.params, fast.params);
        }
        // With too few steps the search has no optimum.
        assert!(!problem.search(vec![0.5; 3], 3, false).converged);
    }

    #[test]
    fn solve_spd_refuses_a_matrix_that_is_not_positive_definite() {
        let x = solve_spd(vec![4.0, 1.0, 1.0, 3.0], vec![1.0, 2.0]).unwrap();
        assert!((x[0] - 1.0 / 11.0).abs() < 1e-15 && (x[1] - 7.0 / 11.0).abs() < 1e-15);
        assert_eq!(solve_spd(vec![1.0, 2.0, 2.0, 1.0], vec![1.0, 1.0]), None);
        assert_eq!(solve_spd(vec![0.0], vec![1.0]), None);
    }

    /// With 12 start points in place of 40, the search ends in a local minimum here: the sum of
    /// squares is 3.453 for (2, 2) and 3.535 for (3, 2) (#1690).
    #[test]
    fn many_start_points_find_the_better_minimum() {
        let mut state = 11_u64;
        let uniform = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        let data: Vec<f64> = std::iter::repeat_with(uniform).skip(20).take(51).collect();
        for (p, q, most) in [(2, 2, 3.156), (3, 2, 3.164)] {
            let css = ArmaCss { data: &data, p, q };
            let sum = css.css(&css.fit().unwrap());
            assert!(sum < most, "{p} {q}: {sum}");
        }
    }

    #[test]
    fn the_two_step_estimate_needs_enough_values() {
        assert_eq!(hannan_rissanen(&[1.0, -1.0, 1.0], 1, 1), None);
        assert_eq!(hannan_rissanen(&[1.0, -1.0, 2.0, 0.5, -1.0], 1, 1), None);
        // The fit then starts from the grid only.
        let data = [1.0, -1.0, 2.0, 0.5, -1.0];
        let starts = |data| ArmaCss { data, p: 1, q: 1 }.starts().len();
        assert_eq!(starts(&data), 25);
        assert_eq!(starts(&simulate(&[], &[], 50)), 26);
        let model = ArimaModel::fit(&data, ArimaOrder::new(1, 0, 1)).unwrap();
        assert!(model.ma_coeffs()[0].abs() <= MAX_PARTIAL);
    }

    #[test]
    fn a_step_stops_at_the_limit_of_a_parameter() {
        let normal = |jte: &[f64], jtj: &[f64]| Normal {
            css: 1.0,
            jtj: jtj.to_vec(),
            jte: jte.to_vec(),
        };
        let matrix = [1.0, 0.1, 0.1, 1.0];
        // The first parameter would go to 5.0. It stops at the limit, and the step of
        // the second one takes that into account: 0.5 - 0.1 * 0.999.
        let at = normal(&[-5.0, -0.5], &matrix);
        let next = damped_step(&at, &matrix, &[0.0, 0.0], 0.0).unwrap();
        assert_eq!(next[0], MAX_PARTIAL);
        assert!(
            (next[1] - (0.5 - 0.1 * MAX_PARTIAL)).abs() < 1e-15,
            "{next:?}"
        );
        // At the limit a parameter stays there while the sum falls outside of it.
        let next = damped_step(&at, &matrix, &[MAX_PARTIAL, 0.0], 0.0).unwrap();
        assert!((next[0] - MAX_PARTIAL).abs() < 1e-15 && (next[1] - 0.5).abs() < 1e-15);
        // A parameter with no effect on the residuals does not move.
        let at = normal(&[-0.5, 0.0], &[1.0, 0.0, 0.0, 0.0]);
        let next = damped_step(&at, &at.jtj, &[0.0, 0.3], 0.0).unwrap();
        assert_eq!(next, [0.5, 0.3]);
        // A matrix of second derivatives can be indefinite: there is no step.
        let at = normal(&[-0.5, 0.1], &matrix);
        assert_eq!(
            damped_step(&at, &[1.0, 2.0, 2.0, 1.0], &[0.0, 0.0], 0.0),
            None
        );
    }

    /// A pure wave has an AR(2) part that is just not stationary.
    #[test]
    fn the_fit_stops_at_the_limit_of_a_stationary_model() {
        let wave: Vec<f64> = (0..200).map(|i| (f64::from(i) * 0.7).sin()).collect();
        let model = ArimaModel::fit(&wave, ArimaOrder::new(2, 0, 1)).unwrap();
        let partials = partials_from_coeffs(model.ar_coeffs());
        assert!((partials[1] + MAX_PARTIAL).abs() < 1e-3, "{model:?}");
        let forecast = model.forecast(&wave, 10_000).unwrap();
        assert!(forecast.iter().all(|x| x.abs() < 1.5));
    }

    #[test]
    fn the_fit_does_not_depend_on_the_unit_of_the_data() {
        let data = simulate(&[0.6], &[0.4], 300);
        let order = ArimaOrder::new(1, 0, 1);
        let want = ArimaModel::fit(&data, order).unwrap();
        for unit in [1e-200, 1e-9, 1e9, 1e200] {
            let scaled: Vec<f64> = data.iter().map(|x| x * unit).collect();
            let got = ArimaModel::fit(&scaled, order).unwrap();
            let ar = |x: &[f64]| {
                ArimaModel::fit(x, ArimaOrder::new(1, 0, 0))
                    .unwrap()
                    .ar_coeffs[0]
            };
            assert!((ar(&scaled) - ar(&data)).abs() < 1e-12, "{unit}");
            assert!(
                (got.ar_coeffs()[0] - want.ar_coeffs()[0]).abs() < 1e-7,
                "{unit}"
            );
            assert!(
                (got.ma_coeffs()[0] - want.ma_coeffs()[0]).abs() < 1e-7,
                "{unit}"
            );
        }
    }

    /// The limit of a constant series grew with the length, so a series far from 0 got the
    /// coefficients 0 (#1713). Whole numbers near 1.7e15 have no rounding error.
    #[test]
    fn the_fit_far_from_0_is_the_fit_near_0() {
        let near: Vec<f64> = simulate(&[0.6], &[0.4], 300)
            .iter()
            .map(|x| (10.0 * x).round())
            .collect();
        let far: Vec<f64> = near.iter().map(|x| 1.7e15 + x).collect();
        for order in [ArimaOrder::new(1, 0, 0), ArimaOrder::new(1, 0, 1)] {
            let want = ArimaModel::fit(&near, order).unwrap();
            let got = ArimaModel::fit(&far, order).unwrap();
            assert!(want.ar_coeffs()[0] > 0.5, "{:?}", want.ar_coeffs());
            for (got, want) in [
                (got.ar_coeffs(), want.ar_coeffs()),
                (got.ma_coeffs(), want.ma_coeffs()),
            ] {
                assert_eq!(got.len(), want.len());
                for (got, want) in got.iter().zip(want) {
                    assert!((got - want).abs() < 1e-7, "{got}, expected {want}");
                }
            }
        }
    }

    #[test]
    fn an_arma_fit_of_values_that_are_not_finite_is_an_error() {
        for bad in [f64::NAN, f64::INFINITY] {
            let mut data = simulate(&[], &[], 20);
            data[7] = bad;
            let err = ArimaModel::fit(&data, ArimaOrder::new(1, 0, 1)).unwrap_err();
            assert!(matches!(err, TsError::InvalidParameter(_)), "{err:?}");
        }
    }

    /// The limit in `docs/limits.md`: an order above `MAX_NEWTON_ORDER` can end without
    /// an optimum. It is an error, not a wrong model.
    #[test]
    fn a_fit_without_an_optimum_is_an_error() {
        let noise = simulate(&[], &[], 300);
        let x: Vec<f64> = noise.iter().map(|x| x - 5.0).collect();
        let problem = ArmaCss {
            data: &x,
            p: 2,
            q: 1,
        };
        assert!(problem.best_of(vec![vec![0.5; 3]], 0).is_none());
        assert!(problem
            .best_of(vec![vec![0.5; 3]], MAX_ITERATIONS)
            .is_some());
    }

    #[test]
    fn an_arma_fit_of_a_constant_series_gives_zero_coefficients() {
        let model = ArimaModel::fit(&[0.1; 20], ArimaOrder::new(1, 0, 1)).unwrap();
        assert_eq!(
            (model.ar_coeffs(), model.ma_coeffs()),
            (&[0.0][..], &[0.0][..])
        );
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
    fn the_css_fit_returns_zeros_when_series_is_not_longer_than_start() {
        // n = 2 <= start = max(0, 2): no residual can be computed.
        let (ar, ma) = fit_arma_css(&[1.0, 2.0], 0, 2, 2.0).unwrap();
        assert_eq!((ar, ma), (vec![], vec![0.0, 0.0]));
    }
}
