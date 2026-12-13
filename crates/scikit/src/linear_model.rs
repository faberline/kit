//! Linear models: ordinary least squares and ridge regression.

use crate::mean::mean_of;
use arraykit::NdArray;
use thiserror::Error;

/// Errors of the linear models.
#[derive(Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum LinearModelError {
    /// The shapes of the inputs do not agree.
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),
    /// An input value or parameter is not allowed.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// `predict` was called before `fit`.
    #[error("model is not fitted")]
    NotFitted,
    /// A linear algebra routine failed.
    #[error("linear algebra error: {0}")]
    Linalg(String),
}

/// Result type of the linear models.
pub type Result<T> = std::result::Result<T, LinearModelError>;

fn linalg(e: impl std::fmt::Display) -> LinearModelError {
    LinearModelError::Linalg(e.to_string())
}

/// Returns a zeroed `p * p` buffer, or an error if its size cannot be allocated.
fn zeroed_gram(p: usize) -> Result<Vec<f64>> {
    let len = p.checked_mul(p).ok_or_else(|| {
        LinearModelError::InvalidInput(format!("{p} features need a gram matrix that is too large"))
    })?;
    let mut a: Vec<f64> = Vec::new();
    a.try_reserve_exact(len).map_err(|_| {
        LinearModelError::InvalidInput(format!("{p} features need a gram matrix that is too large"))
    })?;
    a.resize(len, 0.0);
    Ok(a)
}

/// Checks `x` (2-D) and `y` (1-D) and returns `(n_samples, n_features)`.
fn check_xy(x: &NdArray<f64>, y: &NdArray<f64>) -> Result<(usize, usize)> {
    if x.ndim() != 2 || y.ndim() != 1 {
        return Err(LinearModelError::ShapeMismatch(format!(
            "x must be 2-D and y 1-D, got x with {} dims and y with {} dims",
            x.ndim(),
            y.ndim()
        )));
    }
    let (n, p) = (x.dims()[0], x.dims()[1]);
    if y.dims()[0] != n {
        return Err(LinearModelError::ShapeMismatch(format!(
            "x has {} rows but y has {}",
            n,
            y.dims()[0]
        )));
    }
    if n == 0 || p == 0 {
        return Err(LinearModelError::InvalidInput(
            "x must have at least one row and one column".to_string(),
        ));
    }
    if x.data()
        .iter()
        .chain(y.data().iter())
        .any(|v| !v.is_finite())
    {
        return Err(LinearModelError::InvalidInput(
            "x and y must be finite".to_string(),
        ));
    }
    Ok((n, p))
}

/// Centred `x`, centred `y`, column means of `x` and mean of `y`.
type Centred = (NdArray<f64>, NdArray<f64>, Vec<f64>, f64);

/// The values less their mean, and the mean.
/// The mean of values such as Unix times has a rounding error. The second step takes it out of
/// the result, so the solver does not see it as a direction of its own.
fn centre_values(v: &[f64]) -> (Vec<f64>, f64) {
    let mean = mean_of(v);
    let first: Vec<f64> = v.iter().map(|x| x - mean).collect();
    let rest = mean_of(&first);
    (first.iter().map(|x| x - rest).collect(), mean + rest)
}

/// Centres `x` by its column means and `y` by its mean.
/// Returns `(x_centred, y_centred, x_mean, y_mean)`.
fn centre(x: &NdArray<f64>, y: &NdArray<f64>, n: usize, p: usize) -> Result<Centred> {
    let mut x_mean = vec![0.0; p];
    let mut xc = vec![0.0; n * p];
    for (j, m) in x_mean.iter_mut().enumerate() {
        let column: Vec<f64> = x.data()[j..].iter().step_by(p).copied().collect();
        let (centred, mean) = centre_values(&column);
        *m = mean;
        for (i, v) in centred.into_iter().enumerate() {
            xc[i * p + j] = v;
        }
    }
    let (yc, y_mean) = centre_values(y.data());
    let xc = NdArray::new(xc, vec![n, p]).map_err(linalg)?;
    let yc = NdArray::new(yc, vec![n]).map_err(linalg)?;
    Ok((xc, yc, x_mean, y_mean))
}

/// The largest ratio of the column sizes that the solver gets. Its limit for the rank is
/// about `1e-16 * n_samples` of the largest singular value.
const MAX_SPREAD: f64 = 1e6;

/// A power of two for each column of `xc` (`[n, p]`), near its largest absolute value.
/// All are 1 when the columns have similar sizes. A column of zeros keeps 1.
fn column_scales(xc: &NdArray<f64>, p: usize) -> Vec<f64> {
    let mut size = vec![0.0_f64; p];
    for (i, v) in xc.data().iter().enumerate() {
        size[i % p] = size[i % p].max(v.abs());
    }
    let used = || size.iter().filter(|s| **s > 0.0);
    let largest = used().fold(0.0_f64, |m, s| m.max(*s));
    let smallest = used().fold(f64::INFINITY, |m, s| m.min(*s));
    if largest / MAX_SPREAD <= smallest {
        return vec![1.0; p];
    }
    size.iter()
        .map(|s| {
            if *s > 0.0 {
                s.log2().floor().exp2()
            } else {
                1.0
            }
        })
        .collect()
}

/// Predicts `x @ coef + intercept` for a fitted model.
fn predict_linear(
    fitted: bool,
    coef: &[f64],
    intercept: f64,
    x: &NdArray<f64>,
) -> Result<NdArray<f64>> {
    if !fitted {
        return Err(LinearModelError::NotFitted);
    }
    if x.ndim() != 2 || x.dims()[1] != coef.len() {
        return Err(LinearModelError::ShapeMismatch(format!(
            "x must be 2-D with {} columns",
            coef.len()
        )));
    }
    let (n, p) = (x.dims()[0], x.dims()[1]);
    let xd = x.data();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut acc = intercept;
        for j in 0..p {
            acc += xd[i * p + j] * coef[j];
        }
        out.push(acc);
    }
    NdArray::new(out, vec![n]).map_err(linalg)
}

/// Ordinary least squares regression.
#[derive(Debug, Clone, Default)]
pub struct LinearRegression {
    coef: Vec<f64>,
    intercept: f64,
    fitted: bool,
}

impl LinearRegression {
    /// Creates an unfitted model.
    pub fn new() -> Self {
        Self::default()
    }

    /// Fits the model to `x` (`[n_samples, n_features]`) and `y` (`[n_samples]`).
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes do not agree, if an input is empty or not finite,
    /// or if the least-squares solver fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use arraykit::NdArray;
    /// use scikit::linear_model::LinearRegression;
    ///
    /// // y = 2 * x + 1
    /// let x = NdArray::new(vec![0.0, 1.0, 2.0, 3.0], vec![4, 1]).unwrap();
    /// let y = NdArray::new(vec![1.0, 3.0, 5.0, 7.0], vec![4]).unwrap();
    /// let mut model = LinearRegression::new();
    /// model.fit(&x, &y).unwrap();
    /// assert!((model.coef()[0] - 2.0).abs() < 1e-9);
    /// assert!((model.intercept() - 1.0).abs() < 1e-9);
    ///
    /// let new_x = NdArray::new(vec![10.0], vec![1, 1]).unwrap();
    /// let pred = model.predict(&new_x).unwrap();
    /// assert!((pred.data()[0] - 21.0).abs() < 1e-9);
    /// ```
    pub fn fit(&mut self, x: &NdArray<f64>, y: &NdArray<f64>) -> Result<()> {
        let (n, p) = check_xy(x, y)?;
        let (xc, yc, x_mean, y_mean) = centre(x, y, n, p)?;
        // The solver drops a column that is much smaller than the others. Give the columns
        // the same size when their units are far apart.
        let scales = column_scales(&xc, p);
        let scaled = xc.data().iter().enumerate().map(|(i, v)| v / scales[i % p]);
        let xs = NdArray::new(scaled.collect(), vec![n, p]).map_err(linalg)?;
        let sol = xs.lstsq(&yc).map_err(linalg)?;
        let coef: Vec<f64> = sol
            .x
            .data()
            .iter()
            .zip(&scales)
            .map(|(c, s)| c / s)
            .collect();
        self.intercept = y_mean - coef.iter().zip(&x_mean).map(|(c, m)| c * m).sum::<f64>();
        self.coef = coef;
        self.fitted = true;
        Ok(())
    }

    /// Predicts `y` for `x` (`[n_samples, n_features]`).
    pub fn predict(&self, x: &NdArray<f64>) -> Result<NdArray<f64>> {
        predict_linear(self.fitted, &self.coef, self.intercept, x)
    }

    /// Fitted coefficients; empty before `fit`.
    pub fn coef(&self) -> &[f64] {
        &self.coef
    }

    /// Fitted intercept; `0.0` before `fit`.
    pub fn intercept(&self) -> f64 {
        self.intercept
    }
}

/// Ridge (L2-penalised) regression.
#[derive(Debug, Clone)]
pub struct Ridge {
    alpha: f64,
    coef: Vec<f64>,
    intercept: f64,
    fitted: bool,
}

impl Ridge {
    /// Creates an unfitted model with penalty `alpha`.
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            coef: Vec::new(),
            intercept: 0.0,
            fitted: false,
        }
    }

    /// Fits the model; the intercept is not penalised.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` if `alpha` is not finite or is negative, or if the
    /// `n_features * n_features` normal matrix cannot be allocated.
    pub fn fit(&mut self, x: &NdArray<f64>, y: &NdArray<f64>) -> Result<()> {
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(LinearModelError::InvalidInput(
                "alpha must be finite and not negative".to_string(),
            ));
        }
        let (n, p) = check_xy(x, y)?;
        let mut a = zeroed_gram(p)?;
        let (xc, yc, x_mean, y_mean) = centre(x, y, n, p)?;
        let xd = xc.data();
        let yd = yc.data();
        // A = XᵀX + alpha·I and b = Xᵀy, with plain loops.
        let mut b = vec![0.0; p];
        for i in 0..n {
            for j in 0..p {
                let xij = xd[i * p + j];
                b[j] += xij * yd[i];
                for k in 0..p {
                    a[j * p + k] += xij * xd[i * p + k];
                }
            }
        }
        for j in 0..p {
            a[j * p + j] += self.alpha;
        }
        let a = NdArray::new(a, vec![p, p]).map_err(linalg)?;
        let b = NdArray::new(b, vec![p]).map_err(linalg)?;
        let w = a.solve(&b).map_err(linalg)?;
        let coef = w.data().to_vec();
        self.intercept = y_mean - coef.iter().zip(&x_mean).map(|(c, m)| c * m).sum::<f64>();
        self.coef = coef;
        self.fitted = true;
        Ok(())
    }

    /// Predicts `y` for `x` (`[n_samples, n_features]`).
    pub fn predict(&self, x: &NdArray<f64>) -> Result<NdArray<f64>> {
        predict_linear(self.fitted, &self.coef, self.intercept, x)
    }

    /// Fitted coefficients; empty before `fit`.
    pub fn coef(&self) -> &[f64] {
        &self.coef
    }

    /// Fitted intercept; `0.0` before `fit`.
    pub fn intercept(&self) -> f64 {
        self.intercept
    }

    /// The penalty.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With no more rows than columns, the rounding error of the column means was a direction of
    /// its own, so the fit was not the one with the smallest coefficients.
    #[test]
    fn a_fit_with_few_rows_does_not_depend_on_the_place_of_the_columns() {
        let rows = [[-1.0, -0.25], [0.25, -0.5]];
        let fit = |base: f64| {
            let x = rows.concat().iter().map(|v| v + base).collect();
            let x = NdArray::new(x, vec![2, 2]).unwrap();
            let y = NdArray::new(vec![0.75, 3.5], vec![2]).unwrap();
            let mut model = LinearRegression::new();
            model.fit(&x, &y).unwrap();
            let at = NdArray::new(vec![base + 1.0, base - 1.0], vec![1, 2]).unwrap();
            (model.coef().to_vec(), model.predict(&at).unwrap().data()[0])
        };
        let (want, value) = fit(0.0);
        for base in [1e6 + 0.1, 1.7e9 + 0.3] {
            let (coef, moved) = fit(base);
            for (a, b) in coef.iter().zip(&want) {
                assert!((a - b).abs() < 1e-5, "{base}: {coef:?} {want:?}");
            }
            assert!((moved - value).abs() < 1e-4, "{base}: {moved} {value}");
        }
    }

    /// The units of the columns do not change the prediction (#1648).
    #[test]
    fn the_units_of_the_columns_do_not_change_the_fit() {
        let n = 3000;
        for (u, v) in [(1.0, 1.0), (1e9, 1e-3), (1e-6, 1e12), (1e-150, 1e150)] {
            // The third column is constant, so its coefficient is 0.
            let row = |i: usize| {
                [
                    (i as f64 * 0.37).sin() * u,
                    (i as f64 * 0.11).cos() * v,
                    0.1,
                ]
            };
            let x: Vec<f64> = (0..n).flat_map(row).collect();
            let y = (0..n).map(|i| 2.0 * row(i)[0] / u + 3.0 * row(i)[1] / v + 1.0);
            let x = NdArray::new(x, vec![n, 3]).unwrap();
            let y = NdArray::new(y.collect(), vec![n]).unwrap();
            let mut model = LinearRegression::new();
            model.fit(&x, &y).unwrap();
            let c = model.coef();
            assert!((c[0] * u - 2.0).abs() < 1e-9, "{u} {v}: {c:?}");
            assert!((c[1] * v - 3.0).abs() < 1e-9, "{u} {v}: {c:?}");
            assert_eq!(c[2], 0.0);
            assert!((model.intercept() - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn zeroed_gram_returns_an_error_for_a_size_that_cannot_be_allocated() {
        // 1 << 32 squared overflows usize; 1 << 31 squared is 2^62 values, which is too large.
        assert!(matches!(
            zeroed_gram(1 << 32),
            Err(LinearModelError::InvalidInput(_))
        ));
        assert!(matches!(
            zeroed_gram(1 << 31),
            Err(LinearModelError::InvalidInput(_))
        ));
    }

    #[test]
    fn zeroed_gram_returns_zeros() {
        assert_eq!(zeroed_gram(2).unwrap(), vec![0.0; 4]);
    }

    fn arr(data: Vec<f64>, shape: Vec<usize>) -> NdArray<f64> {
        NdArray::new(data, shape).unwrap()
    }

    fn line_x() -> NdArray<f64> {
        arr(vec![0.0, 1.0, 2.0, 3.0, 4.0], vec![5, 1])
    }
    fn line_y() -> NdArray<f64> {
        arr(vec![1.0, 3.0, 5.0, 7.0, 9.0], vec![5])
    }
    fn two_x() -> NdArray<f64> {
        arr(
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0],
            vec![5, 2],
        )
    }
    fn two_y() -> NdArray<f64> {
        // y = 3*x0 - 2*x1 + 0.5
        let x = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [1.0, 2.0]];
        arr(
            x.iter().map(|r| 3.0 * r[0] - 2.0 * r[1] + 0.5).collect(),
            vec![5],
        )
    }

    #[test]
    fn ols_recovers_line() {
        let mut m = LinearRegression::new();
        m.fit(&line_x(), &line_y()).unwrap();
        assert!((m.coef()[0] - 2.0).abs() < 1e-9);
        assert!((m.intercept() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn ols_two_features() {
        let mut m = LinearRegression::new();
        m.fit(&two_x(), &two_y()).unwrap();
        assert!((m.coef()[0] - 3.0).abs() < 1e-9);
        assert!((m.coef()[1] + 2.0).abs() < 1e-9);
        assert!((m.intercept() - 0.5).abs() < 1e-9);
    }

    #[test]
    fn predict_uses_fit() {
        let mut m = LinearRegression::new();
        m.fit(&line_x(), &line_y()).unwrap();
        let p = m.predict(&arr(vec![10.0], vec![1, 1])).unwrap();
        assert!((p.data()[0] - 21.0).abs() < 1e-9);
    }

    #[test]
    fn ridge_alpha_zero_equals_ols() {
        let mut ols = LinearRegression::new();
        ols.fit(&two_x(), &two_y()).unwrap();
        let mut r = Ridge::new(0.0);
        r.fit(&two_x(), &two_y()).unwrap();
        for (a, b) in r.coef().iter().zip(ols.coef()) {
            assert!((a - b).abs() < 1e-9);
        }
        assert!((r.intercept() - ols.intercept()).abs() < 1e-9);
    }

    #[test]
    fn ridge_large_alpha_shrinks() {
        let mut big = Ridge::new(1e9);
        big.fit(&line_x(), &line_y()).unwrap();
        assert!(big.coef()[0].abs() < 1e-3);
        let mut one = Ridge::new(1.0);
        one.fit(&line_x(), &line_y()).unwrap();
        let c = one.coef()[0];
        assert!(c > 0.0 && c < 2.0);
    }

    #[test]
    fn ridge_alpha_one_exact() {
        // Centred x: Sxx = 10, Sxy = 20, so coef = 20 / (10 + 1) = 20/11.
        let mut r = Ridge::new(1.0);
        r.fit(&line_x(), &line_y()).unwrap();
        assert!((r.coef()[0] - 20.0 / 11.0).abs() < 1e-12);
        // intercept = y_mean - coef * x_mean = 5 - (20/11) * 2 = 15/11.
        assert!((r.intercept() - 15.0 / 11.0).abs() < 1e-12);
    }

    #[test]
    fn ridge_intercept_is_not_penalised() {
        let mut r = Ridge::new(1e9);
        r.fit(&line_x(), &line_y()).unwrap();
        let p = r.predict(&arr(vec![2.0], vec![1, 1])).unwrap();
        assert!((p.data()[0] - 5.0).abs() < 1e-3);
    }

    #[test]
    fn mismatched_rows_is_error() {
        let y2 = arr(vec![1.0, 2.0], vec![2]);
        let mut m = LinearRegression::new();
        assert!(matches!(
            m.fit(&line_x(), &y2),
            Err(LinearModelError::ShapeMismatch(_))
        ));
        let mut r = Ridge::new(1.0);
        assert!(matches!(
            r.fit(&line_x(), &y2),
            Err(LinearModelError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn zero_rows_is_invalid_input() {
        let x = NdArray::<f64>::zeros(vec![0, 2]);
        let y = NdArray::<f64>::zeros(vec![0]);
        let r = LinearRegression::new().fit(&x, &y);
        assert!(matches!(r, Err(LinearModelError::InvalidInput(_))), "{r:?}");
    }

    #[test]
    fn wrong_ndim_is_error() {
        let y = arr(vec![1.0, 2.0, 3.0], vec![3, 1]);
        let x = arr(vec![0.0, 1.0, 2.0], vec![3, 1]);
        let mut m = LinearRegression::new();
        assert!(matches!(
            m.fit(&x, &y),
            Err(LinearModelError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn non_finite_is_error() {
        let x = arr(vec![0.0, f64::NAN, 2.0], vec![3, 1]);
        let y = arr(vec![1.0, 2.0, 3.0], vec![3]);
        let mut m = LinearRegression::new();
        assert!(matches!(
            m.fit(&x, &y),
            Err(LinearModelError::InvalidInput(_))
        ));
    }

    #[test]
    fn negative_alpha_is_error() {
        let mut r = Ridge::new(-1.0);
        assert!(matches!(
            r.fit(&line_x(), &line_y()),
            Err(LinearModelError::InvalidInput(_))
        ));
    }

    #[test]
    fn predict_before_fit_is_error() {
        let m = LinearRegression::new();
        assert!(matches!(
            m.predict(&line_x()),
            Err(LinearModelError::NotFitted)
        ));
        let r = Ridge::new(1.0);
        assert!(matches!(
            r.predict(&line_x()),
            Err(LinearModelError::NotFitted)
        ));
    }

    #[test]
    fn predict_wrong_feature_count_is_error() {
        let mut m = LinearRegression::new();
        m.fit(&line_x(), &line_y()).unwrap();
        let bad = arr(vec![1.0, 2.0], vec![1, 2]);
        assert!(matches!(
            m.predict(&bad),
            Err(LinearModelError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn fit_rejects_non_finite_values() {
        let y = arr(vec![1.0, 2.0], vec![2]);
        let x_nan = arr(vec![0.0, f64::NAN], vec![2, 1]);
        let err = LinearRegression::new().fit(&x_nan, &y).unwrap_err();
        assert_eq!(
            err,
            LinearModelError::InvalidInput("x and y must be finite".to_string())
        );
        let x = arr(vec![0.0, 1.0], vec![2, 1]);
        let y_inf = arr(vec![1.0, f64::INFINITY], vec![2]);
        let err = Ridge::new(1.0).fit(&x, &y_inf).unwrap_err();
        assert_eq!(
            err,
            LinearModelError::InvalidInput("x and y must be finite".to_string())
        );
    }

    #[test]
    fn ridge_without_penalty_reports_linalg_error_for_duplicate_columns() {
        // Both columns are equal, so XᵀX is singular and alpha = 0 adds nothing.
        let x = arr(vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0], vec![3, 2]);
        let y = arr(vec![1.0, 2.0, 3.0], vec![3]);
        let err = Ridge::new(0.0).fit(&x, &y).unwrap_err();
        assert!(matches!(err, LinearModelError::Linalg(_)), "{err:?}");
    }
}
