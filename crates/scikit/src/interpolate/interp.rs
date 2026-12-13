//! 1D interpolation: linear, cubic spline, and nearest neighbor.

/// Interpolation method.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum InterpKind {
    /// Piecewise linear interpolation.
    Linear,
    /// Natural cubic spline interpolation: the second derivative is 0 at both ends. The `cubic` of
    /// `scipy.interpolate.interp1d` is a not-a-knot spline, so its values differ.
    CubicSpline,
    /// Value of the nearest data point.
    Nearest,
}

/// Interpolate a 1D function at new x-points.
///
/// `x` and `y` are the known data points (must be sorted by x).
/// `x_new` are the query points. For `InterpKind::CubicSpline`, `x` must be
/// finite and strictly increasing. A query point that is NaN gives NaN.
///
/// For a query point outside `x`, `Linear` and `Nearest` give the value at the nearest end,
/// as `numpy.interp` does. `CubicSpline` continues the first or the last polynomial.
///
/// `Linear` differs from `numpy.interp` in two cases. Between two points, when the first `y` is
/// infinite and the second `y` is finite or the same infinity, it gives NaN, where NumPy gives the
/// infinite value. When the first values of `x` are equal, it gives the first `y` there, where
/// NumPy gives the last one of them.
///
/// # Examples
///
/// ```
/// use scikit::interpolate::{interp1d, InterpKind};
///
/// let x = [0.0, 1.0, 2.0];
/// let y = [0.0, 10.0, 20.0];
/// let out = interp1d(&x, &y, &[0.5, 1.5], InterpKind::Linear);
/// assert!((out[0] - 5.0).abs() < 1e-12);
/// assert!((out[1] - 15.0).abs() < 1e-12);
/// ```
///
/// # Panics
///
/// Panics if `x` and `y` differ in length, if they hold fewer than two points, or if `x` is
/// not sorted or holds a NaN: the result would have no meaning.
/// With `InterpKind::CubicSpline` it also panics if `x` is not finite and strictly
/// increasing. Use [`CubicSpline::new`] to get an error instead.
pub fn interp1d(x: &[f64], y: &[f64], x_new: &[f64], kind: InterpKind) -> Vec<f64> {
    assert_eq!(x.len(), y.len(), "x and y must have same length");
    assert!(x.len() >= 2, "need at least 2 data points");
    assert!(x.is_sorted(), "x must be sorted and must not hold a NaN");

    match kind {
        InterpKind::Linear => x_new.iter().map(|&xn| linear_interp(x, y, xn)).collect(),
        InterpKind::CubicSpline => {
            let spline = CubicSpline::new(x, y).unwrap_or_else(|e| panic!("{e}"));
            x_new.iter().map(|&xn| spline.eval(xn)).collect()
        }
        InterpKind::Nearest => x_new.iter().map(|&xn| nearest_interp(x, y, xn)).collect(),
    }
}

fn nearest_interp(x: &[f64], y: &[f64], xn: f64) -> f64 {
    if xn.is_nan() {
        return f64::NAN;
    }
    if xn <= x[0] {
        return y[0];
    }
    if xn >= x[x.len() - 1] {
        return y[y.len() - 1];
    }
    // Binary search for closest point
    let mut lo = 0;
    let mut hi = x.len() - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if x[mid] <= xn {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if (xn - x[lo]).abs() <= (x[hi] - xn).abs() {
        y[lo]
    } else {
        y[hi]
    }
}

fn linear_interp(x: &[f64], y: &[f64], xn: f64) -> f64 {
    if xn <= x[0] {
        return y[0];
    }
    if xn >= x[x.len() - 1] {
        return y[y.len() - 1];
    }
    // Binary search for interval
    let mut lo = 0;
    let mut hi = x.len() - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if x[mid] <= xn {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if xn == x[lo] {
        // A data point has its own value, also when the next value is NaN or infinite.
        return y[lo];
    }
    let t = (xn - x[lo]) / (x[hi] - x[lo]);
    y[lo] + t * (y[hi] - y[lo])
}

/// Natural cubic spline interpolation.
#[derive(Debug, Clone)]
pub struct CubicSpline {
    x: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

/// Errors from building a [`CubicSpline`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum CubicSplineError {
    /// Fewer than 2 data points.
    InsufficientData {
        /// Number of points given.
        n: usize,
    },
    /// `x` and `y` differ in length.
    LengthMismatch {
        /// Length of `x`.
        x: usize,
        /// Length of `y`.
        y: usize,
    },
    /// `x` is not finite and strictly increasing. SciPy raises `ValueError`.
    NotStrictlyIncreasing,
}

impl std::fmt::Display for CubicSplineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CubicSplineError::InsufficientData { n } => {
                write!(f, "need at least 2 data points, got {n}")
            }
            CubicSplineError::LengthMismatch { x, y } => {
                write!(f, "x and y must have same length, got {x} and {y}")
            }
            CubicSplineError::NotStrictlyIncreasing => {
                write!(f, "x must be finite and a strictly increasing sequence")
            }
        }
    }
}

impl std::error::Error for CubicSplineError {}

impl CubicSpline {
    /// Build a natural cubic spline from (x, y) data.
    ///
    /// # Errors
    ///
    /// Returns [`CubicSplineError`] if there are fewer than two points, if `x` and
    /// `y` differ in length, or if `x` is not finite and strictly increasing.
    /// SciPy raises `ValueError` for the last case.
    ///
    /// # Examples
    ///
    /// ```
    /// use scikit::interpolate::CubicSpline;
    ///
    /// let spline = CubicSpline::new(&[0.0, 1.0, 2.0], &[0.0, 1.0, 0.0]).unwrap();
    /// assert!((spline.eval(1.0) - 1.0).abs() < 1e-12);
    /// assert!(CubicSpline::new(&[0.0, 1.0, 1.0], &[0.0, 1.0, 2.0]).is_err());
    /// ```
    pub fn new(x: &[f64], y: &[f64]) -> Result<Self, CubicSplineError> {
        let n = x.len();
        if n < 2 {
            return Err(CubicSplineError::InsufficientData { n });
        }
        if y.len() != n {
            return Err(CubicSplineError::LengthMismatch { x: n, y: y.len() });
        }
        if x.iter().any(|v| !v.is_finite()) || x.windows(2).any(|w| w[1] <= w[0]) {
            return Err(CubicSplineError::NotStrictlyIncreasing);
        }

        let a = y.to_vec();
        let mut h = vec![0.0; n - 1];
        for i in 0..n - 1 {
            h[i] = x[i + 1] - x[i];
        }

        // Solve tridiagonal system for c coefficients
        let mut alpha = vec![0.0; n];
        for i in 1..n - 1 {
            alpha[i] = 3.0 / h[i] * (a[i + 1] - a[i]) - 3.0 / h[i - 1] * (a[i] - a[i - 1]);
        }

        let mut c = vec![0.0; n];
        let mut l = vec![1.0; n];
        let mut mu = vec![0.0; n];
        let mut z = vec![0.0; n];

        for i in 1..n - 1 {
            l[i] = 2.0 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1];
            mu[i] = h[i] / l[i];
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
        }

        for j in (0..n - 1).rev() {
            c[j] = z[j] - mu[j] * c[j + 1];
        }

        let mut b = vec![0.0; n - 1];
        let mut d = vec![0.0; n - 1];
        for i in 0..n - 1 {
            b[i] = (a[i + 1] - a[i]) / h[i] - h[i] * (c[i + 1] + 2.0 * c[i]) / 3.0;
            d[i] = (c[i + 1] - c[i]) / (3.0 * h[i]);
        }

        Ok(Self {
            x: x.to_vec(),
            a,
            b,
            c,
            d,
        })
    }

    /// Evaluate the spline at point `xn`.
    pub fn eval(&self, xn: f64) -> f64 {
        let n = self.x.len();
        let i = if xn <= self.x[0] {
            0
        } else if xn >= self.x[n - 1] {
            n - 2
        } else {
            let mut lo = 0;
            let mut hi = n - 1;
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if self.x[mid] <= xn {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };

        let dx = xn - self.x[i];
        self.a[i] + self.b[i] * dx + self.c[i] * dx * dx + self.d[i] * dx * dx * dx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// numpy: np.interp([1, 1.5], [0, 1, 2], [5, 3, nan]) gives [3, nan].
    #[test]
    fn linear_at_a_data_point_does_not_read_the_next_value() {
        for next in [f64::NAN, f64::INFINITY] {
            let y = [5.0, 3.0, next];
            let out = interp1d(&[0.0, 1.0, 2.0], &y, &[1.0, 1.5], InterpKind::Linear);
            assert_eq!(out[0], 3.0);
            assert!(!out[1].is_finite());
        }
    }

    #[test]
    fn a_nan_query_point_gives_nan_for_each_kind() {
        for kind in [
            InterpKind::Linear,
            InterpKind::CubicSpline,
            InterpKind::Nearest,
        ] {
            let out = interp1d(&[0.0, 1.0, 2.0], &[5.0, 6.0, 8.0], &[f64::NAN, 1.0], kind);
            assert!(out[0].is_nan() && out[1] == 6.0, "{kind:?}: {out:?}");
        }
    }

    #[test]
    fn test_linear_interp_exact() {
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 2.0, 4.0, 6.0];
        let result = interp1d(&x, &y, &[0.5, 1.5, 2.5], InterpKind::Linear);
        assert!((result[0] - 1.0).abs() < 1e-10);
        assert!((result[1] - 3.0).abs() < 1e-10);
        assert!((result[2] - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_linear_interp_boundary() {
        let x = vec![1.0, 2.0, 3.0];
        let y = vec![10.0, 20.0, 30.0];
        let result = interp1d(&x, &y, &[0.0, 4.0], InterpKind::Linear);
        assert!((result[0] - 10.0).abs() < 1e-10); // clamp
        assert!((result[1] - 30.0).abs() < 1e-10); // clamp
    }

    #[test]
    fn test_cubic_spline_passes_through_points() {
        let x = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = vec![0.0, 1.0, 0.0, 1.0, 0.0];
        let spline = CubicSpline::new(&x, &y).unwrap();
        for (&xi, &yi) in x.iter().zip(&y) {
            let got = spline.eval(xi);
            assert!(
                (got - yi).abs() < 1e-10,
                "at x={xi}, expected {yi}, got {got}"
            );
        }
    }

    #[test]
    fn test_cubic_spline_smooth() {
        // Cubic spline of a polynomial should recover it exactly
        let x: Vec<f64> = (0..5).map(|i| i as f64).collect();
        let y: Vec<f64> = x.iter().map(|&v| v * v).collect(); // y = x^2
        let spline = CubicSpline::new(&x, &y).unwrap();
        // Check intermediate points
        assert!((spline.eval(0.5) - 0.25).abs() < 0.1);
        assert!((spline.eval(1.5) - 2.25).abs() < 0.1);
        assert!((spline.eval(2.5) - 6.25).abs() < 0.1);
    }

    #[test]
    fn test_nearest_interp() {
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 10.0, 20.0, 30.0];
        let result = interp1d(&x, &y, &[0.3, 0.6, 1.4, 2.8], InterpKind::Nearest);
        assert!((result[0] - 0.0).abs() < 1e-10); // closer to 0
        assert!((result[1] - 10.0).abs() < 1e-10); // closer to 1
        assert!((result[2] - 10.0).abs() < 1e-10); // closer to 1
        assert!((result[3] - 30.0).abs() < 1e-10); // closer to 3
    }

    #[test]
    fn test_nearest_boundary() {
        let x = vec![1.0, 2.0, 3.0];
        let y = vec![10.0, 20.0, 30.0];
        let result = interp1d(&x, &y, &[0.0, 4.0], InterpKind::Nearest);
        assert!((result[0] - 10.0).abs() < 1e-10); // clamp left
        assert!((result[1] - 30.0).abs() < 1e-10); // clamp right
    }

    #[test]
    fn test_interp1d_cubic() {
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 1.0, 4.0, 9.0];
        let result = interp1d(&x, &y, &[0.5, 1.5], InterpKind::CubicSpline);
        // Should be smooth and within range
        assert!(result[0] > 0.0 && result[0] < 1.0);
        assert!(result[1] > 1.0 && result[1] < 4.0);
    }

    #[test]
    fn test_cubic_spline_rejects_bad_x() {
        // SciPy raises ValueError: x must be strictly increasing.
        let y3 = [0.0, 1.0, 2.0];
        for x in [
            [0.0, 1.0, 1.0],
            [2.0, 0.0, 1.0],
            [2.0, 1.0, 0.0],
            [0.0, f64::NAN, 2.0],
            [0.0, 1.0, f64::INFINITY],
        ] {
            assert_eq!(
                CubicSpline::new(&x, &y3).err(),
                Some(CubicSplineError::NotStrictlyIncreasing)
            );
        }
        assert_eq!(
            CubicSpline::new(&[0.0, 1.0, 1.0, 2.0], &[0.0, 1.0, 2.0, 3.0]).err(),
            Some(CubicSplineError::NotStrictlyIncreasing)
        );
    }

    #[test]
    fn test_cubic_spline_rejects_bad_sizes() {
        let e = CubicSpline::new(&[1.0], &[1.0]).unwrap_err();
        assert_eq!(e, CubicSplineError::InsufficientData { n: 1 });
        assert_eq!(e.to_string(), "need at least 2 data points, got 1");
        let e = CubicSpline::new(&[0.0, 1.0], &[0.0]).unwrap_err();
        assert_eq!(e, CubicSplineError::LengthMismatch { x: 2, y: 1 });
        assert_eq!(e.to_string(), "x and y must have same length, got 2 and 1");
        let e = CubicSpline::new(&[1.0, 1.0], &[0.0, 1.0]).unwrap_err();
        assert_eq!(
            e.to_string(),
            "x must be finite and a strictly increasing sequence"
        );
    }

    #[test]
    #[should_panic(expected = "strictly increasing")]
    fn test_interp1d_cubic_panics_on_duplicate_x() {
        interp1d(
            &[0.0, 1.0, 1.0, 2.0],
            &[0.0, 1.0, 2.0, 3.0],
            &[0.5],
            InterpKind::CubicSpline,
        );
    }
}
