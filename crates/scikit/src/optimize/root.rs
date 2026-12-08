//! Root-finding algorithms: Brent's method and Newton-Raphson.

use super::error::{OptimizeError, Result};

/// Find a root of `f` in the interval `[a, b]` using Brent's method.
///
/// Requires `f(a)` and `f(b)` to have opposite signs.
pub fn brentq<F>(f: F, a: f64, b: f64, tol: f64, max_iter: usize) -> Result<f64>
where
    F: Fn(f64) -> f64,
{
    let mut a = a;
    let mut b = b;
    let mut fa = f(a);
    let mut fb = f(b);

    if fa * fb > 0.0 {
        return Err(OptimizeError::InvalidBounds(
            "f(a) and f(b) must have opposite signs".into(),
        ));
    }

    if fa.abs() < fb.abs() {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }

    let mut c = a;
    let mut fc = fa;
    let mut mflag = true;
    let mut d = 0.0;

    for _ in 0..max_iter {
        if fb.abs() < tol {
            return Ok(b);
        }
        if fa.abs() < tol {
            return Ok(a);
        }
        if (b - a).abs() < tol {
            return Ok(b);
        }

        let s = if (fa - fc).abs() > 1e-14 && (fb - fc).abs() > 1e-14 {
            // Inverse quadratic interpolation
            a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
        } else {
            // Secant method
            b - fb * (b - a) / (fb - fa)
        };

        // Conditions for bisection
        let cond1 = if a < b {
            !(s > (3.0 * a + b) / 4.0 && s < b)
        } else {
            !(s > b && s < (3.0 * a + b) / 4.0)
        };
        let cond2 = mflag && (s - b).abs() >= (b - c).abs() / 2.0;
        let cond3 = !mflag && (s - b).abs() >= (c - d).abs() / 2.0;
        let cond4 = mflag && (b - c).abs() < tol;
        let cond5 = !mflag && (c - d).abs() < tol;

        let s = if cond1 || cond2 || cond3 || cond4 || cond5 {
            mflag = true;
            (a + b) / 2.0
        } else {
            mflag = false;
            s
        };

        let fs = f(s);
        d = c;
        c = b;
        fc = fb;

        if fa * fs < 0.0 {
            b = s;
            fb = fs;
        } else {
            a = s;
            fa = fs;
        }

        if fa.abs() < fb.abs() {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut fa, &mut fb);
        }
    }

    Err(OptimizeError::ConvergenceFailed(max_iter))
}

/// Newton-Raphson root finding.
///
/// Finds root of `f` using its derivative `df`, starting from `x0`.
pub fn newton<F, D>(f: F, df: D, x0: f64, tol: f64, max_iter: usize) -> Result<f64>
where
    F: Fn(f64) -> f64,
    D: Fn(f64) -> f64,
{
    let mut x = x0;

    for iter in 0..max_iter {
        let fx = f(x);
        if fx.abs() < tol {
            return Ok(x);
        }

        let dfx = df(x);
        if dfx.abs() < 1e-14 {
            return Err(OptimizeError::InvalidInput(format!(
                "derivative near zero at x={x}, iteration {iter}"
            )));
        }

        x -= fx / dfx;
    }

    Err(OptimizeError::ConvergenceFailed(max_iter))
}

/// Bisection method for root finding.
///
/// Simpler but slower alternative to Brent's method.
pub fn bisect<F>(f: F, a: f64, b: f64, tol: f64, max_iter: usize) -> Result<f64>
where
    F: Fn(f64) -> f64,
{
    let mut a = a;
    let mut b = b;
    let mut fa = f(a);

    if fa * f(b) > 0.0 {
        return Err(OptimizeError::InvalidBounds(
            "f(a) and f(b) must have opposite signs".into(),
        ));
    }

    for _ in 0..max_iter {
        let mid = (a + b) / 2.0;
        let fmid = f(mid);

        if fmid.abs() < tol || (b - a) / 2.0 < tol {
            return Ok(mid);
        }

        if fa * fmid < 0.0 {
            b = mid;
        } else {
            a = mid;
            fa = fmid;
        }
    }

    Ok((a + b) / 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_brentq_polynomial() {
        // x^2 - 4 = 0, root at x = 2
        let root = brentq(|x| x * x - 4.0, 0.0, 5.0, 1e-10, 100).unwrap();
        assert!((root - 2.0).abs() < 1e-8);
    }

    #[test]
    fn test_brentq_trig() {
        // sin(x) = 0, root at x = π
        let root = brentq(|x| x.sin(), 3.0, 4.0, 1e-10, 100).unwrap();
        assert!((root - std::f64::consts::PI).abs() < 1e-8);
    }

    #[test]
    fn test_brentq_no_sign_change() {
        let result = brentq(|x| x * x + 1.0, 0.0, 5.0, 1e-10, 100);
        assert!(result.is_err());
    }

    #[test]
    fn test_newton_sqrt2() {
        // x^2 - 2 = 0, root at √2
        let root = newton(|x| x * x - 2.0, |x| 2.0 * x, 1.0, 1e-10, 100).unwrap();
        assert!((root - std::f64::consts::SQRT_2).abs() < 1e-8);
    }

    #[test]
    fn test_bisect() {
        let root = bisect(|x| x * x * x - 8.0, 0.0, 5.0, 1e-10, 100).unwrap();
        assert!((root - 2.0).abs() < 1e-8);
    }

    #[test]
    fn test_brentq_returns_when_bracket_is_narrower_than_tolerance() {
        // Root at 1 + 5e-13. The bracket width 1e-12 is below tol, but |f| is not.
        let root = brentq(|x| 1e6 * (x - 1.0 - 5e-13), 1.0, 1.0 + 1e-12, 1e-10, 100).unwrap();
        assert!((root - (1.0 + 5e-13)).abs() <= 1e-12);
    }

    #[test]
    fn test_brentq_reports_convergence_failure_when_iterations_run_out() {
        let err = brentq(|x| x * x - 4.0, 0.0, 5.0, 1e-12, 1).unwrap_err();
        assert!(matches!(err, OptimizeError::ConvergenceFailed(1)));
    }

    #[test]
    fn test_newton_rejects_zero_derivative() {
        // f(x) = x^2 - 1 has f'(0) = 0, and f(0) = -1 is not a root.
        let err = newton(|x| x * x - 1.0, |x| 2.0 * x, 0.0, 1e-10, 100).unwrap_err();
        match err {
            OptimizeError::InvalidInput(m) => {
                assert_eq!(m, "derivative near zero at x=0, iteration 0");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn test_newton_reports_convergence_failure_when_iterations_run_out() {
        // One step from 1.0 gives 1.5, and |1.5^2 - 2| = 0.25 is above tol.
        let err = newton(|x| x * x - 2.0, |x| 2.0 * x, 1.0, 1e-10, 1).unwrap_err();
        assert!(matches!(err, OptimizeError::ConvergenceFailed(1)));
    }

    #[test]
    fn test_bisect_rejects_interval_without_sign_change() {
        let err = bisect(|x| x * x + 1.0, 0.0, 5.0, 1e-10, 100).unwrap_err();
        assert!(matches!(err, OptimizeError::InvalidBounds(_)));
    }

    #[test]
    fn test_bisect_returns_midpoint_of_last_bracket_when_iterations_run_out() {
        // x^3 - 8 on [0, 5]: the brackets are [0, 2.5], [1.25, 2.5], [1.875, 2.5].
        let root = bisect(|x| x * x * x - 8.0, 0.0, 5.0, 1e-12, 3).unwrap();
        assert!((root - 2.1875).abs() < 1e-12);
    }
}
