//! Root-finding algorithms: Brent's method and Newton-Raphson.

use super::error::{OptimizeError, Result};

/// Relative tolerance on `x` of the root finders (4 times the machine epsilon,
/// as `scipy.optimize.brentq` uses).
const XRTOL: f64 = 4.0 * f64::EPSILON;

/// True when `x` and `y` are both non-zero and have the same sign.
///
/// Compares the signs, not the product, because the product of two tiny
/// values underflows to zero. NaN is never the same sign as anything.
fn same_sign(x: f64, y: f64) -> bool {
    (x > 0.0 && y > 0.0) || (x < 0.0 && y < 0.0)
}

/// True when `x` and `y` are both non-zero and have opposite signs.
fn opposite_sign(x: f64, y: f64) -> bool {
    (x > 0.0 && y < 0.0) || (x < 0.0 && y > 0.0)
}

/// An error when the value `fx` at `x` is NaN. A NaN has no sign, so the search cannot tell on
/// which side the root is.
fn check_value(x: f64, fx: f64) -> Result<()> {
    if fx.is_nan() {
        return Err(OptimizeError::InvalidInput(format!("f(x) is NaN at x={x}")));
    }
    Ok(())
}

/// Find a root of `f` in the interval `[a, b]` using Brent's method.
///
/// Requires `f(a)` and `f(b)` to have opposite signs.
///
/// `tol` is the tolerance on `x`, not on `f(x)`: the search stops when the
/// bracket is narrower than `tol + 4 * eps * |x|`, or when `f(x)` is exactly
/// zero. The result is within that width of a root. A value that is NaN is an
/// [`OptimizeError::InvalidInput`], as in SciPy.
pub fn brentq<F>(f: F, a: f64, b: f64, tol: f64, max_iter: usize) -> Result<f64>
where
    F: Fn(f64) -> f64,
{
    let mut a = a;
    let mut b = b;
    let mut fa = f(a);
    let mut fb = f(b);

    if same_sign(fa, fb) {
        return Err(OptimizeError::InvalidBounds(
            "f(a) and f(b) must have opposite signs".into(),
        ));
    }
    // An end that is an exact root needs no bracket.
    if fa != 0.0 && fb != 0.0 {
        check_value(a, fa)?;
        check_value(b, fb)?;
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
        if fb == 0.0 {
            return Ok(b);
        }
        if fa == 0.0 {
            return Ok(a);
        }
        if (b - a).abs() < tol + XRTOL * b.abs() {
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
        check_value(s, fs)?;
        d = c;
        c = b;
        fc = fb;

        if opposite_sign(fa, fs) {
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
///
/// `tol` is the tolerance on `x`: the search stops when a Newton step is
/// shorter than `tol + 4 * eps * |x|`, or when `f(x)` is exactly zero.
/// It returns an error when the derivative is exactly zero or the step is not finite.
pub fn newton<F, D>(f: F, df: D, x0: f64, tol: f64, max_iter: usize) -> Result<f64>
where
    F: Fn(f64) -> f64,
    D: Fn(f64) -> f64,
{
    let mut x = x0;

    for iter in 0..max_iter {
        let fx = f(x);
        let dfx = df(x);
        // An exact root (`fx == 0.0`) is a root even where `df` is zero.
        if fx != 0.0 && (dfx == 0.0 || !(fx / dfx).is_finite()) {
            return Err(OptimizeError::InvalidInput(format!(
                "derivative near zero at x={x}, iteration {iter}"
            )));
        }

        let step = if fx == 0.0 { 0.0 } else { fx / dfx };
        x -= step;
        if step.abs() < tol + XRTOL * x.abs() {
            return Ok(x);
        }
    }

    Err(OptimizeError::ConvergenceFailed(max_iter))
}

/// Bisection method for root finding.
///
/// Simpler but slower alternative to Brent's method.
///
/// `tol` is the tolerance on `x`: the search stops when half the bracket is
/// narrower than `tol + 4 * eps * |x|`, or when `f(x)` is exactly zero. An end point where
/// `f` is exactly zero is returned at once. A value that is NaN is an
/// [`OptimizeError::InvalidInput`], as in SciPy.
///
/// When `max_iter` halvings do not reach `tol`, `bisect` returns
/// `OptimizeError::ConvergenceFailed(max_iter)`, as `brentq` and `newton` do
/// (SciPy raises `RuntimeError`). To avoid it, choose `max_iter` of at least
/// `log2((b - a) / tol) + 1`.
pub fn bisect<F>(f: F, a: f64, b: f64, tol: f64, max_iter: usize) -> Result<f64>
where
    F: Fn(f64) -> f64,
{
    let mut a = a;
    let mut b = b;
    let mut fa = f(a);
    let fb = f(b);

    if same_sign(fa, fb) {
        return Err(OptimizeError::InvalidBounds(
            "f(a) and f(b) must have opposite signs".into(),
        ));
    }
    // An end that is an exact root needs no bracket.
    if fa != 0.0 && fb != 0.0 {
        check_value(a, fa)?;
        check_value(b, fb)?;
    }
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }

    for _ in 0..max_iter {
        let mid = (a + b) / 2.0;
        let fmid = f(mid);
        check_value(mid, fmid)?;

        if fmid == 0.0 || ((b - a) / 2.0).abs() < tol + XRTOL * mid.abs() {
            return Ok(mid);
        }

        if opposite_sign(fa, fmid) {
            b = mid;
        } else {
            a = mid;
            fa = fmid;
        }
    }

    Err(OptimizeError::ConvergenceFailed(max_iter))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A NaN at an end or inside the bracket is an error, not a root (#1647).
    #[test]
    fn a_nan_value_is_an_error_for_both_bracket_methods() {
        let inside = |x: f64| {
            if (0.4..0.6).contains(&x) {
                f64::NAN
            } else {
                x - 0.5
            }
        };
        type Method<'a> = &'a dyn Fn(&dyn Fn(f64) -> f64, f64, f64) -> Result<f64>;
        let methods: [Method; 2] = [&|f, a, b| brentq(f, a, b, 1e-9, 100), &|f, a, b| {
            bisect(f, a, b, 1e-9, 100)
        }];
        for solve in methods {
            for (a, b) in [(-1.0, 5.0), (5.0, -1.0)] {
                let err = solve(&f64::ln, a, b).unwrap_err().to_string();
                assert!(err.contains("NaN at x=-1"), "{err}");
            }
            let err = solve(&inside, 0.0, 1.0).unwrap_err().to_string();
            assert!(err.contains("NaN at x=0.5"), "{err}");
            assert!((solve(&f64::ln, 0.5, 5.0).unwrap() - 1.0).abs() < 1e-8);
        }
    }

    #[test]
    fn tiny_function_values_do_not_underflow_the_sign_test() {
        let scaled = |x: f64| 1e-170 * (x - 0.3);
        let root = bisect(scaled, 0.0, 1.0, 1e-12, 200).unwrap();
        assert!((root - 0.3).abs() < 1e-10, "bisect root = {root}");
        let root = brentq(scaled, 0.0, 1.0, 1e-12, 200).unwrap();
        assert!((root - 0.3).abs() < 1e-10, "brentq root = {root}");
        let no_root = |x: f64| 1e-200 * (x * x + 1.0);
        assert!(bisect(no_root, 0.0, 1.0, 1e-12, 200).is_err());
        assert!(brentq(no_root, 0.0, 1.0, 1e-12, 200).is_err());
    }

    #[test]
    fn bisect_errors_when_max_iter_is_used_up() {
        let f = |x: f64| x - 0.3;
        let r = bisect(f, 0.0, 1.0, 0.1, 3);
        assert!(
            matches!(r, Err(OptimizeError::ConvergenceFailed(3))),
            "{r:?}"
        );
        let r = bisect(f, 0.0, 1.0, 1e-12, 0);
        assert!(
            matches!(r, Err(OptimizeError::ConvergenceFailed(0))),
            "{r:?}"
        );
    }

    #[test]
    fn bisect_converging_at_the_last_iteration_is_ok() {
        // The bracket is narrow enough in iteration 4: [0.25, 0.375].
        let root = bisect(|x: f64| x - 0.3, 0.0, 1.0, 0.1, 4).unwrap();
        assert_eq!(root, 0.3125);
    }

    #[test]
    fn test_bisect_reversed_bracket() {
        let root = bisect(|x| x - 0.25, 1.0, 0.0, 1e-12, 100).unwrap();
        assert!((root - 0.25).abs() < 1e-10);
    }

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
        assert!(
            matches!(err, OptimizeError::InvalidInput(ref m) if m == "derivative near zero at x=0, iteration 0"),
            "{err:?}"
        );
    }

    #[test]
    fn test_newton_accepts_a_small_but_nonzero_derivative() {
        let root = newton(|x| 1e-15 * (x - 2.0), |_| 1e-15, 0.0, 1e-10, 50).unwrap();
        assert_eq!(root, 2.0);
    }

    #[test]
    fn test_newton_rejects_a_non_finite_step() {
        let err = newton(|x| x - 1.0, |_| f64::NAN, 0.0, 1e-10, 50).unwrap_err();
        assert!(matches!(err, OptimizeError::InvalidInput(_)), "{err:?}");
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
    fn test_bisect_reports_convergence_failure_when_iterations_run_out() {
        // x^3 - 8 on [0, 5]: three halvings leave [1.875, 2.5], wider than tol.
        // Before, the result was Ok(2.1875), the midpoint of the last bracket.
        let err = bisect(|x| x * x * x - 8.0, 0.0, 5.0, 1e-12, 3).unwrap_err();
        assert!(matches!(err, OptimizeError::ConvergenceFailed(3)));
    }

    #[test]
    fn test_flat_function_roots_use_tolerance_on_x() {
        // f is tiny near the root 3, so |f| < tol far from the root.
        let f = |x: f64| 1e-9 * (x - 3.0);
        let r = brentq(f, 0.0, 10.0, 1e-6, 100).unwrap();
        assert!((r - 3.0).abs() < 1e-6, "brentq {r}");
        let r = bisect(f, 0.0, 10.0, 1e-6, 100).unwrap();
        assert!((r - 3.0).abs() < 1e-6, "bisect {r}");
        let r = newton(f, |_| 1e-9, 0.0, 1e-6, 100).unwrap();
        assert!((r - 3.0).abs() < 1e-6, "newton {r}");
    }

    #[test]
    fn test_exact_zero_at_an_end_or_start_is_returned() {
        assert_eq!(brentq(|x| x - 1.0, 1.0, 4.0, 1e-12, 100).unwrap(), 1.0);
        assert_eq!(brentq(|x| x - 4.0, 1.0, 4.0, 1e-12, 100).unwrap(), 4.0);
        assert_eq!(newton(|x| x - 2.0, |_| 1.0, 2.0, 1e-12, 100).unwrap(), 2.0);
        assert_eq!(bisect(|x| x - 2.0, 0.0, 4.0, 1e-12, 100).unwrap(), 2.0);
    }

    #[test]
    fn test_bisect_returns_an_end_point_that_is_an_exact_root() {
        // One function item for every call: one instantiation reaches every path.
        fn line(x: f64) -> f64 {
            x - 1.0
        }
        assert_eq!(bisect(line, 1.0, 4.0, 1e-12, 100).unwrap(), 1.0);
        assert_eq!(bisect(line, -2.0, 1.0, 1e-12, 100).unwrap(), 1.0);
        assert!((bisect(line, 0.0, 4.0, 1e-12, 100).unwrap() - 1.0).abs() < 1e-9);
        assert!(bisect(line, 2.0, 4.0, 1e-12, 100).is_err());
        assert!(matches!(
            bisect(line, -3.0, 3.0, 1e-12, 1),
            Err(OptimizeError::ConvergenceFailed(1))
        ));
        assert!((bisect(line, 0.0, 4.0, 1e-12, 100).unwrap() - 1.0).abs() < 1e-9);
        assert!((bisect(line, 0.5, 4.0, 1e-12, 100).unwrap() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_newton_returns_an_exact_root_where_the_derivative_is_zero() {
        assert_eq!(newton(|x| x * x, |x| 2.0 * x, 0.0, 1e-12, 10).unwrap(), 0.0);
    }
}
