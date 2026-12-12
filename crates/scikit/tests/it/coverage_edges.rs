//! Coverage tests for edge paths that the other tests do not reach.
//!
//! llvm-cov counts a generic function by its best instantiation, and each
//! closure literal is a new type. So the optimize tests pass one named `fn`
//! to each solver and drive all of its paths with that one function.
//! Expected values are computed by hand.

#[cfg(feature = "optimize")]
mod optimize {
    use scikit::optimize::{bfgs, bisect, brentq, curve_fit, nelder_mead, newton, OptimizeError};

    /// 100 (x^3 - 1) below 10, NaN from 10. The only root is x = 1.
    fn cubic(x: f64) -> f64 {
        if x >= 10.0 {
            f64::NAN
        } else {
            100.0 * (x * x * x - 1.0)
        }
    }

    fn square_minus_two(x: f64) -> f64 {
        x * x - 2.0
    }

    fn square_minus_two_prime(x: f64) -> f64 {
        2.0 * x
    }

    fn line(x: f64, p: &[f64]) -> f64 {
        p[0] + p[1] * x
    }

    fn rosen(x: &[f64]) -> f64 {
        (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)
    }

    fn rosen_grad(x: &[f64]) -> Vec<f64> {
        vec![
            -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]),
            200.0 * (x[1] - x[0] * x[0]),
        ]
    }

    #[test]
    fn brentq_covers_each_exit_with_one_function() {
        // Same sign at both ends.
        let r = brentq(cubic, 2.0, 3.0, 1e-12, 100);
        assert!(matches!(r, Err(OptimizeError::InvalidBounds(_))), "{r:?}");

        // A plain bracket finds the root.
        let r = brentq(cubic, 0.0, 3.0, 1e-12, 100).unwrap();
        assert!((r - 1.0).abs() < 1e-9, "{r}");

        // f(a) = 0 and f(b) = NaN: no swap, so the root is `a`.
        assert_eq!(brentq(cubic, 1.0, 20.0, 1e-12, 100).unwrap(), 1.0);

        // f(b) = 0: the root is `b`.
        assert_eq!(brentq(cubic, 0.0, 1.0, 1e-12, 100).unwrap(), 1.0);

        // |b - a| = 0.004 < tol, but |f(b)| ~ 0.6 >= tol: the bracket is
        // small enough, so the result is `b`, the end with the smaller |f|.
        let r = brentq(cubic, 0.998, 1.002, 0.01, 100).unwrap();
        assert_eq!(r, 0.998);

        // No iteration is allowed.
        let r = brentq(cubic, 0.0, 3.0, 1e-12, 0);
        assert!(
            matches!(r, Err(OptimizeError::ConvergenceFailed(0))),
            "{r:?}"
        );
    }

    #[test]
    fn newton_covers_each_exit_with_one_function_pair() {
        let r = newton(square_minus_two, square_minus_two_prime, 1.0, 1e-12, 50).unwrap();
        assert!((r - 2.0_f64.sqrt()).abs() < 1e-12, "{r}");

        let r = newton(square_minus_two, square_minus_two_prime, 0.0, 1e-12, 50);
        assert!(matches!(r, Err(OptimizeError::InvalidInput(_))), "{r:?}");

        let r = newton(square_minus_two, square_minus_two_prime, 1.0, 1e-12, 0);
        assert!(
            matches!(r, Err(OptimizeError::ConvergenceFailed(0))),
            "{r:?}"
        );
    }

    #[test]
    fn bisect_covers_each_exit_with_one_function() {
        let r = bisect(cubic, 2.0, 3.0, 1e-12, 100);
        assert!(matches!(r, Err(OptimizeError::InvalidBounds(_))), "{r:?}");

        let r = bisect(cubic, 0.0, 3.0, 1e-12, 200).unwrap();
        assert!((r - 1.0).abs() < 1e-9, "{r}");

        // Three halvings: [0, 3] -> [0, 1.5] -> [0.75, 1.5] -> [0.75, 1.125].
        assert_eq!(bisect(cubic, 0.0, 3.0, 1e-12, 3).unwrap(), 0.9375);
    }

    #[test]
    fn curve_fit_covers_each_exit_with_one_model() {
        let x = [0.0, 1.0, 2.0, 3.0];
        let y = [1.0, 3.0, 5.0, 7.0];

        let r = curve_fit(line, &x, &y[..3], &[0.0, 0.0], 100, 1e-10);
        assert!(matches!(r, Err(OptimizeError::InvalidInput(_))), "{r:?}");

        let r = curve_fit(line, &[], &[], &[0.0, 0.0], 100, 1e-10);
        assert!(matches!(r, Err(OptimizeError::InvalidInput(_))), "{r:?}");

        // y = 1 + 2 x exactly.
        let fit = curve_fit(line, &x, &y, &[0.0, 0.0], 100, 1e-10).unwrap();
        assert!(fit.success);
        assert!((fit.params[0] - 1.0).abs() < 1e-6, "{:?}", fit.params);
        assert!((fit.params[1] - 2.0).abs() < 1e-6, "{:?}", fit.params);

        // tol = 0 never stops early. Once the fit is exact, a step cannot
        // lower the cost, so the solver drops it and raises the damping.
        let fit = curve_fit(line, &x, &y, &[0.0, 0.0], 50, 0.0).unwrap();
        assert!(!fit.success);
        assert_eq!(fit.nit, 50);
        assert!((fit.params[0] - 1.0).abs() < 1e-6, "{:?}", fit.params);
        assert!((fit.params[1] - 2.0).abs() < 1e-6, "{:?}", fit.params);

        let fit = curve_fit(line, &x, &y, &[0.0, 0.0], 1, 1e-10).unwrap();
        assert!(!fit.success);
        assert_eq!(fit.nit, 1);
    }

    #[test]
    fn nelder_mead_covers_each_path_with_one_function() {
        let r = nelder_mead(rosen, &[], 100, 1e-12);
        assert!(matches!(r, Err(OptimizeError::InvalidInput(_))), "{r:?}");

        // A zero start coordinate uses a unit simplex step.
        let m = nelder_mead(rosen, &[0.0, 0.0], 5000, 1e-14).unwrap();
        assert!(m.success);
        assert!((m.x[0] - 1.0).abs() < 1e-3, "{:?}", m.x);
        assert!((m.x[1] - 1.0).abs() < 1e-3, "{:?}", m.x);

        let m = nelder_mead(rosen, &[-1.2, 1.0], 3, 1e-14).unwrap();
        assert!(!m.success);
        assert_eq!(m.nit, 3);
    }

    #[test]
    fn bfgs_covers_each_exit_with_one_function_pair() {
        let r = bfgs(rosen, rosen_grad, &[], 100, 1e-8);
        assert!(matches!(r, Err(OptimizeError::InvalidInput(_))), "{r:?}");

        let m = bfgs(rosen, rosen_grad, &[-1.2, 1.0], 2000, 1e-8).unwrap();
        assert!(m.success);
        assert!((m.x[0] - 1.0).abs() < 1e-6, "{:?}", m.x);
        assert!((m.x[1] - 1.0).abs() < 1e-6, "{:?}", m.x);

        let m = bfgs(rosen, rosen_grad, &[-1.2, 1.0], 1, 1e-8).unwrap();
        assert!(!m.success);
        assert_eq!(m.nit, 1);
    }
}

#[cfg(feature = "sparse")]
mod sparse {
    use scikit::sparse::CsrMatrix;

    #[test]
    fn density_of_a_matrix_with_no_rows_is_zero() {
        let m = CsrMatrix::new(0, 3, vec![0], vec![], vec![]).unwrap();
        assert_eq!(m.density(), 0.0);
    }
}

#[cfg(feature = "spatial")]
mod spatial {
    use scikit::spatial::convex_hull_area;

    #[test]
    fn hull_area_of_fewer_than_three_hull_points_is_zero() {
        assert_eq!(convex_hull_area(&[(0.0, 0.0), (1.0, 1.0)]), 0.0);
        // Collinear points give a hull of two points.
        assert_eq!(convex_hull_area(&[(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)]), 0.0);
    }
}

#[cfg(feature = "signal")]
mod signal {
    use scikit::signal::stft;

    #[test]
    #[should_panic(expected = "signal length (3) must be >= window_size (4)")]
    fn stft_of_a_signal_shorter_than_the_window_panics() {
        let _ = stft(&[1.0, 2.0, 3.0], 4, 2, 1.0);
    }
}

#[test]
fn linear_regression_fits_20000_rows_with_thin_memory() {
    use arraykit::NdArray;
    use scikit::linear_model::LinearRegression;
    let rows = 20_000;
    let mut x = Vec::with_capacity(rows * 2);
    let mut y = Vec::with_capacity(rows);
    for i in 0..rows {
        let t = i as f64 / rows as f64;
        let u = (t * 11.0).sin();
        x.extend([t, u]);
        y.push(4.0 * t - 2.0 * u + 1.5);
    }
    let x = NdArray::new(x, vec![rows, 2]).unwrap();
    let y = NdArray::new(y, vec![rows]).unwrap();
    let mut model = LinearRegression::new();
    model.fit(&x, &y).unwrap();
    assert!((model.coef()[0] - 4.0).abs() < 1e-8);
    assert!((model.coef()[1] + 2.0).abs() < 1e-8);
    assert!((model.intercept() - 1.5).abs() < 1e-8);
}
