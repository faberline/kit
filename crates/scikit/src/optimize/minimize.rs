//! Minimization algorithms: Nelder-Mead and BFGS.

use super::error::{OptimizeError, Result};

/// Result of a minimization procedure.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MinimizeResult {
    /// Solution vector.
    pub x: Vec<f64>,
    /// Function value at solution.
    pub fun: f64,
    /// Number of iterations.
    pub nit: usize,
    /// Whether the optimization converged.
    pub success: bool,
}

/// Nelder-Mead (downhill simplex) minimization.
///
/// Minimizes `f(x)` starting from `x0` without requiring derivatives.
///
/// The search stops when the spread of the simplex values is below `tol` and
/// no simplex vertex is farther than `tol` from the best vertex in any
/// coordinate.
///
/// `tol` is an absolute value in the units of `f` and of the parameters. For parameters that are
/// far below 1, such as 1e-9, scale them first or give a smaller `tol`. Else the search can stop
/// before it finds the minimum, with `success = true`.
///
/// # Errors
///
/// Returns [`OptimizeError::InvalidInput`] if `x0` is empty.
///
/// # Examples
///
/// ```
/// use scikit::optimize::nelder_mead;
///
/// // Minimum of (x - 1)^2 + (y + 2)^2 is at (1, -2).
/// let f = |p: &[f64]| (p[0] - 1.0).powi(2) + (p[1] + 2.0).powi(2);
/// let r = nelder_mead(f, &[0.0, 0.0], 1000, 1e-10).unwrap();
/// assert!((r.x[0] - 1.0).abs() < 1e-3);
/// assert!((r.x[1] + 2.0).abs() < 1e-3);
/// assert!(r.fun < 1e-6);
/// ```
pub fn nelder_mead<F>(f: F, x0: &[f64], max_iter: usize, tol: f64) -> Result<MinimizeResult>
where
    F: Fn(&[f64]) -> f64,
{
    let n = x0.len();
    if n == 0 {
        return Err(OptimizeError::InvalidInput("empty x0".into()));
    }

    let alpha = 1.0; // reflection
    let gamma = 2.0; // expansion
    let rho = 0.5; // contraction
    let sigma = 0.5; // shrink

    // Initialize simplex: x0 + unit vectors * step
    let mut simplex: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    simplex.push(x0.to_vec());
    for i in 0..n {
        let mut point = x0.to_vec();
        let delta = if point[i].abs() > 1e-10 {
            point[i] * 0.05
        } else {
            1.0
        };
        point[i] += delta;
        simplex.push(point);
    }

    let mut values: Vec<f64> = simplex.iter().map(|p| f(p)).collect();

    for iter in 0..max_iter {
        // Sort by function value
        let mut indices: Vec<usize> = (0..=n).collect();
        // A NaN value ranks as the worst vertex.
        indices.sort_by(|&a, &b| crate::cmp_nan_last(values[a], values[b]));

        let sorted_simplex: Vec<Vec<f64>> = indices.iter().map(|&i| simplex[i].clone()).collect();
        let sorted_values: Vec<f64> = indices.iter().map(|&i| values[i]).collect();
        simplex = sorted_simplex;
        values = sorted_values;

        // Check convergence: both the values and the simplex must be within `tol`.
        let range = values[n] - values[0];
        let diameter = simplex
            .iter()
            .flat_map(|p| p.iter().zip(&simplex[0]).map(|(a, b)| (a - b).abs()))
            .fold(0.0_f64, f64::max);
        if range < tol && diameter <= tol {
            return Ok(MinimizeResult {
                x: simplex[0].clone(),
                fun: values[0],
                nit: iter,
                success: true,
            });
        }

        // Centroid of all points except worst
        let centroid: Vec<f64> = (0..n)
            .map(|j| simplex[..n].iter().map(|p| p[j]).sum::<f64>() / n as f64)
            .collect();

        // Reflection
        let reflected: Vec<f64> = (0..n)
            .map(|j| centroid[j] + alpha * (centroid[j] - simplex[n][j]))
            .collect();
        let f_r = f(&reflected);

        if f_r < values[0] {
            // Try expansion
            let expanded: Vec<f64> = (0..n)
                .map(|j| centroid[j] + gamma * (reflected[j] - centroid[j]))
                .collect();
            let f_e = f(&expanded);
            if f_e < f_r {
                simplex[n] = expanded;
                values[n] = f_e;
            } else {
                simplex[n] = reflected;
                values[n] = f_r;
            }
        } else if f_r < values[n - 1] {
            simplex[n] = reflected;
            values[n] = f_r;
        } else {
            // Contraction
            let contracted: Vec<f64> = (0..n)
                .map(|j| centroid[j] + rho * (simplex[n][j] - centroid[j]))
                .collect();
            let f_c = f(&contracted);
            if f_c < values[n] {
                simplex[n] = contracted;
                values[n] = f_c;
            } else {
                // Shrink
                for i in 1..=n {
                    let base = simplex[0].clone();
                    for (j, b) in base.iter().enumerate() {
                        simplex[i][j] = b + sigma * (simplex[i][j] - b);
                    }
                    values[i] = f(&simplex[i]);
                }
            }
        }
    }

    // The last step can put a better vertex at any place. Without a step the start point stays.
    let last = if max_iter == 0 { 0 } else { n };
    let best = (0..=last)
        .min_by(|&a, &b| crate::cmp_nan_last(values[a], values[b]))
        .unwrap_or(0);
    Ok(MinimizeResult {
        x: simplex[best].clone(),
        fun: values[best],
        nit: max_iter,
        success: false,
    })
}

/// BFGS quasi-Newton minimization.
///
/// Requires both the objective function and its gradient. The search stops with
/// `success = true` when the length of the gradient is below `tol`. It stops with
/// `success = false` after `max_iter` iterations, or when no step along the search
/// direction lowers `f`.
///
/// `tol` is an absolute value in the unit of the gradient. For an `f` with very small values,
/// scale it first or give a smaller `tol`. Else the search can stop before it finds the minimum.
///
/// # Errors
///
/// Returns [`OptimizeError::InvalidInput`] for an empty `x0`, and when `grad` returns a vector
/// whose length is not the length of `x0`.
pub fn bfgs<F, G>(f: F, grad: G, x0: &[f64], max_iter: usize, tol: f64) -> Result<MinimizeResult>
where
    F: Fn(&[f64]) -> f64,
    G: Fn(&[f64]) -> Vec<f64>,
{
    let n = x0.len();
    if n == 0 {
        return Err(OptimizeError::InvalidInput("empty x0".into()));
    }

    let mut x = x0.to_vec();
    let checked_grad = |x: &[f64]| {
        let g = grad(x);
        if g.len() == n {
            Ok(g)
        } else {
            Err(OptimizeError::InvalidInput(format!(
                "grad returned {} values for {n} variables",
                g.len()
            )))
        }
    };
    let mut g = checked_grad(&x)?;

    // Initialize inverse Hessian as identity
    let mut h_inv = vec![vec![0.0; n]; n];
    for (i, row) in h_inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for iter in 0..max_iter {
        let grad_norm: f64 = g.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if grad_norm < tol {
            return Ok(MinimizeResult {
                x: x.clone(),
                fun: f(&x),
                nit: iter,
                success: true,
            });
        }

        // Search direction: p = -H_inv * g
        let p: Vec<f64> = (0..n)
            .map(|i| {
                -h_inv[i]
                    .iter()
                    .zip(g.iter())
                    .map(|(&h, &gi)| h * gi)
                    .sum::<f64>()
            })
            .collect();

        // Line search (backtracking Armijo)
        let mut alpha = 1.0;
        let c1 = 1e-4;
        let f_x = f(&x);
        let slope: f64 = g.iter().zip(p.iter()).map(|(&gi, &pi)| gi * pi).sum();

        let x_new = loop {
            let x_new: Vec<f64> = x
                .iter()
                .zip(p.iter())
                .map(|(&xi, &pi)| xi + alpha * pi)
                .collect();
            if f(&x_new) <= f_x + c1 * alpha * slope {
                break x_new;
            }
            alpha *= 0.5;
            if alpha == 0.0 || x_new == x {
                // No step along `p` lowers `f`: the gradient is wrong or not finite.
                return Ok(MinimizeResult {
                    x,
                    fun: f_x,
                    nit: iter,
                    success: false,
                });
            }
        };

        // Update x
        let s: Vec<f64> = p.iter().map(|&pi| alpha * pi).collect();
        x = x_new;

        // Update gradient
        let g_new = checked_grad(&x)?;
        let y: Vec<f64> = g_new
            .iter()
            .zip(g.iter())
            .map(|(&gn, &go)| gn - go)
            .collect();

        // BFGS update of inverse Hessian
        let sy: f64 = s.iter().zip(y.iter()).map(|(&si, &yi)| si * yi).sum();
        let length = |v: &[f64]| v.iter().map(|e| e * e).sum::<f64>().sqrt();
        if sy > 1e-14 * length(&s) * length(&y) {
            if iter == 0 {
                // The identity has no unit. Give the start matrix the scale of the problem.
                let yy: f64 = y.iter().map(|e| e * e).sum();
                let start = (sy / yy).clamp(f64::MIN_POSITIVE, f64::MAX);
                (0..n).for_each(|i| h_inv[i][i] = start);
            }
            // H_inv update via Sherman-Morrison
            let hy: Vec<f64> = (0..n)
                .map(|i| {
                    h_inv[i]
                        .iter()
                        .zip(y.iter())
                        .map(|(&h, &yi)| h * yi)
                        .sum::<f64>()
                })
                .collect();
            let yhy: f64 = y.iter().zip(hy.iter()).map(|(&yi, &hyi)| yi * hyi).sum();

            for i in 0..n {
                for j in 0..n {
                    h_inv[i][j] +=
                        (sy + yhy) / (sy * sy) * s[i] * s[j] - (hy[i] * s[j] + s[i] * hy[j]) / sy;
                }
            }
        }

        g = g_new;
    }

    Ok(MinimizeResult {
        x: x.clone(),
        fun: f(&x),
        nit: max_iter,
        success: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    type Value<'a> = &'a dyn Fn(&[f64]) -> f64;
    type Gradient<'a> = &'a dyn Fn(&[f64]) -> Vec<f64>;

    /// The expected values are from `scipy.optimize.minimize(method="Nelder-Mead")`. SciPy
    /// counts the start as one iteration (#1661).
    #[test]
    fn nelder_mead_gives_the_best_vertex_at_the_iteration_limit() {
        let f = |p: &[f64]| (p[0] - 3.0).powi(2);
        for (max_iter, x) in [(0, 1.0), (1, 1.15), (2, 1.35), (4, 2.55)] {
            let r = nelder_mead(f, &[1.0], max_iter, 1e-10).unwrap();
            assert!((r.x[0] - x).abs() < 1e-12, "{max_iter}: {r:?}");
            assert_eq!(r.fun, f(&r.x));
            assert!(!r.success);
        }
    }

    /// The units of `x` and `f` do not change the minimum (#1645).
    #[test]
    fn test_bfgs_finds_the_minimum_in_any_unit() {
        for uf in [1.0, 1e-6, 1e6, 1e12] {
            for ux in [1.0, 1e-9, 1e-6, 1e6] {
                let f = |p: &[f64]| {
                    let (a, b) = (p[0] / ux, p[1] / ux);
                    uf * ((1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2))
                };
                let grad = |p: &[f64]| {
                    let (a, b) = (p[0] / ux, p[1] / ux);
                    let d = 200.0 * (b - a * a);
                    vec![uf / ux * (-2.0 * (1.0 - a) - 2.0 * a * d), uf / ux * d]
                };
                let r = bfgs(
                    &f as Value,
                    &grad as Gradient,
                    &[-1.2 * ux, ux],
                    200,
                    1e-6 * uf / ux,
                )
                .unwrap();
                assert!(r.success, "{uf:e} {ux:e}: {r:?}");
                assert!((r.x[0] / ux - 1.0).abs() < 1e-5, "{uf:e} {ux:e}: {r:?}");
            }
        }
    }

    /// A gradient that points the wrong way, or is NaN, ends the search at the last good
    /// point. Before, the result could hold NaN (#1645).
    #[test]
    fn test_bfgs_stops_when_no_step_lowers_the_value() {
        let f = |p: &[f64]| p[0] * p[0];
        for bad in [-2.0, f64::NAN] {
            let grad = |p: &[f64]| vec![bad * p[0]];
            let r = bfgs(&f as Value, &grad as Gradient, &[3.0], 100, 1e-9).unwrap();
            assert!(!r.success);
            assert_eq!((r.x[0], r.fun), (3.0, 9.0));
        }
    }

    /// A start at the minimum, and a search that has too few iterations. On a line the
    /// curvature is 0.
    #[test]
    fn test_bfgs_ends_at_the_minimum_or_at_the_iteration_limit() {
        let grad = |p: &[f64]| vec![2.0 * p[0]];
        let r = bfgs(
            &(|p: &[f64]| p[0] * p[0]) as Value,
            &grad as Gradient,
            &[0.0],
            9,
            1e-9,
        );
        let r = r.unwrap();
        assert!(r.success && r.nit == 0);
        let line = |p: &[f64]| p[0];
        let r = bfgs(
            &line as Value,
            &(|_: &[f64]| vec![1.0]) as Gradient,
            &[0.0],
            3,
            1e-9,
        )
        .unwrap();
        assert!(!r.success && r.nit == 3 && r.x == [-3.0], "{r:?}");
        assert!(bfgs(&line as Value, &grad as Gradient, &[], 3, 1e-9).is_err());
    }

    #[test]
    fn test_nelder_mead_does_not_stop_when_the_start_simplex_has_equal_values() {
        // The start simplex (0,0), (1,0), (0,1) has f = 0.5 at every vertex.
        let f = |p: &[f64]| (p[0] - 0.5).powi(2) + (p[1] - 0.5).powi(2);
        let r = nelder_mead(f, &[0.0, 0.0], 1000, 1e-10).unwrap();
        assert!(r.success && r.nit > 0, "{r:?}");
        assert!(
            (r.x[0] - 0.5).abs() < 1e-4 && (r.x[1] - 0.5).abs() < 1e-4,
            "{r:?}"
        );
        let r = nelder_mead(|p| (p[0] - 0.5).powi(2), &[0.0], 1000, 1e-10).unwrap();
        assert!(r.success && r.nit > 0, "{r:?}");
        assert!((r.x[0] - 0.5).abs() < 1e-4, "{r:?}");
    }

    #[test]
    fn test_nelder_mead_quadratic() {
        // Minimize f(x) = (x-3)^2
        let result = nelder_mead(|x| (x[0] - 3.0).powi(2), &[0.0], 1000, 1e-10).unwrap();
        assert!(result.success);
        assert!((result.x[0] - 3.0).abs() < 1e-4);
    }

    #[test]
    fn test_nelder_mead_rosenbrock() {
        // Rosenbrock: f(x,y) = (1-x)^2 + 100*(y-x^2)^2, min at (1,1)
        let f = |x: &[f64]| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2);
        let result = nelder_mead(f, &[0.0, 0.0], 10000, 1e-10).unwrap();
        assert!((result.x[0] - 1.0).abs() < 0.1);
        assert!((result.x[1] - 1.0).abs() < 0.1);
    }

    #[test]
    fn test_bfgs_quadratic() {
        let f = |x: &[f64]| x[0] * x[0] + x[1] * x[1];
        let grad = |x: &[f64]| vec![2.0 * x[0], 2.0 * x[1]];
        let result = bfgs(f, grad, &[5.0, 3.0], 100, 1e-8).unwrap();
        assert!(result.success);
        assert!(result.x[0].abs() < 1e-4);
        assert!(result.x[1].abs() < 1e-4);
    }

    #[test]
    fn test_bfgs_rosenbrock() {
        let f = |x: &[f64]| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2);
        let grad = |x: &[f64]| {
            vec![
                -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0].powi(2)),
                200.0 * (x[1] - x[0].powi(2)),
            ]
        };
        let result = bfgs(f, grad, &[0.0, 0.0], 500, 1e-8).unwrap();
        assert!((result.x[0] - 1.0).abs() < 0.05);
        assert!((result.x[1] - 1.0).abs() < 0.05);
    }

    #[test]
    fn test_nelder_mead_rejects_empty_start_point() {
        let err = nelder_mead(|_| 0.0, &[], 10, 1e-8).unwrap_err();
        assert!(matches!(err, OptimizeError::InvalidInput(ref m) if m == "empty x0"));
    }

    #[test]
    fn test_nelder_mead_without_iterations_returns_start_point_unconverged() {
        let result = nelder_mead(|x| (x[0] - 3.0).powi(2), &[0.0], 0, 1e-10).unwrap();
        assert!(!result.success);
        assert_eq!(result.nit, 0);
        assert_eq!(result.x, vec![0.0]);
        assert_eq!(result.fun, 9.0);
    }

    #[test]
    fn test_nelder_mead_reports_failure_when_iterations_run_out() {
        let f = |x: &[f64]| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2);
        let result = nelder_mead(f, &[-1.2, 1.0], 3, 1e-12).unwrap();
        assert!(!result.success);
        assert_eq!(result.nit, 3);
        assert_eq!(result.fun, f(&result.x));
        assert!(result.fun <= f(&[-1.2, 1.0]));
    }

    #[test]
    fn test_bfgs_rejects_empty_start_point() {
        let f = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
        let grad = |x: &[f64]| x.iter().map(|v| 2.0 * v).collect::<Vec<f64>>();
        let err = bfgs(f, grad, &[], 10, 1e-8).unwrap_err();
        assert!(matches!(err, OptimizeError::InvalidInput(ref m) if m == "empty x0"));
        // The same functions converge to 0 from a non-empty start point
        let result = bfgs(f, grad, &[1.5], 100, 1e-10).unwrap();
        assert!(result.x[0].abs() < 1e-6, "{:?}", result.x);
    }

    #[test]
    fn test_bfgs_without_iterations_returns_start_point_unconverged() {
        let f = |x: &[f64]| x[0] * x[0] + x[1] * x[1];
        let grad = |x: &[f64]| vec![2.0 * x[0], 2.0 * x[1]];
        let result = bfgs(f, grad, &[5.0, 3.0], 0, 1e-8).unwrap();
        assert!(!result.success);
        assert_eq!(result.nit, 0);
        assert_eq!(result.x, vec![5.0, 3.0]);
        assert_eq!(result.fun, 34.0);
    }

    #[test]
    fn test_bfgs_reports_failure_when_iterations_run_out() {
        let f = |x: &[f64]| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2);
        let grad = |x: &[f64]| {
            vec![
                -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0].powi(2)),
                200.0 * (x[1] - x[0].powi(2)),
            ]
        };
        let result = bfgs(f, grad, &[-1.2, 1.0], 3, 1e-12).unwrap();
        assert!(!result.success);
        assert_eq!(result.nit, 3);
        assert_eq!(result.fun, f(&result.x));
        assert!(result.fun < f(&[-1.2, 1.0]));
    }

    #[test]
    fn bfgs_refuses_a_gradient_of_the_wrong_length() {
        let f = |p: &[f64]| p.iter().map(|v| v * v).sum::<f64>();
        let short = |p: &[f64]| vec![2.0 * p[0]];
        let later = |p: &[f64]| {
            let all: Vec<f64> = p.iter().map(|v| 2.0 * v).collect();
            all[..if p[0] == 1.0 { 2 } else { 1 }].to_vec()
        };
        type Value<'a> = &'a dyn Fn(&[f64]) -> f64;
        type Gradient<'a> = &'a dyn Fn(&[f64]) -> Vec<f64>;
        for grad in [&short as Gradient, &later as Gradient] {
            let error = bfgs(&f as Value, grad, &[1.0, 1.0], 20, 1e-8).unwrap_err();
            assert!(
                error.to_string().contains("1 values for 2 variables"),
                "{error}"
            );
        }
    }
}
