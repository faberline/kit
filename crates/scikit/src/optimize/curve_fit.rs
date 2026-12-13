//! Non-linear curve fitting (Levenberg-Marquardt method).

use super::error::{OptimizeError, Result};

/// Result of curve fitting.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CurveFitResult {
    /// Fitted parameters.
    pub params: Vec<f64>,
    /// Residual values at solution.
    pub residuals: Vec<f64>,
    /// Sum of squared residuals.
    pub cost: f64,
    /// Number of iterations.
    pub nit: usize,
    /// Whether the fit converged.
    pub success: bool,
}

/// Fit a model function to data using the Levenberg-Marquardt method.
///
/// The model function `f(x, params) -> y` is fit to `(xdata, ydata)`.
///
/// # Arguments
/// * `model` - Model function: `(x_value, &params) -> predicted_y`
/// * `xdata` - Independent variable values
/// * `ydata` - Observed dependent variable values
/// * `p0` - Initial parameter guess
/// * `max_iter` - Maximum number of iterations
/// * `tol` - Convergence tolerance on the relative parameter change
///
/// The damping scales with the diagonal of `J^T J` (Marquardt). Each
/// iteration tries one step. A step that lowers the cost is taken and the
/// damping falls by a factor of 10. A step that does not is dropped and the
/// damping rises by a factor of 10. The fit stops with `success = true` when
/// a step changes each parameter by at most `tol` times its own size, so the unit
/// of a parameter does not change the result. A change that has no effect on the
/// model above the rounding error is small enough too, for a parameter near 0.
///
/// Returns `OptimizeError::InvalidInput` when a residual is not finite (NaN or
/// infinite) at the current parameters, for example at `p0`. A step is taken only
/// when it lowers the cost, so a step that gives a NaN residual is dropped.
///
/// Subtract a centre from `xdata` that are far from 0 for their spread, such as Unix times. Else
/// the columns of the Jacobian are almost equal: the fit can end with `success = false`, or with
/// `success = true` and wrong parameters, as `scipy.optimize.curve_fit` does for Unix times in
/// milliseconds.
pub fn curve_fit<F>(
    model: F,
    xdata: &[f64],
    ydata: &[f64],
    p0: &[f64],
    max_iter: usize,
    tol: f64,
) -> Result<CurveFitResult>
where
    F: Fn(f64, &[f64]) -> f64,
{
    if xdata.len() != ydata.len() {
        return Err(OptimizeError::InvalidInput(
            "xdata and ydata must have same length".into(),
        ));
    }
    if xdata.is_empty() || p0.is_empty() {
        return Err(OptimizeError::InvalidInput("empty input".into()));
    }

    let n = xdata.len(); // number of data points
    let p = p0.len(); // number of parameters
    let mut params = p0.to_vec();
    let mut lambda = 1e-3; // relative damping

    for iter in 0..max_iter {
        // Compute residuals: r_i = ydata_i - model(xdata_i, params)
        let residuals: Vec<f64> = (0..n)
            .map(|i| ydata[i] - model(xdata[i], &params))
            .collect();
        if residuals.iter().any(|r| !r.is_finite()) {
            return Err(OptimizeError::InvalidInput(
                "a residual is not finite at the current parameters".into(),
            ));
        }

        // Compute Jacobian columns: J[i][j] = d(residual_i)/d(params_j)
        // residual = ydata - model, so J[i][j] = -d(model)/d(params_j)
        let mut jacobian_cols: Vec<Vec<f64>> = Vec::with_capacity(p);
        for j in 0..p {
            let column = |step: f64| -> Vec<f64> {
                // The step is made exact in floating point.
                let mut params_h = params.clone();
                params_h[j] = params[j] + step;
                let eps = params_h[j] - params[j];
                (0..n)
                    .map(|i| -(model(xdata[i], &params_h) - model(xdata[i], &params)) / eps)
                    .collect()
            };
            // The step follows the size of the parameter, so it does not depend on its unit.
            let small = f64::EPSILON.sqrt() * params[j].abs();
            let mut col = if small >= f64::MIN_POSITIVE {
                column(small)
            } else {
                Vec::new()
            };
            // At a value near 0 that step can be too small to change the model.
            if col.iter().all(|d| *d == 0.0) {
                col = column(f64::EPSILON.sqrt() * params[j].abs().max(1.0));
            }
            jacobian_cols.push(col);
        }

        // Bring each column to length 1. Parameters in different units then have the same
        // weight in the linear solve. A zero column stays.
        let col_scale: Vec<f64> = jacobian_cols
            .iter()
            .map(|col| {
                let norm = col.iter().map(|v| v * v).sum::<f64>().sqrt();
                if norm > 0.0 && norm.is_finite() {
                    1.0 / norm
                } else {
                    1.0
                }
            })
            .collect();
        for (col, s) in jacobian_cols.iter_mut().zip(&col_scale) {
            col.iter_mut().for_each(|v| *v *= s);
        }

        // Form J^T * J and J^T * r
        let mut jt_j = vec![0.0; p * p];
        let mut jt_r = vec![0.0; p];
        for j in 0..p {
            for k in 0..p {
                jt_j[j * p + k] = jacobian_cols[j]
                    .iter()
                    .zip(jacobian_cols[k].iter())
                    .map(|(&a, &b)| a * b)
                    .sum();
            }
            jt_r[j] = jacobian_cols[j]
                .iter()
                .zip(residuals.iter())
                .map(|(&ji, &r)| ji * r)
                .sum();
        }

        // Marquardt damping: lambda times the diagonal of J^T J.
        let diag: Vec<f64> = (0..p).map(|i| jt_j[i * p + i]).collect();
        for i in 0..p {
            jt_j[i * p + i] += lambda * diag[i];
        }

        // Damped step: (J^T J + lambda diag(J^T J)) * delta = -J^T r
        let neg_jt_r: Vec<f64> = jt_r.iter().map(|v| -v).collect();
        let mut delta = solve_linear(p, &jt_j, &neg_jt_r);
        for (d, s) in delta.iter_mut().zip(&col_scale) {
            *d *= s;
        }

        // Take the step only when it lowers the cost.
        let trial: Vec<f64> = (0..p).map(|i| params[i] + delta[i]).collect();
        let trial_cost: f64 = (0..n)
            .map(|i| (ydata[i] - model(xdata[i], &trial)).powi(2))
            .sum();
        let cost: f64 = residuals.iter().map(|r| r * r).sum();
        let accepted = trial_cost < cost;
        lambda = if accepted {
            (lambda / 10.0).max(1e-12)
        } else {
            (lambda * 10.0).min(1e12)
        };
        // The model cannot show a change of a parameter that is below its rounding error.
        let size = ydata.iter().map(|y| y * y).sum::<f64>().sqrt();
        let converged = delta.iter().zip(&trial).zip(&col_scale).all(|((d, p), s)| {
            d.abs() < tol * p.abs() || (tol > 0.0 && d.abs() / s <= f64::EPSILON * size)
        });
        let next = if accepted { trial } else { params.clone() };
        params = next;

        if converged {
            let residuals: Vec<f64> = (0..n)
                .map(|i| ydata[i] - model(xdata[i], &params))
                .collect();
            let cost = residuals.iter().map(|r| r * r).sum();
            return Ok(CurveFitResult {
                params,
                residuals,
                cost,
                nit: iter,
                success: true,
            });
        }
    }

    let residuals: Vec<f64> = (0..n)
        .map(|i| ydata[i] - model(xdata[i], &params))
        .collect();
    let cost = residuals.iter().map(|r| r * r).sum();

    Ok(CurveFitResult {
        params,
        residuals,
        cost,
        nit: max_iter,
        success: false,
    })
}

/// Simple Gaussian elimination for small systems.
fn solve_linear(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut aug = vec![0.0; n * (n + 1)];
    for i in 0..n {
        for j in 0..n {
            aug[i * (n + 1) + j] = a[i * n + j];
        }
        aug[i * (n + 1) + n] = b[i];
    }

    // A pivot is negligible only relative to the scale of the matrix.
    let scale = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let tiny = f64::EPSILON * scale * n as f64;

    // Forward elimination
    for k in 0..n {
        let mut max_idx = k;
        let mut max_val = aug[k * (n + 1) + k].abs();
        for i in k + 1..n {
            let v = aug[i * (n + 1) + k].abs();
            if v > max_val {
                max_val = v;
                max_idx = i;
            }
        }
        if max_idx != k {
            for j in 0..=n {
                aug.swap(k * (n + 1) + j, max_idx * (n + 1) + j);
            }
        }
        let pivot = aug[k * (n + 1) + k];
        if pivot.abs() <= tiny {
            continue;
        }
        for i in k + 1..n {
            let factor = aug[i * (n + 1) + k] / pivot;
            for j in k..=n {
                aug[i * (n + 1) + j] -= factor * aug[k * (n + 1) + j];
            }
        }
    }

    // Back substitution
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let pivot = aug[i * (n + 1) + i];
        if pivot.abs() <= tiny {
            continue;
        }
        x[i] = aug[i * (n + 1) + n];
        for j in i + 1..n {
            x[i] -= aug[i * (n + 1) + j] * x[j];
        }
        x[i] /= pivot;
    }
    x
}

#[cfg(test)]
mod tests {
    type Model<'a> = &'a dyn Fn(f64, &[f64]) -> f64;

    /// The model does not use the second parameter, so its column is zero and it stays.
    #[test]
    fn a_parameter_that_the_model_does_not_use_keeps_its_start_value() {
        let model = |x: f64, p: &[f64]| p[0] * x;
        let r = curve_fit(
            &model as Model,
            &[1.0, 2.0],
            &[3.0, 6.0],
            &[1.0, 7.0],
            100,
            1e-12,
        )
        .unwrap();
        assert!(r.success && (r.params[0] - 3.0).abs() < 1e-9, "{r:?}");
        assert_eq!(r.params[1], 7.0);
    }

    #[test]
    fn solve_linear_swaps_the_rows_for_a_zero_pivot() {
        assert_eq!(
            solve_linear(2, &[0.0, 1.0, 2.0, 0.0], &[3.0, 8.0]),
            [4.0, 3.0]
        );
    }

    /// The unit of the time and of the amplitude does not change the fit (#1645).
    #[test]
    fn the_units_of_the_data_do_not_change_the_fit() {
        let model = |x: f64, p: &[f64]| p[0] * (-p[1] * x).exp() + p[2];
        for time in [1.0, 1e-9, 1e-6, 1e6, 1e9] {
            for unit in [1.0, 1e-12, 1e-6, 1e6, 1e12] {
                let want = [2.0 * unit, 0.5 / time, unit];
                let x: Vec<f64> = (0..40).map(|i| f64::from(i) * 0.25 * time).collect();
                let y: Vec<f64> = x.iter().map(|&v| model(v, &want)).collect();
                let p0 = [unit, 0.2 / time, 0.3 * unit];
                let r = curve_fit(&model as Model, &x, &y, &p0, 100, 0.0).unwrap();
                for (got, want) in r.params.iter().zip(want) {
                    assert!(
                        (got / want - 1.0).abs() < 1e-9,
                        "{time:e} {unit:e}: {:?}",
                        r.params
                    );
                }
            }
        }
    }

    /// The difference step of a start value near 0 changes the model (#1645).
    #[test]
    fn the_unit_of_the_parameters_does_not_stop_the_fit_early() {
        // A rate of 3e-9 is far below `tol`. The old test compared a step with `tol` itself.
        let x: Vec<f64> = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
            .iter()
            .map(|v| v * 1e-9)
            .collect();
        let y: Vec<f64> = x.iter().map(|s| 3e-9 * s / (8e-9 + s)).collect();
        let rate = |s: f64, p: &[f64]| p[0] * s / (p[1] + s);
        let r = curve_fit(rate, &x, &y, &[1e-9, 2e-9], 100, 1e-8).unwrap();
        assert!(r.success, "{r:?}");
        assert!((r.params[0] / 3e-9 - 1.0).abs() < 1e-9, "{r:?}");
        assert!((r.params[1] / 8e-9 - 1.0).abs() < 1e-9, "{r:?}");
    }

    #[test]
    fn a_parameter_with_the_value_zero_converges() {
        let x: Vec<f64> = (0..20).map(|i| i as f64 * 0.3).collect();
        for slope in [0.0, 2.0] {
            let y: Vec<f64> = x.iter().map(|v| slope * v).collect();
            let r = curve_fit(|x, p| p[0] + p[1] * x, &x, &y, &[1.0, 1.0], 100, 1e-8).unwrap();
            assert!(r.success, "{r:?}");
            assert!(r.params[0].abs() < 1e-9, "{r:?}");
            assert!((r.params[1] - slope).abs() < 1e-9, "{r:?}");
        }
    }

    #[test]
    fn a_start_value_near_zero_still_moves() {
        for p0 in [0.0, 1e-300, 1e-20, 1e-8] {
            let model = |x: f64, p: &[f64]| p[0] * x + 1.0;
            let r = curve_fit(
                &model as Model,
                &[1.0, 2.0, 3.0],
                &[3.0, 5.0, 7.0],
                &[p0],
                100,
                1e-12,
            )
            .unwrap();
            assert!(
                r.success && (r.params[0] - 2.0).abs() < 1e-9,
                "{p0:e}: {r:?}"
            );
        }
    }

    #[test]
    fn small_scale_jacobian_converges() {
        // x of 1e-8 gives J^T J near 1e-15, below the old absolute pivot limit.
        let r = curve_fit(
            |x, p| p[0] * x,
            &[1e-8, 2e-8, 3e-8],
            &[1.0, 2.0, 3.0],
            &[0.0],
            1000,
            1e-10,
        )
        .unwrap();
        assert!(r.success);
        assert!((r.params[0] - 1e8).abs() < 1e2, "{:?}", r.params);
    }

    use super::*;

    #[test]
    fn non_finite_residual_is_an_error() {
        // One model closure for all calls: the error path and the normal path
        // then run in the same copy of `curve_fit`.
        let model = |x: f64, p: &[f64]| (p[0] * x).ln();
        let x = [1.0, 2.0, 3.0];
        // A finite start gives a fit: ln(p x) = ln(x) + ln(p), so p = 1.
        let ok = curve_fit(
            model,
            &x,
            &[0.0, 2.0_f64.ln(), 3.0_f64.ln()],
            &[2.0],
            200,
            1e-10,
        );
        assert!((ok.unwrap().params[0] - 1.0).abs() < 1e-6);
        // A NaN in ydata.
        let r = curve_fit(model, &x, &[0.0, f64::NAN, 1.1], &[1.0], 100, 1e-8);
        assert!(r.unwrap_err().to_string().contains("not finite"));
        // The model is NaN at p0.
        let r = curve_fit(model, &x, &[0.0, 0.7, 1.1], &[-1.0], 100, 1e-8);
        assert!(r.unwrap_err().to_string().contains("not finite"));
    }

    #[test]
    fn small_jacobian_converges() {
        // y = p x with x ~ 1e-4: J^T J = 1.4e-7, far below the old fixed damping 1e-3.
        // The answer is p = 1e4. SciPy converges in one or two iterations.
        let x = [1e-4, 2e-4, 3e-4];
        let y = [1.0, 2.0, 3.0];
        let fit = curve_fit(|x, p| p[0] * x, &x, &y, &[0.0], 1000, 1e-10).unwrap();
        assert!(fit.success);
        assert!(fit.nit < 20, "nit {}", fit.nit);
        assert!((fit.params[0] - 1e4).abs() < 1e-2, "{:?}", fit.params);
    }

    #[test]
    fn large_parameter_uses_relative_step() {
        let x = [1.0, 2.0, 3.0];
        let y = [2e9, 4e9, 6e9];
        let r = curve_fit(|x, p| p[0] * x, &x, &y, &[1e9], 100, 1e-10).unwrap();
        assert!((r.params[0] - 2e9).abs() / 2e9 < 1e-6, "{:?}", r.params);
    }

    #[test]
    fn test_curve_fit_linear() {
        // Fit y = a*x + b to data
        let xdata: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let ydata: Vec<f64> = xdata.iter().map(|&x| 2.0 * x + 3.0).collect();
        let model = |x: f64, p: &[f64]| p[0] * x + p[1];

        let result = curve_fit(model, &xdata, &ydata, &[0.0, 0.0], 100, 1e-8).unwrap();
        assert!(result.success);
        assert!((result.params[0] - 2.0).abs() < 0.1);
        assert!((result.params[1] - 3.0).abs() < 0.1);
    }

    #[test]
    fn test_curve_fit_exponential() {
        // Fit y = a * exp(b * x)
        let xdata: Vec<f64> = (0..10).map(|i| i as f64 * 0.5).collect();
        let ydata: Vec<f64> = xdata.iter().map(|&x| 2.0 * (0.5 * x).exp()).collect();
        let model = |x: f64, p: &[f64]| p[0] * (p[1] * x).exp();

        let result = curve_fit(model, &xdata, &ydata, &[1.0, 0.3], 200, 1e-8).unwrap();
        assert!((result.params[0] - 2.0).abs() < 0.5);
        assert!((result.params[1] - 0.5).abs() < 0.3);
    }

    #[test]
    fn test_curve_fit_empty() {
        let result = curve_fit(|_, _| 0.0, &[], &[], &[1.0], 10, 1e-8);
        assert!(result.is_err());
    }

    #[test]
    fn test_curve_fit_rejects_empty_input() {
        let model = |x: f64, p: &[f64]| p[0] * x;
        let err = curve_fit(model, &[], &[], &[1.0], 10, 1e-8).unwrap_err();
        assert!(matches!(err, OptimizeError::InvalidInput(ref m) if m == "empty input"));
        let err = curve_fit(model, &[1.0], &[2.0], &[], 10, 1e-8).unwrap_err();
        assert!(matches!(err, OptimizeError::InvalidInput(ref m) if m == "empty input"));
        // The same model fits when the input is not empty: y = 2 x
        let fit = curve_fit(
            model,
            &[1.0, 2.0, 3.0],
            &[2.0, 4.0, 6.0],
            &[1.0],
            100,
            1e-10,
        )
        .unwrap();
        assert!((fit.params[0] - 2.0).abs() < 1e-6, "{:?}", fit.params);
    }

    #[test]
    fn test_solve_linear_singular_system_sets_free_unknown_to_zero() {
        // x + y = 2 twice. The free unknown y is 0, so x = 2.
        let x = solve_linear(2, &[1.0, 1.0, 1.0, 1.0], &[2.0, 2.0]);
        assert_eq!(x, vec![2.0, 0.0]);
    }
}
