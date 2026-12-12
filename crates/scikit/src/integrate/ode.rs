//! ODE solvers (Euler, RK4, adaptive RK45).

/// Result of an ODE solver.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OdeResult {
    /// Time points.
    pub t: Vec<f64>,
    /// Solution values at each time point.
    /// For a system of n equations, `y[i]` is a vector of length n.
    pub y: Vec<Vec<f64>>,
    /// Whether the solver succeeded.
    pub success: bool,
    /// Number of function evaluations.
    pub nfev: usize,
}

/// ODE solver method.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum OdeSolver {
    /// Forward Euler (first order).
    Euler,
    /// Classic Runge-Kutta (fourth order).
    RK4,
    /// Adaptive Runge-Kutta-Fehlberg (fourth/fifth order).
    RK45,
}

/// Solve an initial value problem: dy/dt = f(t, y), y(t0) = y0.
///
/// # Arguments
///
/// * `f` - Right-hand side function f(t, y) -> dy/dt
/// * `t_span` - (t0, t_final); the solvers integrate forward only
/// * `y0` - Initial condition
/// * `solver` - Which solver to use
/// * `max_step` - The step of Euler and RK4, and the largest step of RK45. It must be positive.
///   Euler and RK4 need a finite value. RK45 estimates its first step, and
///   `f64::INFINITY` is valid, as in SciPy. A step of RK45 is never longer than 1/10 of the span.
///   RK45 sees `f` only at its points, so it can step over an event that is shorter than about 1/20
///   of the span. Give a `max_step` below the length of the event
/// * `rtol` - Relative error that one step may have (for adaptive solvers)
/// * `atol` - Absolute error that one step may have (for adaptive solvers), in the unit of the
///   state. The limit for a step is `atol + rtol * |y|`, as in SciPy. Give a value far below the
///   smallest state that matters: 1e-6 is larger than a whole state of 1e-9. With 0, only `rtol`
///   counts, and a state that goes through 0 can stop the solver
///
/// Euler and RK4 do not read `rtol` and `atol`.
///
/// `success` is `false` (with the initial point as the only result) when
/// `max_step` is not valid, when `t_final < t0`, when a time
/// is not finite, when Euler or RK4 needs more than 10 million steps, or when `rtol` or `atol` of
/// RK45 is negative or not finite. Euler and RK4 also
/// give `success = false` when the step is below the spacing of `t`. Every solver gives
/// `success = false` (with the points computed so far) when `f` returns a vector whose length is not
/// `y0.len()`.
///
/// # Example
///
/// ```
/// use scikit::integrate::{solve_ivp, OdeSolver};
///
/// // dy/dt = -y, y(0) = 1 => y(t) = e^(-t)
/// let result = solve_ivp(
///     |_t, y| vec![-y[0]],
///     (0.0, 1.0),
///     &[1.0],
///     OdeSolver::RK4,
///     0.01,
///     1e-6,
///     1e-9,
/// );
/// assert!(result.success);
/// let y_final = result.y.last().unwrap()[0];
/// assert!((y_final - (-1.0_f64).exp()).abs() < 1e-4);
/// ```
pub fn solve_ivp<F>(
    f: F,
    t_span: (f64, f64),
    y0: &[f64],
    solver: OdeSolver,
    max_step: f64,
    rtol: f64,
    atol: f64,
) -> OdeResult
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    // The solvers integrate forward only. Input that cannot give a result
    // returns the initial point with `success = false`.
    let (t0, tf) = t_span;
    let tolerance = |v: f64| v.is_finite() && v >= 0.0;
    let valid = t0.is_finite()
        && tf.is_finite()
        && tf >= t0
        && max_step > 0.0
        && match solver {
            OdeSolver::RK45 => tolerance(rtol) && tolerance(atol),
            OdeSolver::Euler | OdeSolver::RK4 => {
                max_step.is_finite() && (tf - t0) / max_step <= MAX_FIXED_STEPS
            }
        };
    if !valid {
        return OdeResult {
            t: vec![t0],
            y: vec![y0.to_vec()],
            success: false,
            nfev: 0,
        };
    }
    solve_dyn(&f, t_span, y0, solver, max_step, rtol, atol)
}

/// The largest number of steps of Euler and RK4. Each step stays in memory, so a step that is
/// much too small would take all of it.
const MAX_FIXED_STEPS: f64 = 1e7;

type Rhs<'a> = &'a dyn Fn(f64, &[f64]) -> Vec<f64>;

/// The solvers take a trait object, so that each one has one instantiation.
fn solve_dyn(
    f: Rhs<'_>,
    t_span: (f64, f64),
    y0: &[f64],
    solver: OdeSolver,
    max_step: f64,
    rtol: f64,
    atol: f64,
) -> OdeResult {
    // A derivative of the wrong length sets `bad`. The wrapper returns zeros
    // so that the step functions do not panic; each solver then stops.
    let bad = std::cell::Cell::new(false);
    let checked = |t: f64, y: &[f64]| {
        let dy = f(t, y);
        if dy.len() == y.len() {
            dy
        } else {
            bad.set(true);
            vec![0.0; y.len()]
        }
    };
    let checked: Rhs<'_> = &checked;
    match solver {
        OdeSolver::Euler => euler_solve(&checked, t_span, y0, max_step, &bad),
        OdeSolver::RK4 => rk4_solve(&checked, t_span, y0, max_step, &bad),
        OdeSolver::RK45 => rk45_solve(&checked, t_span, y0, max_step, (rtol, atol), &bad),
    }
}

/// Forward Euler method.
///
/// # Panics
///
/// Panics when `f` returns a vector whose length is not `y.len()`.
pub fn euler<F>(f: &F, t: f64, y: &[f64], dt: f64) -> Vec<f64>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    let dy = f(t, y);
    assert_eq!(dy.len(), y.len(), "f must return y.len() values");
    y.iter()
        .zip(dy.iter())
        .map(|(&yi, &dyi)| yi + dt * dyi)
        .collect()
}

/// Classic Runge-Kutta (RK4) step.
///
/// # Panics
///
/// Panics when `f` returns a vector whose length is not `y.len()`.
pub fn rk4<F>(f: &F, t: f64, y: &[f64], dt: f64) -> Vec<f64>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    let n = y.len();
    let k1 = f(t, y);
    assert_eq!(k1.len(), n, "f must return y.len() values");

    let y2: Vec<f64> = (0..n).map(|i| y[i] + 0.5 * dt * k1[i]).collect();
    let k2 = f(t + 0.5 * dt, &y2);
    assert_eq!(k2.len(), n, "f must return y.len() values");

    let y3: Vec<f64> = (0..n).map(|i| y[i] + 0.5 * dt * k2[i]).collect();
    let k3 = f(t + 0.5 * dt, &y3);
    assert_eq!(k3.len(), n, "f must return y.len() values");

    let y4: Vec<f64> = (0..n).map(|i| y[i] + dt * k3[i]).collect();
    let k4 = f(t + dt, &y4);
    assert_eq!(k4.len(), n, "f must return y.len() values");

    (0..n)
        .map(|i| y[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
        .collect()
}

fn euler_solve<F>(
    f: &F,
    t_span: (f64, f64),
    y0: &[f64],
    dt: f64,
    bad: &std::cell::Cell<bool>,
) -> OdeResult
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    let (t0, tf) = t_span;
    let mut t_vals = vec![t0];
    let mut y_vals = vec![y0.to_vec()];
    let mut t = t0;
    let mut y = y0.to_vec();
    let mut nfev = 0;
    let mut success = true;

    while t < tf {
        let step = dt.min(tf - t);
        if t + step == t {
            // The step is below the spacing of `t`: `t` cannot advance.
            success = false;
            break;
        }
        let y_next = euler(f, t, &y, step);
        nfev += 1;
        if bad.get() {
            // `f` returned a vector of the wrong length.
            success = false;
            break;
        }
        y = y_next;
        t += step;
        t_vals.push(t);
        y_vals.push(y.clone());
    }

    OdeResult {
        t: t_vals,
        y: y_vals,
        success,
        nfev,
    }
}

fn rk4_solve<F>(
    f: &F,
    t_span: (f64, f64),
    y0: &[f64],
    dt: f64,
    bad: &std::cell::Cell<bool>,
) -> OdeResult
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    let (t0, tf) = t_span;
    let mut t_vals = vec![t0];
    let mut y_vals = vec![y0.to_vec()];
    let mut t = t0;
    let mut y = y0.to_vec();
    let mut nfev = 0;
    let mut success = true;

    while t < tf {
        let step = dt.min(tf - t);
        if t + step == t {
            // The step is below the spacing of `t`: `t` cannot advance.
            success = false;
            break;
        }
        let y_next = rk4(f, t, &y, step);
        nfev += 4;
        if bad.get() {
            // `f` returned a vector of the wrong length.
            success = false;
            break;
        }
        y = y_next;
        t += step;
        t_vals.push(t);
        y_vals.push(y.clone());
    }

    OdeResult {
        t: t_vals,
        y: y_vals,
        success,
        nfev,
    }
}

/// The first step of RK45, from the size of the state and of its first two derivatives
/// (Hairer, Norsett and Wanner, "Solving Ordinary Differential Equations I", II.4), as in SciPy.
fn first_step<F>(f: &F, (t0, tf): (f64, f64), y0: &[f64], (rtol, atol): (f64, f64)) -> f64
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    let span = tf - t0;
    // A step that is small also when the unit of the time makes the span small.
    let tiny = 1e-6 * span.min(1.0);
    let norm = |values: &[f64]| {
        let part = |(v, y): (&f64, &f64)| match *v {
            0.0 => 0.0,
            v => (v / (atol + rtol * y.abs())).powi(2),
        };
        (values.iter().zip(y0).map(part).sum::<f64>() / y0.len().max(1) as f64).sqrt()
    };
    let f0 = f(t0, y0);
    let (d0, d1) = (norm(y0), norm(&f0));
    let h0 = if d0 < 1e-5 || d1 < 1e-5 {
        tiny
    } else {
        0.01 * d0 / d1
    };
    let h0 = h0.min(span);
    let y1: Vec<f64> = y0.iter().zip(&f0).map(|(y, d)| y + h0 * d).collect();
    let change: Vec<f64> = f(t0 + h0, &y1)
        .iter()
        .zip(&f0)
        .map(|(a, b)| a - b)
        .collect();
    let largest = d1.max(norm(&change) / h0);
    let h1 = if largest <= 1e-15 {
        tiny.max(h0 * 1e-3)
    } else {
        (0.01 / largest).powf(0.2)
    };
    // `min` ignores a NaN, which a derivative outside of its domain gives.
    (100.0 * h0).min(h1).min(span)
}

fn rk45_solve<F>(
    f: &F,
    t_span: (f64, f64),
    y0: &[f64],
    max_step: f64,
    (rtol, atol): (f64, f64),
    bad: &std::cell::Cell<bool>,
) -> OdeResult
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    let (t0, tf) = t_span;
    let n = y0.len();
    let mut t_vals = vec![t0];
    let mut y_vals = vec![y0.to_vec()];
    let mut t = t0;
    let mut y = y0.to_vec();

    // Dormand-Prince coefficients (RK45)
    let a2 = 1.0 / 5.0;
    let a3 = 3.0 / 10.0;
    let a4 = 4.0 / 5.0;
    let a5 = 8.0 / 9.0;

    let max_iter = 1_000_000;
    let mut iter = 0;
    // Time tolerance relative to the time scale of the span, not absolute.
    let eps_t = 10.0 * f64::EPSILON * t0.abs().max(tf.abs()).max(f64::MIN_POSITIVE);

    let mut nfev = 0;
    // The growth of the steps alone can go over a feature that is not narrow.
    let max_step = max_step.min((tf - t0) / 10.0);
    let mut dt = 0.0;
    if tf - t0 > eps_t {
        dt = first_step(f, t_span, y0, (rtol, atol))
            .max(eps_t)
            .min(max_step);
        nfev = 2;
    }
    // A step after a rejected one does not grow.
    let mut rejected = false;

    while t < tf - eps_t && iter < max_iter {
        iter += 1;
        dt = dt.min(tf - t);
        if dt < eps_t {
            break;
        }

        let k1 = f(t, &y);
        nfev += 1;

        let y2: Vec<f64> = (0..n).map(|i| y[i] + dt * a2 * k1[i]).collect();
        let k2 = f(t + a2 * dt, &y2);
        nfev += 1;

        let y3: Vec<f64> = (0..n)
            .map(|i| y[i] + dt * (3.0 / 40.0 * k1[i] + 9.0 / 40.0 * k2[i]))
            .collect();
        let k3 = f(t + a3 * dt, &y3);
        nfev += 1;

        let y4: Vec<f64> = (0..n)
            .map(|i| y[i] + dt * (44.0 / 45.0 * k1[i] - 56.0 / 15.0 * k2[i] + 32.0 / 9.0 * k3[i]))
            .collect();
        let k4 = f(t + a4 * dt, &y4);
        nfev += 1;

        let y5: Vec<f64> = (0..n)
            .map(|i| {
                y[i] + dt
                    * (19372.0 / 6561.0 * k1[i] - 25360.0 / 2187.0 * k2[i]
                        + 64448.0 / 6561.0 * k3[i]
                        - 212.0 / 729.0 * k4[i])
            })
            .collect();
        let k5 = f(t + a5 * dt, &y5);
        nfev += 1;

        let y6: Vec<f64> = (0..n)
            .map(|i| {
                y[i] + dt
                    * (9017.0 / 3168.0 * k1[i] - 355.0 / 33.0 * k2[i]
                        + 46732.0 / 5247.0 * k3[i]
                        + 49.0 / 176.0 * k4[i]
                        - 5103.0 / 18656.0 * k5[i])
            })
            .collect();
        let k6 = f(t + dt, &y6);
        nfev += 1;

        // 5th order solution
        let y_new: Vec<f64> = (0..n)
            .map(|i| {
                y[i] + dt
                    * (35.0 / 384.0 * k1[i] + 500.0 / 1113.0 * k3[i] + 125.0 / 192.0 * k4[i]
                        - 2187.0 / 6784.0 * k5[i]
                        + 11.0 / 84.0 * k6[i])
            })
            .collect();

        // Seventh stage at the new point; needed by the error estimate.
        let k7 = f(t + dt, &y_new);
        nfev += 1;
        if bad.get() {
            // `f` returned a vector of the wrong length.
            break;
        }

        // 4th order solution for error estimation
        let y_err: Vec<f64> = (0..n)
            .map(|i| {
                y[i] + dt
                    * (5179.0 / 57600.0 * k1[i] + 7571.0 / 16695.0 * k3[i] + 393.0 / 640.0 * k4[i]
                        - 92097.0 / 339200.0 * k5[i]
                        + 187.0 / 2100.0 * k6[i]
                        + 1.0 / 40.0 * k7[i])
            })
            .collect();

        // Error estimate
        // An empty state has no error: every step is exact.
        let err: f64 = if n == 0 {
            0.0
        } else {
            y_new
                .iter()
                .zip(y_err.iter())
                .zip(y.iter())
                .map(|((a, b), old)| {
                    if a == b && a.is_finite() {
                        // Also for a scale of 0.
                        return 0.0;
                    }
                    let scale = atol + rtol * a.abs().max(old.abs());
                    ((a - b) / scale).powi(2)
                })
                .sum::<f64>()
                .sqrt()
                / (n as f64).sqrt()
        };

        let accepted = err <= 1.0;
        if accepted {
            // Accept step
            t += dt;
            y = y_new;
            t_vals.push(t);
            y_vals.push(y.clone());
        }

        // Adjust step size
        let safety = 0.9;
        let factor = if err.is_nan() {
            // The step left the domain of `f`. A smaller step can stay inside.
            0.2
        } else {
            // An error of 0 gives an infinite factor, and `clamp` limits it.
            safety * (1.0 / err).powf(0.2)
        };
        let largest = if rejected || !accepted { 1.0 } else { 10.0 };
        dt = (dt * factor.clamp(0.2, largest)).min(max_step);
        rejected = !accepted;
    }

    OdeResult {
        t: t_vals,
        y: y_vals,
        // Success means the solver reached the end time. It stops early when
        // the step becomes too small or after `max_iter` steps (issue #539).
        success: t >= tf - eps_t,
        nfev,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `atol` has the unit of the state: with a small one, a state of 1e-9 is as exact as 1.
    #[test]
    fn atol_sets_the_error_of_a_small_state() {
        let end = |time: f64, start: f64, atol: f64| {
            let r = solve_ivp(
                decay,
                (0.0, time),
                &[start],
                OdeSolver::RK45,
                time,
                1e-8,
                atol,
            );
            assert!(r.success);
            r.y[r.y.len() - 1][0] / start / (-time).exp() - 1.0
        };
        assert!(end(4.0, 1.0, 1e-12).abs() < 1e-5);
        assert!(end(4.0, 1e-9, 1e-20).abs() < 1e-5);
        assert!(end(4.0, 1e-9, 0.0).abs() < 1e-5);
        // An `atol` above the state accepts each step.
        assert!(end(40.0, 1e-9, 1e-6).abs() > 1e-2);
    }

    /// Both estimates are infinite, so they are equal, but the step is not good.
    #[test]
    fn rk45_does_not_accept_an_infinite_state() {
        let f = |_t: f64, _y: &[f64]| vec![1e306];
        let r = solve_ivp(f, (0.0, 1e3), &[1.0], OdeSolver::RK45, 1e3, 1e-6, 1e-9);
        assert!(!r.success);
        assert!(r.y.iter().all(|y| y[0].is_finite()));
    }

    #[test]
    fn a_bad_tolerance_gives_failure_for_rk45_only() {
        for (rtol, atol) in [(-1e-6, 1e-9), (1e-6, f64::NAN), (f64::INFINITY, 1e-9)] {
            let r = solve_ivp(decay, (0.0, 1.0), &[1.0], OdeSolver::RK45, 0.1, rtol, atol);
            assert!(!r.success && r.nfev == 0);
            let r = solve_ivp(decay, (0.0, 1.0), &[1.0], OdeSolver::RK4, 0.1, rtol, atol);
            assert!(r.success);
        }
    }

    /// The first step is too large: it leaves the domain of the square root (#1646).
    #[test]
    fn rk45_makes_a_step_smaller_when_the_derivative_is_nan() {
        let f = |_t: f64, y: &[f64]| vec![-50.0 * y[0].sqrt()];
        let r = solve_ivp(f, (0.0, 0.03), &[1.0], OdeSolver::RK45, 1.0, 1e-8, 1e-9);
        assert!(r.success);
        // The solution is (1 - 25 t)^2.
        let end = r.y[r.y.len() - 1][0];
        assert!((end - 0.0625).abs() < 1e-6, "{end}");
        // A derivative that is always NaN ends at once.
        let r = solve_ivp(
            |_t, _y| vec![f64::NAN],
            (0.0, 1.0),
            &[1.0],
            OdeSolver::RK45,
            0.1,
            1e-8,
            1e-9,
        );
        assert!(!r.success && r.nfev < 1000, "{}", r.nfev);
    }

    #[test]
    fn solve_ivp_with_a_short_derivative_gives_failure_for_every_solver() {
        for solver in [OdeSolver::Euler, OdeSolver::RK4, OdeSolver::RK45] {
            let r = solve_ivp(
                |_t, _y| vec![0.0],
                (0.0, 1.0),
                &[1.0, 2.0],
                solver,
                0.1,
                1e-6,
                1e-9,
            );
            assert!(!r.success);
            assert_eq!(r.t, vec![0.0]);
            assert_eq!(r.y, vec![vec![1.0, 2.0]]);
        }
    }

    #[test]
    #[should_panic(expected = "f must return y.len() values")]
    fn euler_with_a_short_derivative_panics() {
        euler(&|_t: f64, _y: &[f64]| vec![0.0], 0.0, &[1.0, 2.0], 0.1);
    }

    #[test]
    #[should_panic(expected = "f must return y.len() values")]
    fn rk4_with_a_short_derivative_panics() {
        rk4(&|_t: f64, _y: &[f64]| vec![], 0.0, &[1.0], 0.1);
    }
    #[test]
    fn rk45_short_time_span_integrates_to_the_end() {
        let f = |_: f64, y: &[f64]| vec![-1e14 * y[0]];
        let r = solve_ivp(f, (0.0, 1e-14), &[1.0], OdeSolver::RK45, 1e-15, 1e-6, 1e-9);
        assert!(r.success);
        assert_eq!(*r.t.last().unwrap(), 1e-14);
        let y = r.y.last().unwrap()[0];
        assert!((y - (-1.0f64).exp()).abs() < 1e-6, "y = {y}");
    }

    #[test]
    fn rk45_with_an_empty_state_succeeds() {
        let r = solve_ivp(decay, (0.0, 1.0), &[], OdeSolver::RK45, 0.1, 1e-6, 1e-9);
        assert!(r.success);
        assert!((r.t.last().unwrap() - 1.0).abs() < 1e-12);
        assert!(r.y.last().unwrap().is_empty());
    }

    #[test]
    fn rk45_with_a_too_small_step_does_not_succeed() {
        let r = solve_ivp(
            decay,
            (0.0, 1.0),
            &[1.0],
            OdeSolver::RK45,
            1e-16,
            1e-6,
            1e-9,
        );
        assert!(!r.success);
        assert_eq!(r.t, vec![0.0]);
        assert_eq!(r.y, vec![vec![1.0]]);
    }

    #[test]
    fn rk45_that_reaches_the_end_succeeds() {
        let r = solve_ivp(decay, (0.0, 1.0), &[1.0], OdeSolver::RK45, 0.1, 1e-8, 1e-9);
        assert!(r.success);
        assert!((r.t.last().unwrap() - 1.0).abs() < 1e-14);
        assert!((r.y.last().unwrap()[0] - (-1.0_f64).exp()).abs() < 1e-6);
    }

    /// A peak with a width of 0.3 in a span of 6. The first step is small, so the solver finds it.
    #[test]
    fn rk45_finds_a_peak_with_a_large_or_infinite_max_step() {
        for max_step in [0.5, 6.0, 100.0, f64::INFINITY] {
            // Also with a time in another unit.
            for unit in [1.0, 1e-9, 1e9] {
                let f = |t: f64, _y: &[f64]| vec![(-50.0 * (t / unit - 3.0).powi(2)).exp() / unit];
                let span = (0.0, 6.0 * unit);
                let step = max_step * unit;
                let r = solve_ivp(f, span, &[0.0], OdeSolver::RK45, step, 1e-8, 1e-12);
                let y = r.y[r.y.len() - 1][0];
                assert!(r.success);
                assert!(
                    (y - 0.25066282746310002).abs() < 1e-8,
                    "{max_step} {unit}: {y}"
                );
            }
        }
    }

    /// The limit in docs/limits.md: after a quiet time the steps are large.
    #[test]
    fn rk45_can_step_over_a_short_event_after_a_quiet_time() {
        let pulse = |t: f64, _y: &[f64]| vec![f64::from(u8::from((700.0..701.0).contains(&t)))];
        let end = |max_step: f64| {
            let r = solve_ivp(
                pulse,
                (0.0, 1e3),
                &[0.0],
                OdeSolver::RK45,
                max_step,
                1e-6,
                1e-9,
            );
            assert!(r.success);
            r.y[r.y.len() - 1][0]
        };
        assert_eq!(end(f64::INFINITY), 0.0);
        assert!((end(0.25) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn only_rk45_accepts_an_infinite_max_step() {
        for solver in [OdeSolver::Euler, OdeSolver::RK4] {
            let r = solve_ivp(decay, (0.0, 1.0), &[1.0], solver, f64::INFINITY, 1e-6, 1e-9);
            assert!(!r.success);
        }
        // With no absolute tolerance, a state of 0 that changes has no scale.
        let one = |_t: f64, _y: &[f64]| vec![1.0];
        let r = solve_ivp(
            one,
            (0.0, 1.0),
            &[0.0],
            OdeSolver::RK45,
            f64::INFINITY,
            1e-6,
            0.0,
        );
        assert!(r.success);
        assert!((r.y[r.y.len() - 1][0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rk45_of_a_zero_state_has_zero_error_and_stays_at_zero() {
        // y(0) = 0 gives y(t) = 0. Each error estimate is 0, so the step
        // grows to 10 times its size and `max_step` limits it.
        let r = solve_ivp(decay, (0.0, 1.0), &[0.0], OdeSolver::RK45, 0.05, 1e-8, 1e-9);
        assert!(r.success);
        let steps: Vec<f64> = r.t.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(steps.iter().all(|step| *step <= 0.05 + 1e-12));
        assert!((steps[1] / steps[0] - 10.0).abs() < 1e-6);
        assert!((steps[steps.len() - 2] - 0.05).abs() < 1e-12);
        assert!(r.y.iter().all(|y| y == &vec![0.0]));
    }

    /// dy/dt = -y. The RK45 tests use this one named function, so they
    /// share one instantiation of `rk45_solve`.
    fn decay(_t: f64, y: &[f64]) -> Vec<f64> {
        y.iter().map(|v| -v).collect()
    }

    #[test]
    fn euler_and_rk4_with_a_valid_span_succeed() {
        // These calls use `decay`, so one instantiation of each solver runs
        // both the normal path and the failure paths of the tests above.
        for (solver, tol) in [(OdeSolver::Euler, 5e-3), (OdeSolver::RK4, 1e-8)] {
            let r = solve_ivp(decay, (0.0, 1.0), &[1.0], solver, 0.01, 1e-6, 1e-9);
            assert!(r.success);
            assert!((r.y.last().unwrap()[0] - (-1.0_f64).exp()).abs() < tol);
        }
    }

    #[test]
    fn a_max_step_that_is_not_positive_does_not_hang() {
        for solver in [OdeSolver::Euler, OdeSolver::RK4, OdeSolver::RK45] {
            for max_step in [0.0, -1.0, f64::NAN, f64::INFINITY] {
                if max_step == f64::INFINITY && matches!(solver, OdeSolver::RK45) {
                    // No limit for RK45, as in SciPy.
                    continue;
                }
                let r = solve_ivp(decay, (0.0, 1.0), &[1.0], solver, max_step, 1e-6, 1e-9);
                assert!(!r.success);
                assert_eq!(r.t, vec![0.0]);
                assert_eq!(r.y, vec![vec![1.0]]);
                assert_eq!(r.nfev, 0);
            }
        }
    }

    /// Without the limit this takes about 1e17 steps and all memory (#1688).
    #[test]
    fn too_many_fixed_steps_give_failure() {
        for solver in [OdeSolver::Euler, OdeSolver::RK4] {
            let r = solve_ivp(decay, (0.0, 1.0), &[1.0], solver, 1e-17, 1e-6, 1e-9);
            assert!(!r.success);
            assert_eq!((r.t, r.nfev), (vec![0.0], 0));
        }
    }

    #[test]
    fn a_step_below_the_spacing_of_t_gives_failure() {
        for solver in [OdeSolver::Euler, OdeSolver::RK4] {
            let r = solve_ivp(decay, (1e17, 1e17 + 100.0), &[1.0], solver, 1.0, 1e-6, 1e-9);
            assert!(!r.success);
            assert_eq!(r.t, vec![1e17]);
        }
    }

    #[test]
    fn a_backward_span_gives_failure() {
        for solver in [OdeSolver::Euler, OdeSolver::RK4, OdeSolver::RK45] {
            let r = solve_ivp(decay, (1.0, 0.0), &[1.0], solver, 0.1, 1e-6, 1e-9);
            assert!(!r.success);
            assert_eq!(r.t, vec![1.0]);
        }
    }

    #[test]
    fn test_euler_exponential_decay() {
        // dy/dt = -y, y(0) = 1 => y(t) = e^(-t)
        let result = solve_ivp(
            |_t, y| vec![-y[0]],
            (0.0, 1.0),
            &[1.0],
            OdeSolver::Euler,
            0.001,
            1e-6,
            1e-9,
        );
        assert!(result.success);
        let y_final = result.y.last().unwrap()[0];
        let expected = (-1.0_f64).exp();
        assert!(
            (y_final - expected).abs() < 0.01,
            "got {y_final}, expected {expected}"
        );
    }

    #[test]
    fn test_rk4_exponential_decay() {
        let result = solve_ivp(
            |_t, y| vec![-y[0]],
            (0.0, 1.0),
            &[1.0],
            OdeSolver::RK4,
            0.01,
            1e-6,
            1e-9,
        );
        assert!(result.success);
        let y_final = result.y.last().unwrap()[0];
        let expected = (-1.0_f64).exp();
        assert!(
            (y_final - expected).abs() < 1e-6,
            "got {y_final}, expected {expected}"
        );
    }

    #[test]
    fn test_rk45_exponential_decay() {
        let result = solve_ivp(
            |_t, y| vec![-y[0]],
            (0.0, 1.0),
            &[1.0],
            OdeSolver::RK45,
            0.1,
            1e-8,
            1e-9,
        );
        assert!(result.success);
        let y_final = result.y.last().unwrap()[0];
        let expected = (-1.0_f64).exp();
        assert!(
            (y_final - expected).abs() < 1e-4,
            "got {y_final}, expected {expected}"
        );
    }

    #[test]
    fn test_rk4_harmonic_oscillator() {
        // y'' + y = 0 => system: y1' = y2, y2' = -y1
        // y1(0) = 1, y2(0) = 0 => y1(t) = cos(t), y2(t) = -sin(t)
        let result = solve_ivp(
            |_t, y| vec![y[1], -y[0]],
            (0.0, std::f64::consts::PI),
            &[1.0, 0.0],
            OdeSolver::RK4,
            0.01,
            1e-6,
            1e-9,
        );
        assert!(result.success);
        let y_final = &result.y[result.y.len() - 1];
        // At t=pi: cos(pi) = -1, -sin(pi) = 0
        let (y1, y2) = (y_final[0], y_final[1]);
        assert!((y1 - (-1.0)).abs() < 1e-4, "y1 got {y1}, expected -1");
        assert!(y2.abs() < 1e-4, "y2 got {y2}, expected 0");
    }

    #[test]
    fn test_euler_step() {
        let y = euler(&|_t, y: &[f64]| vec![-y[0]], 0.0, &[1.0], 0.1);
        assert!((y[0] - 0.9).abs() < 1e-10);
    }

    #[test]
    fn test_rk4_step() {
        let y = rk4(&|_t, y: &[f64]| vec![-y[0]], 0.0, &[1.0], 0.1);
        let expected = (-0.1_f64).exp();
        let got = y[0];
        assert!(
            (got - expected).abs() < 1e-6,
            "got {got}, expected {expected}"
        );
    }

    #[test]
    fn rk45_error_estimate_uses_k7() {
        let result = solve_ivp(
            |_t, y| vec![-y[0]],
            (0.0, 1.0),
            &[1.0],
            OdeSolver::RK45,
            0.1,
            1e-8,
            1e-9,
        );
        assert!(result.success);
        let y_final = result.y.last().unwrap()[0];
        let expected = (-1.0_f64).exp();
        assert!(
            (y_final - expected).abs() < 1e-6,
            "got {y_final}, expected {expected}"
        );
        // The estimate of the first step uses 2 calls, and Dormand-Prince 7 stages for each
        // attempted step.
        assert_eq!((result.nfev - 2) % 7, 0, "nfev {}", result.nfev);
        assert!(result.t.len() >= 3);
        assert!(result.nfev >= 7 * (result.t.len() - 1));
    }

    #[test]
    fn rk45_matches_exact_tight() {
        let result = solve_ivp(
            |_t, y| vec![-y[0]],
            (0.0, 1.0),
            &[1.0],
            OdeSolver::RK45,
            0.1,
            1e-10,
            1e-12,
        );
        assert!(result.success);
        let y_final = result.y.last().unwrap()[0];
        let expected = (-1.0_f64).exp();
        assert!(
            (y_final - expected).abs() < 1e-8,
            "got {y_final}, expected {expected}"
        );
    }

    #[test]
    fn rk45_harmonic() {
        let result = solve_ivp(
            |_t, y| vec![y[1], -y[0]],
            (0.0, 2.0 * std::f64::consts::PI),
            &[0.0, 1.0],
            OdeSolver::RK45,
            0.1,
            1e-9,
            1e-12,
        );
        assert!(result.success);
        let y_final = result.y.last().unwrap();
        assert!(y_final[0].abs() < 1e-6, "y1 = {}", y_final[0]);
        assert!((y_final[1] - 1.0).abs() < 1e-6, "y2 = {}", y_final[1]);
    }

    #[test]
    fn test_rk45_constant_solution_has_zero_error_and_reaches_final_time() {
        // dy/dt = 0: both Runge-Kutta estimates equal y0, so the error is 0.
        let result = solve_ivp(
            |_t, _y| vec![0.0],
            (0.0, 1.0),
            &[3.0],
            OdeSolver::RK45,
            0.1,
            1e-8,
            1e-9,
        );
        assert!(result.success);
        assert!((result.t[result.t.len() - 1] - 1.0).abs() < 1e-12);
        assert!(result.y.iter().all(|y| y[0] == 3.0));
    }
}
