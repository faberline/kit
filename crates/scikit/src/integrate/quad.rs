//! Numerical quadrature (integration of functions and data).

/// Result of numerical quadrature.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct QuadResult {
    /// Estimated integral value.
    pub value: f64,
    /// Estimated absolute error.
    pub error: f64,
    /// Number of function evaluations.
    pub neval: usize,
}

/// Number of function evaluations after which the recursion of one
/// [`quad`] call stops. The subintervals and panels that wait (at most
/// 50) use two more evaluations each, so a call uses at most
/// `MAX_EVALS + 101` evaluations.
///
/// The recursion stops when it reaches this budget, so a tolerance that
/// rounding error cannot meet (for example `0.0`) ends in bounded time.
const MAX_EVALS: usize = 200_000;

/// The inner ends of the panels that [`quad`] starts with, as fractions of `b - a`. The widths
/// differ, so the samples do not meet the zeros of a periodic integrand.
const PANELS: [f64; 7] = [0.11, 0.24, 0.35, 0.49, 0.61, 0.76, 0.87];

/// The deepest recursion in one panel. With two evaluations for each waiting subinterval and
/// each waiting panel, the limit is `MAX_EVALS + 2 * 43 + 2 * 7 + 1`.
const MAX_DEPTH: usize = 43;

/// Adaptive quadrature using recursive Simpson's rule.
///
/// Integrates `f` over `[a, b]` with absolute tolerance `tol`.
///
/// The call starts with 8 panels of different widths and divides each one at least once, so it
/// uses at least 65 evaluations. A feature of `f` that is narrower than about 1/50 of
/// `b - a` can fall between these samples. Then `value` and `error` do not show it: split the
/// interval at the feature.
///
/// A subinterval also stops when its estimate changes by no more than
/// rounding error, so `tol = 0.0` ends.
///
/// `f` must be finite on the whole interval, also at `a` and `b`. An integrand such as
/// `1 / x.sqrt()` from 0 gives NaN or infinity, not its integral. Change the variable first: with
/// `x = t * t` the integrand is `f(t * t) * 2.0 * t`, which is finite and has no peak at 0.
/// Evaluate it from a small `t` above 0, for example 1e-9, where the rest of the area is tiny.
///
/// `error` is the sum of the local estimates `|S2 - S1| / 15` of the
/// accepted subintervals. The call stops the recursion after 200 000
/// evaluations of `f`. The subintervals that still wait on the recursion
/// stack use two more evaluations each, so a call uses at most 200 101
/// evaluations. When it reaches the limit, or when `f` returns NaN or infinity,
/// the recursion stops and `error` is larger than `tol` (NaN for a NaN
/// integrand).
///
/// # Example
///
/// ```
/// use scikit::integrate::quad;
///
/// let result = quad(|x| x * x, 0.0, 1.0, 1e-10);
/// assert!((result.value - 1.0 / 3.0).abs() < 1e-10);
/// ```
pub fn quad<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, tol: f64) -> QuadResult {
    let mut ends = [a; PANELS.len() + 2];
    for (end, fraction) in ends[1..].iter_mut().zip(PANELS) {
        *end = a + fraction * (b - a);
    }
    ends[PANELS.len() + 1] = b;
    let f_ends = ends.map(&f);
    let f_mids: Vec<f64> = ends.windows(2).map(|w| f((w[0] + w[1]) / 2.0)).collect();

    let mut neval = ends.len() + f_mids.len();
    let mut error = 0.0;
    let mut value = 0.0;
    for (i, &fm) in f_mids.iter().enumerate() {
        let (left, right, fa, fb) = (ends[i], ends[i + 1], f_ends[i], f_ends[i + 1]);
        let s_whole = (right - left) / 6.0 * (fa + 4.0 * fm + fb);
        // NaN for an empty interval. Its area is exactly 0, so it needs no tolerance.
        let share = (right - left) / (b - a);
        value += adaptive_simpson_recursive(
            &f,
            left,
            right,
            tol * share,
            s_whole,
            [fa, fb, fm],
            MAX_DEPTH,
            &mut neval,
            &mut error,
        );
    }
    QuadResult {
        value,
        error,
        neval,
    }
}

#[allow(clippy::too_many_arguments)]
fn adaptive_simpson_recursive<F: Fn(f64) -> f64>(
    f: &F,
    a: f64,
    b: f64,
    tol: f64,
    s_prev: f64,
    [fa, fb, fm]: [f64; 3],
    depth: usize,
    neval: &mut usize,
    error: &mut f64,
) -> f64 {
    let mid = (a + b) / 2.0;
    let m1 = (a + mid) / 2.0;
    let m2 = (mid + b) / 2.0;
    let f1 = f(m1);
    let f2 = f(m2);
    *neval += 2;

    let h = b - a;
    let s_left = h / 12.0 * (fa + 4.0 * f1 + fm);
    let s_right = h / 12.0 * (fm + 4.0 * f2 + fb);
    let s_combined = s_left + s_right;
    let diff = (s_combined - s_prev).abs();

    if depth == 0
        || *neval >= MAX_EVALS
        || !s_combined.is_finite()
        || (depth < MAX_DEPTH
            && (diff < 15.0 * tol || diff <= 8.0 * f64::EPSILON * s_combined.abs()))
    {
        *error += diff / 15.0;
        return s_combined + (s_combined - s_prev) / 15.0;
    }

    adaptive_simpson_recursive(
        f,
        a,
        mid,
        tol / 2.0,
        s_left,
        [fa, fm, f1],
        depth - 1,
        neval,
        error,
    ) + adaptive_simpson_recursive(
        f,
        mid,
        b,
        tol / 2.0,
        s_right,
        [fm, fb, f2],
        depth - 1,
        neval,
        error,
    )
}

/// Trapezoid rule for evenly spaced data.
///
/// `y` = function values, `dx` = spacing between x values.
pub fn trapezoid(y: &[f64], dx: f64) -> f64 {
    if y.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 1..y.len() {
        sum += (y[i - 1] + y[i]) / 2.0;
    }
    sum * dx
}

/// Cumulative trapezoid integration.
///
/// Returns a vector of length `y.len() - 1` with cumulative integrals.
pub fn cumulative_trapezoid(y: &[f64], dx: f64) -> Vec<f64> {
    if y.len() < 2 {
        return vec![];
    }
    let mut result = Vec::with_capacity(y.len() - 1);
    let mut cumsum = 0.0;
    for i in 1..y.len() {
        cumsum += (y[i - 1] + y[i]) / 2.0 * dx;
        result.push(cumsum);
    }
    result
}

/// Simpson's rule for evenly spaced data.
///
/// Uses composite Simpson's rule. If the number of intervals is odd, the
/// last interval uses the correction of Cartwright, as
/// `scipy.integrate.simpson` does since SciPy 1.11. The result is exact for
/// a quadratic. Two points give the trapezoid area.
pub fn simps(y: &[f64], dx: f64) -> f64 {
    if y.len() < 2 {
        return 0.0;
    }
    if y.len() < 3 {
        return trapezoid(y, dx);
    }

    let n = y.len() - 1; // number of intervals
    let mut result = 0.0;

    // Apply Simpson's 1/3 rule for pairs of intervals
    let n_simps = if n.is_multiple_of(2) { n } else { n - 1 };
    let mut i = 0;
    while i < n_simps {
        result += dx / 3.0 * (y[i] + 4.0 * y[i + 1] + y[i + 2]);
        i += 2;
    }

    // For an odd interval count, the last interval fits a parabola through
    // the last three points (Cartwright). With equal spacing h the weights
    // are 5h/12, 2h/3 and -h/12 (issue #541).
    if !n.is_multiple_of(2) {
        result += dx * (5.0 / 12.0 * y[n] + 2.0 / 3.0 * y[n - 1] - 1.0 / 12.0 * y[n - 2]);
    }

    result
}

/// Fixed-order Gaussian quadrature on [a, b].
///
/// Uses `n`-point Gauss-Legendre quadrature. Supported orders are n = 1..=5.
/// Returns `Err` with a message when `n` is 0 or above 5.
pub fn fixed_quad<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, n: usize) -> Result<f64, String> {
    let (nodes, weights) = gauss_legendre_nodes(n)?;
    let half_width = (b - a) / 2.0;
    let mid = (a + b) / 2.0;

    let mut sum = 0.0;
    for (node, weight) in nodes.iter().zip(weights.iter()) {
        let x = mid + half_width * node;
        sum += weight * f(x);
    }
    Ok(sum * half_width)
}

/// Gauss-Legendre nodes and weights for n-point quadrature on [-1, 1].
/// Returns `Err` for n outside 1..=5.
fn gauss_legendre_nodes(n: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    Ok(match n {
        1 => (vec![0.0], vec![2.0]),
        2 => (
            vec![-1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()],
            vec![1.0, 1.0],
        ),
        3 => (
            vec![-(3.0 / 5.0_f64).sqrt(), 0.0, (3.0 / 5.0_f64).sqrt()],
            vec![5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0],
        ),
        4 => {
            let x1 = ((3.0 - 2.0 * (6.0 / 5.0_f64).sqrt()) / 7.0).sqrt();
            let x2 = ((3.0 + 2.0 * (6.0 / 5.0_f64).sqrt()) / 7.0).sqrt();
            let w1 = (18.0 + 30.0_f64.sqrt()) / 36.0;
            let w2 = (18.0 - 30.0_f64.sqrt()) / 36.0;
            (vec![-x2, -x1, x1, x2], vec![w2, w1, w1, w2])
        }
        5 => {
            let x1 = (5.0 - 2.0 * (10.0 / 7.0_f64).sqrt()).sqrt() / 3.0;
            let x2 = (5.0 + 2.0 * (10.0 / 7.0_f64).sqrt()).sqrt() / 3.0;
            let w0 = 128.0 / 225.0;
            let w1 = (322.0 + 13.0 * 70.0_f64.sqrt()) / 900.0;
            let w2 = (322.0 - 13.0 * 70.0_f64.sqrt()) / 900.0;
            (vec![-x2, -x1, 0.0, x1, x2], vec![w2, w1, w0, w1, w2])
        }
        _ => return Err(format!("fixed_quad supports n = 1..=5, got {n}")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_quad_zero_tol_returns() {
        for tol in [0.0, 1e-20] {
            let result = quad(|x| x.sin(), 0.0, 1.0, tol);
            assert!(
                (result.value - (1.0 - 1.0_f64.cos())).abs() < 1e-12,
                "got {}",
                result.value
            );
            assert!(result.neval < 400_000, "neval {}", result.neval);
            assert!(result.error.is_finite() && result.error < 1e-10);
        }
    }

    #[test]
    fn test_quad_nan_integrand_returns() {
        let result = quad(|x| if x > 0.5 { f64::NAN } else { x }, 0.0, 1.0, 1e-8);
        assert!(result.value.is_nan());
        assert!(result.neval < 400_000, "neval {}", result.neval);
    }

    #[test]
    fn test_quad_error_is_not_tol() {
        let result = quad(|x| x * x, 0.0, 1.0, 1e-3);
        assert!(result.error != 1e-3);
        assert!(result.error <= 1e-3);
        // A hard integrand that hits the budget reports a larger error.
        let hard = quad(|x| (1.0 / (x + 1e-9)).sin(), 0.0, 1.0, 1e-14);
        assert!(hard.error > 1e-14, "error {}", hard.error);
        assert!(hard.neval <= 200_101, "neval {}", hard.neval);
    }

    /// With samples only at 0, 1/4, 1/2, 3/4 and 1 these integrands look like 0 (#1646).
    #[test]
    fn test_quad_finds_a_periodic_integrand_and_a_peak() {
        for k in 1..=50 {
            let r = quad(|x| (f64::from(k) * PI * x).sin().powi(2), 0.0, 1.0, 1e-9);
            assert!((r.value - 0.5).abs() < 1e-8, "k {k}: {r:?}");
            assert!(r.neval >= 65, "k {k}: {r:?}");
        }
        for centre in 5..=95 {
            let c = f64::from(centre) / 100.0;
            let r = quad(|x| (-((x - c) / 0.01).powi(2)).exp(), 0.0, 1.0, 1e-9);
            assert!(
                (r.value - 0.01 * PI.sqrt()).abs() < 1e-7,
                "centre {c}: {r:?}"
            );
        }
    }

    /// `docs/limits.md` states this limit and the way around it.
    #[test]
    fn a_peak_between_the_samples_is_not_seen() {
        let f = |x: f64| (-((x - 0.3) / 0.001).powi(2)).exp();
        assert!(quad(f, 0.0, 1.0, 1e-9).value < 1e-9);
        let split = quad(f, 0.29, 0.31, 1e-9).value;
        assert!((split - 0.001 * PI.sqrt()).abs() < 1e-9, "{split}");
    }

    /// `docs/limits.md` states this limit and the way around it.
    #[test]
    fn an_infinite_end_needs_another_variable() {
        for (f, area) in [
            ((|x| 1.0 / x.sqrt()) as fn(f64) -> f64, 2.0),
            (f64::ln as fn(f64) -> f64, -1.0),
        ] {
            let direct = quad(f, 0.0, 1.0, 1e-9);
            assert!(!direct.value.is_finite() && !direct.error.is_finite());
            let changed = quad(|t| f(t * t) * 2.0 * t, 1e-9, 1.0, 1e-9).value;
            assert!((changed - area).abs() < 1e-7, "{changed}");
        }
    }

    #[test]
    fn test_quad_of_an_empty_and_a_reversed_interval() {
        assert_eq!(quad(f64::exp, 2.0, 2.0, 1e-9).value, 0.0);
        let r = quad(|x| x * x, 1.0, 0.0, 1e-9);
        assert!((r.value + 1.0 / 3.0).abs() < 1e-12, "{r:?}");
    }

    #[test]
    fn test_quad_polynomial() {
        // integral of x^2 from 0 to 1 = 1/3
        let result = quad(|x| x * x, 0.0, 1.0, 1e-12);
        assert!(
            (result.value - 1.0 / 3.0).abs() < 1e-10,
            "got {}",
            result.value
        );
    }

    #[test]
    fn test_quad_sin() {
        // integral of sin(x) from 0 to pi = 2
        let result = quad(|x| x.sin(), 0.0, PI, 1e-10);
        assert!((result.value - 2.0).abs() < 1e-8, "got {}", result.value);
    }

    #[test]
    fn test_quad_exp() {
        // integral of e^x from 0 to 1 = e - 1
        let result = quad(|x| x.exp(), 0.0, 1.0, 1e-10);
        let expected = std::f64::consts::E - 1.0;
        assert!(
            (result.value - expected).abs() < 1e-8,
            "got {}",
            result.value
        );
    }

    #[test]
    fn test_trapezoid() {
        // Integrate y = x from 0 to 1 with 101 points
        let n = 101;
        let dx = 1.0 / (n - 1) as f64;
        let y: Vec<f64> = (0..n).map(|i| i as f64 * dx).collect();
        let result = trapezoid(&y, dx);
        assert!((result - 0.5).abs() < 1e-4, "got {}", result);
    }

    #[test]
    fn test_cumulative_trapezoid() {
        let y = vec![0.0, 1.0, 2.0, 3.0];
        let ct = cumulative_trapezoid(&y, 1.0);
        assert_eq!(ct.len(), 3);
        assert!((ct[0] - 0.5).abs() < 1e-10);
        assert!((ct[1] - 2.0).abs() < 1e-10);
        assert!((ct[2] - 4.5).abs() < 1e-10);
    }

    #[test]
    fn test_simps() {
        // Integrate y = x^2 from 0 to 2 with 5 points
        let n = 5;
        let dx = 2.0 / (n - 1) as f64;
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let x = i as f64 * dx;
                x * x
            })
            .collect();
        let result = simps(&y, dx);
        // exact = 8/3 = 2.6667
        assert!((result - 8.0 / 3.0).abs() < 1e-10, "got {}", result);
    }

    #[test]
    fn test_fixed_quad_polynomial() {
        // 3-point Gauss-Legendre is exact for degree <= 5
        let result = fixed_quad(|x| x * x * x, -1.0, 1.0, 3).unwrap();
        assert!((result - 0.0).abs() < 1e-10, "got {}", result);

        let result2 = fixed_quad(|x| x * x, 0.0, 1.0, 3).unwrap();
        assert!((result2 - 1.0 / 3.0).abs() < 1e-10, "got {}", result2);
    }

    #[test]
    fn test_fixed_quad_5point() {
        // 5-point exact for degree <= 9
        let result = fixed_quad(|x| x.powi(4), 0.0, 1.0, 5).unwrap();
        assert!((result - 0.2).abs() < 1e-10, "got {}", result);
    }

    #[test]
    fn fixed_quad_n0_is_err() {
        assert!(fixed_quad(|x| x, 0.0, 1.0, 0).is_err());
    }

    #[test]
    fn fixed_quad_n6_is_err() {
        let e = fixed_quad(|x| x, 0.0, 1.0, 6).unwrap_err();
        assert!(e.contains("1..=5"), "message: {e}");
    }

    #[test]
    fn fixed_quad_n5_value() {
        // np: integral of x^4 on [0, 1] = 0.2; 5-point Gauss-Legendre is exact here
        let result = fixed_quad(|x| x.powi(4), 0.0, 1.0, 5).unwrap();
        assert!((result - 0.2).abs() < 1e-12, "got {result}");
    }

    #[test]
    fn test_trapezoid_empty() {
        assert!((trapezoid(&[], 1.0) - 0.0).abs() < 1e-10);
        assert!((trapezoid(&[5.0], 1.0) - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_cumulative_trapezoid_of_fewer_than_two_points_is_empty() {
        assert!(cumulative_trapezoid(&[], 1.0).is_empty());
        assert!(cumulative_trapezoid(&[5.0], 1.0).is_empty());
    }

    #[test]
    fn test_simps_of_two_points_is_the_trapezoid_area() {
        // One interval of width 2 between heights 1 and 3: (1 + 3) / 2 * 2 = 4.
        assert!((simps(&[1.0, 3.0], 2.0) - 4.0).abs() < 1e-15);
    }

    #[test]
    fn test_simps_with_odd_interval_count_is_exact_for_a_quadratic() {
        // y = x^2 at x = 0, 1, 2, 3 and dx = 1. Three intervals.
        // Simpson on [0, 2]: (0 + 4 * 1 + 4) / 3 = 8/3.
        // Last interval: 5/12 * 9 + 2/3 * 4 - 1/12 * 1 = 19/3.
        // The sum is 9, the exact integral; scipy.integrate.simpson gives 9.
        assert!((simps(&[0.0, 1.0, 4.0, 9.0], 1.0) - 9.0).abs() < 1e-12);
    }

    #[test]
    fn test_simps_with_odd_interval_count_matches_scipy_for_a_cubic() {
        // y = x^3 at x = 0, 0.5, ..., 2.5 (five intervals). Simpson on [0, 2]
        // is exact for a cubic: 4. The last interval: 0.5 * (5/12 * 15.625
        // + 2/3 * 8 - 1/12 * 3.375) = 5.78125. The sum 9.78125 is what the
        // SciPy weights give; the exact integral is 2.5^4 / 4 = 9.765625.
        let y: Vec<f64> = (0..6).map(|i| (0.5 * i as f64).powi(3)).collect();
        assert!((simps(&y, 0.5) - 9.78125).abs() < 1e-12);
    }

    #[test]
    fn test_simps_of_fewer_than_two_points_is_zero() {
        assert_eq!(simps(&[], 1.0), 0.0);
        assert_eq!(simps(&[5.0], 1.0), 0.0);
    }
}
