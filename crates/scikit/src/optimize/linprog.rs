//! Linear programming via the Simplex method.

use super::error::{OptimizeError, Result};

/// Result of a linear programming solution.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LinprogResult {
    /// Optimal solution vector.
    pub x: Vec<f64>,
    /// Optimal objective value.
    pub fun: f64,
    /// Number of iterations.
    pub nit: usize,
    /// Whether the optimization succeeded.
    pub success: bool,
    /// Status message.
    pub message: String,
}

/// Solve a linear programming problem using the revised Simplex method.
///
/// Minimize: `c^T x`
/// Subject to: `A_ub * x <= b_ub` (inequality constraints)
///
/// All variables are assumed non-negative: `x >= 0`.
///
/// # Arguments
/// * `c` - Objective coefficients (length n)
/// * `a_ub` - Inequality constraint matrix (m × n, row-major)
/// * `b_ub` - Inequality constraint bounds (length m, must be non-negative)
///
/// The solver stops with `success = false` after `100 * (n + m)` steps, but not before
/// 1000 steps.
///
/// # Errors
/// Returns `OptimizeError::InvalidInput` when a length does not match, when a bound is
/// negative, and when a value is NaN or infinite.
///
/// # Example
/// ```
/// use scikit::optimize::linprog;
/// // Minimize -x - 2y subject to x + y <= 4, x <= 3, y <= 3, x,y >= 0
/// let c = vec![-1.0, -2.0];
/// let a_ub = vec![1.0, 1.0, 1.0, 0.0, 0.0, 1.0];
/// let b_ub = vec![4.0, 3.0, 3.0];
/// let result = linprog(&c, &a_ub, &b_ub).unwrap();
/// assert!(result.success);
/// ```
pub fn linprog(c: &[f64], a_ub: &[f64], b_ub: &[f64]) -> Result<LinprogResult> {
    let n = c.len(); // number of decision variables
    let m = b_ub.len(); // number of constraints

    if n == 0 {
        return Err(OptimizeError::InvalidInput("empty objective".into()));
    }
    if a_ub.len() != m * n {
        return Err(OptimizeError::InvalidInput(format!(
            "a_ub has {} elements, expected {} ({}x{})",
            a_ub.len(),
            m * n,
            m,
            n
        )));
    }
    if [c, a_ub, b_ub]
        .iter()
        .any(|v| v.iter().any(|x| !x.is_finite()))
    {
        return Err(OptimizeError::InvalidInput(
            "c, a_ub and b_ub must not contain NaN or infinity".into(),
        ));
    }
    for (i, &b) in b_ub.iter().enumerate() {
        if b < 0.0 {
            return Err(OptimizeError::InvalidInput(format!(
                "b_ub[{}] = {} is negative; transform constraints first",
                i, b
            )));
        }
    }

    // Rows or columns in very different units make a real entry look like a
    // rounding error. So the solver works on a scaled copy, where
    // `x = col_factor * scaled x`.
    let (row_factor, col_factor) = equilibrate(a_ub, m, n);
    let scaled_c: Vec<f64> = c.iter().zip(&col_factor).map(|(v, f)| v * f).collect();
    let solution = |tableau: &[f64], basis: &[usize]| {
        let mut x = vec![0.0; n];
        for (i, &b_var) in basis.iter().enumerate() {
            if b_var < n {
                x[b_var] = tableau[i * (n + m + 1) + n + m] * col_factor[b_var];
            }
        }
        let fun: f64 = c.iter().zip(x.iter()).map(|(&ci, &xi)| ci * xi).sum();
        (x, fun)
    };

    // The pivot thresholds are relative to the scale of the data. An absolute
    // threshold made a problem with small coefficients look optimal or unbounded.
    // The reduced cost of a column is `c_j - sum_i c_B[i] * T[i][j]`, so its rounding error
    // follows the size of these terms, and the threshold of the entering column does too. One
    // threshold from the largest cost made a small cost next to a large one look like 0
    // (#1713). The ratio test uses the largest entry of the column.
    let cost = |var: usize| if var < n { scaled_c[var] } else { 0.0 };

    // Build initial simplex tableau with slack variables.
    // Variables: x_0..x_{n-1} (decision), s_0..s_{m-1} (slack)
    // Tableau rows: m constraint rows + 1 objective row
    // Columns: n + m variables + 1 rhs
    let total_vars = n + m;
    let cols = total_vars + 1;
    let rows = m + 1;
    let mut tableau = vec![0.0; rows * cols];

    let idx = |r: usize, c_idx: usize| r * cols + c_idx;

    // Fill constraint rows
    for i in 0..m {
        for j in 0..n {
            tableau[idx(i, j)] = a_ub[i * n + j] * row_factor[i] * col_factor[j];
        }
        // Slack variable
        tableau[idx(i, n + i)] = 1.0;
        // RHS
        tableau[idx(i, total_vars)] = b_ub[i] * row_factor[i];
    }

    // Objective row: minimize c^T x => last row is c coefficients
    for j in 0..n {
        tableau[idx(m, j)] = scaled_c[j];
    }

    // Basis tracking
    let mut basis: Vec<usize> = (n..n + m).collect();

    // A larger problem needs more steps. The usual number is a few times `m + n`.
    let max_iter = total_vars.saturating_mul(100).max(1000);
    // Dantzig's rule (most negative coefficient) can cycle on a degenerate
    // problem. After many degenerate pivots (steps of length 0) in a row, the
    // solver uses Bland's rule, which cannot cycle (issue #540). Bland's rule is
    // slow, so the next step that lowers the objective ends it.
    let mut degenerate = 0;
    for iter in 0..max_iter {
        let bland = degenerate > total_vars;
        // Find the entering variable.
        let mut pivot_col = None;
        let mut min_val = 0.0;
        for j in 0..total_vars {
            let val = tableau[idx(m, j)];
            if val >= min_val {
                continue;
            }
            let terms: f64 = (0..m)
                .map(|i| (cost(basis[i]) * tableau[idx(i, j)]).abs())
                .sum();
            if val < -1e-10 * (cost(j).abs() + terms) {
                min_val = val;
                pivot_col = Some(j);
                if bland {
                    // Bland: the first column with a negative coefficient.
                    break;
                }
            }
        }

        let pivot_col = match pivot_col {
            Some(col) => col,
            None => {
                // Optimal: no negative coefficients
                let (x, fun) = solution(&tableau, &basis);
                return Ok(LinprogResult {
                    x,
                    fun,
                    nit: iter,
                    success: true,
                    message: "Optimization terminated successfully.".into(),
                });
            }
        };

        // Minimum ratio test for leaving variable
        let mut pivot_row = None;
        let mut min_ratio = f64::INFINITY;
        let col_scale = scale_of(
            &(0..m)
                .map(|i| tableau[idx(i, pivot_col)])
                .collect::<Vec<_>>(),
        );
        for i in 0..m {
            let elem = tableau[idx(i, pivot_col)];
            if elem > 1e-10 * col_scale {
                let ratio = tableau[idx(i, total_vars)] / elem;
                let better = match pivot_row {
                    None => true,
                    // Bland: on a tie, the basic variable with the lowest index leaves.
                    // The tolerance is relative: an absolute one makes a tie of two small
                    // ratios, and the larger one breaks a constraint.
                    Some(row) if bland && (ratio - min_ratio).abs() <= 1e-12 * min_ratio.abs() => {
                        basis[i] < basis[row]
                    }
                    Some(_) => ratio < min_ratio,
                };
                if better {
                    min_ratio = min_ratio.min(ratio);
                    pivot_row = Some(i);
                }
            }
        }

        let pivot_row = match pivot_row {
            Some(row) => row,
            None => {
                return Ok(LinprogResult {
                    x: vec![0.0; n],
                    fun: f64::NEG_INFINITY,
                    nit: iter,
                    success: false,
                    message: "Problem is unbounded.".into(),
                });
            }
        };

        degenerate = if min_ratio <= 1e-12 {
            degenerate + 1
        } else {
            0
        };

        // Pivot operation
        let pivot_elem = tableau[idx(pivot_row, pivot_col)];
        for j in 0..cols {
            tableau[idx(pivot_row, j)] /= pivot_elem;
        }

        for i in 0..rows {
            if i == pivot_row {
                continue;
            }
            let factor = tableau[idx(i, pivot_col)];
            if factor != 0.0 {
                for j in 0..cols {
                    tableau[idx(i, j)] -= factor * tableau[idx(pivot_row, j)];
                }
            }
        }

        basis[pivot_row] = pivot_col;
    }

    // Did not converge
    let (x, fun) = solution(&tableau, &basis);
    Ok(LinprogResult {
        x,
        fun,
        nit: max_iter,
        success: false,
        message: "Iteration limit reached.".into(),
    })
}

/// Row and column factors that bring the entries of the `m` x `n` matrix `a` near 1.
///
/// All factors are 1 when the entries are within a factor of 1e6 of each other and of the
/// 1 of a slack variable. Each factor is a power of two, so it makes no rounding error.
fn equilibrate(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    // The nonzero entries as (row, column, log2 of the absolute value).
    let entries: Vec<(usize, usize, f64)> = (0..m * n)
        .filter(|&k| a[k] != 0.0)
        .map(|k| (k / n, k % n, a[k].abs().log2()))
        .collect();
    let (mut rows, mut cols) = (vec![0.0; m], vec![0.0; n]);
    let low = entries.iter().fold(0.0_f64, |acc, e| acc.min(e.2));
    let high = entries.iter().fold(0.0_f64, |acc, e| acc.max(e.2));
    if high - low > 1e6_f64.log2() {
        // Each step moves the middle of the exponents of each row, and then of each column, to 0.
        for _ in 0..10 {
            rows = middle_exponents(m, entries.iter().map(|e| (e.0, e.2 + cols[e.1])));
            cols = middle_exponents(n, entries.iter().map(|e| (e.1, e.2 + rows[e.0])));
        }
    }
    let power = |v: Vec<f64>| v.iter().map(|e| e.clamp(-1000.0, 1000.0).exp2()).collect();
    (power(rows), power(cols))
}

/// For each of `len` lines, minus the middle of its smallest and largest exponent, as an
/// integer. A line without an exponent gives 0.
fn middle_exponents(len: usize, exponents: impl Iterator<Item = (usize, f64)>) -> Vec<f64> {
    let mut range = vec![(f64::INFINITY, f64::NEG_INFINITY); len];
    for (line, e) in exponents {
        range[line] = (range[line].0.min(e), range[line].1.max(e));
    }
    let middle = |(low, high): (f64, f64)| {
        if low <= high {
            (-(low + high) / 2.0).round()
        } else {
            0.0
        }
    };
    range.into_iter().map(middle).collect()
}

/// Largest absolute value of `v`, or 1.0 when `v` has no finite positive value.
fn scale_of(v: &[f64]) -> f64 {
    let max = v.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
    if max.is_finite() && max > 0.0 {
        max
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_rows_give_the_same_optimum_as_unscaled_rows() {
        // Maximize x + y with x <= 1 and x + y <= 3; every row is scaled by 1e-15.
        let scaled = linprog(&[-1.0, -1.0], &[1e-15, 0.0, 1e-15, 1e-15], &[1e-15, 3e-15]).unwrap();
        let plain = linprog(&[-1.0, -1.0], &[1.0, 0.0, 1.0, 1.0], &[1.0, 3.0]).unwrap();
        assert!(scaled.success && plain.success);
        for r in [&scaled, &plain] {
            assert!((r.x[0] - 1.0).abs() < 1e-9, "{:?}", r.x);
            assert!((r.x[1] - 2.0).abs() < 1e-9, "{:?}", r.x);
            assert!((r.fun + 3.0).abs() < 1e-9, "{}", r.fun);
        }
    }

    #[test]
    fn small_row_coefficient_is_not_unbounded() {
        // Minimize -x subject to 1e-11 x <= 1: the optimum is x = 1e11.
        let r = linprog(&[-1.0], &[1e-11], &[1.0]).unwrap();
        assert!(r.success, "{}", r.message);
        assert!((r.x[0] - 1e11).abs() < 1.0, "{:?}", r.x);
        assert!((r.fun + 1e11).abs() < 1.0, "{}", r.fun);
    }

    #[test]
    fn small_objective_coefficient_is_optimised() {
        // Minimize -1e-11 x subject to x <= 1: the optimum is x = 1.
        let r = linprog(&[-1e-11], &[1.0], &[1.0]).unwrap();
        assert!(r.success);
        assert!((r.x[0] - 1.0).abs() < 1e-9, "{:?}", r.x);
        assert!((r.fun + 1e-11).abs() < 1e-20, "{}", r.fun);
    }

    /// After one step the reduced cost of the first column is a rounding error below 0,
    /// which does not start a new step.
    #[test]
    fn a_rounding_error_is_no_negative_cost() {
        let r = linprog(&[-0.2, -0.6], &[0.3, 0.9], &[10.0]).unwrap();
        assert!(r.success, "{}", r.message);
        assert_eq!(r.nit, 1);
        assert!((r.fun + 20.0 / 3.0).abs() < 1e-12, "{}", r.fun);
    }

    /// The column of the entering variable has no nonzero entry.
    #[test]
    fn a_zero_column_with_a_negative_cost_is_unbounded() {
        let r = linprog(&[-1.0], &[0.0], &[1.0]).unwrap();
        assert!(!r.success);
        assert_eq!(r.fun, f64::NEG_INFINITY);
    }

    /// A large cost of one column made the cost of another column look like 0 (#1713).
    #[test]
    fn a_small_cost_next_to_a_large_one_is_optimised() {
        let r = linprog(&[-1.0, 1e10], &[1.0, 0.0, 0.0, 1.0], &[5.0, 5.0]).unwrap();
        assert!(r.success, "{}", r.message);
        assert_eq!((r.x, r.fun), (vec![5.0, 0.0], -5.0));
        let r = linprog(&[-0.01, 5e8], &[1.0, 1.0], &[100.0]).unwrap();
        assert!(r.success, "{}", r.message);
        assert_eq!((r.x, r.fun), (vec![100.0, 0.0], -1.0));
    }

    #[test]
    fn zero_row_and_zero_objective_keep_unit_scale() {
        // A zero constraint row and a zero objective are not scaled.
        let r = linprog(&[0.0, 0.0], &[0.0, 0.0], &[1.0]).unwrap();
        assert!(r.success);
        assert_eq!(r.x, vec![0.0, 0.0]);
    }

    #[test]
    fn test_linprog_basic() {
        // Minimize -x - 2y
        // s.t. x + y <= 4, x <= 3, y <= 3
        let c = vec![-1.0, -2.0];
        let a_ub = vec![1.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let b_ub = vec![4.0, 3.0, 3.0];
        let result = linprog(&c, &a_ub, &b_ub).unwrap();
        assert!(result.success);
        assert!((result.x[0] - 1.0).abs() < 1e-6);
        assert!((result.x[1] - 3.0).abs() < 1e-6);
        assert!((result.fun - (-7.0)).abs() < 1e-6);
    }

    #[test]
    fn test_linprog_single_variable() {
        // Minimize -3x, s.t. x <= 5
        let c = vec![-3.0];
        let a_ub = vec![1.0];
        let b_ub = vec![5.0];
        let result = linprog(&c, &a_ub, &b_ub).unwrap();
        assert!(result.success);
        assert!((result.x[0] - 5.0).abs() < 1e-6);
        assert!((result.fun - (-15.0)).abs() < 1e-6);
    }

    #[test]
    fn test_linprog_already_optimal() {
        // Minimize x + y, s.t. x + y <= 10 — optimum at origin
        let c = vec![1.0, 1.0];
        let a_ub = vec![1.0, 1.0];
        let b_ub = vec![10.0];
        let result = linprog(&c, &a_ub, &b_ub).unwrap();
        assert!(result.success);
        assert!(result.x[0].abs() < 1e-6);
        assert!(result.x[1].abs() < 1e-6);
        assert!(result.fun.abs() < 1e-6);
    }

    #[test]
    fn test_linprog_empty_objective_is_invalid_input() {
        let err = linprog(&[], &[], &[]).unwrap_err();
        assert!(matches!(err, OptimizeError::InvalidInput(ref m) if m == "empty objective"));
    }

    #[test]
    fn test_linprog_negative_bound_is_invalid_input() {
        let err = linprog(&[1.0], &[1.0, 1.0], &[1.0, -2.0]).unwrap_err();
        assert!(
            matches!(err, OptimizeError::InvalidInput(ref m) if m.contains("b_ub[1]")),
            "{err:?}"
        );
    }

    #[test]
    fn test_linprog_unbounded_problem_reports_failure() {
        // Minimize -x - y, s.t. x - y <= 1. Raise x and y together without limit.
        let result = linprog(&[-1.0, -1.0], &[1.0, -1.0], &[1.0]).unwrap();
        assert!(!result.success);
        assert_eq!(result.fun, f64::NEG_INFINITY);
        assert_eq!(result.x, vec![0.0, 0.0]);
        assert_eq!(result.message, "Problem is unbounded.");
    }

    #[test]
    fn test_linprog_solves_a_problem_where_dantzig_cycles() {
        // Beale's example: the largest-coefficient rule cycles on it.
        // The optimum is x = (1, 0, 1, 0) with fun = -1.25, as SciPy finds.
        let c = vec![-0.75, 20.0, -0.5, 6.0];
        let a_ub = vec![
            0.25, -8.0, -1.0, 9.0, //
            0.5, -12.0, -0.5, 3.0, //
            0.0, 0.0, 1.0, 0.0,
        ];
        let b_ub = vec![0.0, 0.0, 1.0];
        let result = linprog(&c, &a_ub, &b_ub).unwrap();
        assert!(result.success, "{}", result.message);
        assert!((result.fun + 1.25).abs() < 1e-12);
        let want = [1.0, 0.0, 1.0, 0.0];
        for (got, want) in result.x.iter().zip(want) {
            assert!((got - want).abs() < 1e-12, "{:?}", result.x);
        }
    }

    /// Klee-Minty cube of dimension `n`: Dantzig's rule visits all 2^n
    /// vertices. Maximize sum 2^(n-j) x_j subject to
    /// sum_{j<i} 2^(i-j+1) x_j + x_i <= 5^i. The optimum is 5^n.
    fn klee_minty(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let c = (1..=n).map(|j| -(2f64.powi((n - j) as i32))).collect();
        let mut a = vec![0.0; n * n];
        for i in 1..=n {
            for j in 1..i {
                a[(i - 1) * n + (j - 1)] = 2f64.powi((i - j + 1) as i32);
            }
            a[(i - 1) * n + (i - 1)] = 1.0;
        }
        let b = (1..=n).map(|i| 5f64.powi(i as i32)).collect();
        (c, a, b)
    }

    #[test]
    fn test_linprog_klee_minty_needs_2_to_the_n_minus_1_pivots() {
        let (c, a, b) = klee_minty(4);
        let result = linprog(&c, &a, &b).unwrap();
        assert!(result.success);
        assert_eq!(result.nit, 15);
        assert!((result.fun + 625.0).abs() < 1e-9);
        assert!((result.x[3] - 625.0).abs() < 1e-9);
    }

    #[test]
    fn test_linprog_reports_the_iteration_limit() {
        // Dimension 12 needs 4095 pivots, more than the limit of 100 * (12 + 12).
        let (c, a, b) = klee_minty(12);
        let result = linprog(&c, &a, &b).unwrap();
        assert!(!result.success);
        assert_eq!(result.nit, 2400);
        assert_eq!(result.message, "Iteration limit reached.");
        // The reported point is a basic point: feasible, and fun = c^T x.
        let fun: f64 = c.iter().zip(&result.x).map(|(a, b)| a * b).sum();
        assert!((result.fun - fun).abs() < 1e-6);
        assert!(result.x.iter().all(|&v| v >= -1e-9));
    }

    /// The limit grows with the problem. Before, it was 1000 for each size (#1667).
    #[test]
    fn a_problem_that_needs_more_than_1000_steps_has_a_solution() {
        let (c, a, b) = klee_minty(10);
        let result = linprog(&c, &a, &b).unwrap();
        assert!(result.success);
        assert_eq!(result.nit, 1023);
    }

    /// 12 workers and 12 tasks: most steps are degenerate (#1667).
    #[test]
    fn a_large_degenerate_problem_has_a_solution() {
        let n = 12;
        // Give each worker one task. The value of worker i for task j is i * j.
        let c: Vec<f64> = (0..n * n).map(|k| -((k / n * (k % n)) as f64)).collect();
        let row = |r: usize, k: usize| if r < n { k / n == r } else { k % n == r - n };
        let a: Vec<f64> = (0..2 * n * n * n)
            .map(|k| f64::from(row(k / (n * n), k % (n * n))))
            .collect();
        let result = linprog(&c, &a, &vec![1.0; 2 * n]).unwrap();
        assert!(result.success);
        // The best is task i for worker i: the sum of i^2.
        assert!((result.fun + 506.0).abs() < 1e-9, "{}", result.fun);
    }

    #[test]
    fn test_linprog_invalid_dimensions() {
        let c = vec![1.0, 2.0];
        let a_ub = vec![1.0]; // wrong size
        let b_ub = vec![5.0];
        assert!(linprog(&c, &a_ub, &b_ub).is_err());
    }

    /// Rows and columns in very different units give the same optimum (#1643).
    #[test]
    fn the_units_of_the_rows_and_the_columns_do_not_change_the_optimum() {
        // The optimum is x = (1, 5/3, 16/3) with fun = -49/3.
        let c = [-2.0, 1.0, -3.0];
        let a = [1.0, 0.0, 0.0, 1.0, -1.0, 2.0, 1.0, 1.0, 1.0];
        let b = [1.0, 10.0, 8.0];
        let units = [1.0, 1e-12, 1e12, 1e-150, 1e150];
        for k in 0..125 {
            let rows = [units[k % 5], units[k / 5 % 5], units[k / 25]];
            for cols in [[1.0; 3], [1e-11, 1.0, 1e11], [1e12, 1e-9, 1e3], [1e100; 3]] {
                let scaled_a: Vec<f64> = (0..9).map(|i| a[i] * rows[i / 3] * cols[i % 3]).collect();
                let scaled_b: Vec<f64> = (0..3).map(|i| b[i] * rows[i]).collect();
                let scaled_c: Vec<f64> = (0..3).map(|j| c[j] * cols[j]).collect();
                let r = linprog(&scaled_c, &scaled_a, &scaled_b).unwrap();
                assert!(r.success, "{rows:?} {cols:?}");
                assert!(
                    (r.fun + 49.0 / 3.0).abs() < 1e-9,
                    "{rows:?} {cols:?}: {}",
                    r.fun
                );
                assert!((r.x[0] * cols[0] - 1.0).abs() < 1e-9, "{rows:?} {cols:?}");
                assert!(
                    (r.x[1] * cols[1] - 5.0 / 3.0).abs() < 1e-9,
                    "{rows:?} {cols:?}"
                );
                assert!(
                    (r.x[2] * cols[2] - 16.0 / 3.0).abs() < 1e-9,
                    "{rows:?} {cols:?}"
                );
            }
        }
    }

    /// A row and a column of zeros next to entries in different units.
    #[test]
    fn a_zero_row_and_a_zero_column_keep_their_unit() {
        let a = [1e9, 0.0, 0.0, 0.0, 1e-9, 0.0];
        let r = linprog(&[-1.0, 1.0], &a, &[3e9, 1.0, 2e-9]).unwrap();
        assert!(r.success);
        assert!((r.x[0] - 2.0).abs() < 1e-12 && r.x[1] == 0.0, "{:?}", r.x);
    }

    /// A small entry in a column with a large one is still a constraint (#1643).
    #[test]
    fn a_small_entry_next_to_a_large_one_still_limits_the_solution() {
        let r = linprog(&[-1.0], &[1e11, 1.0], &[1e13, 1.0]).unwrap();
        assert!(r.success);
        assert!((r.x[0] - 1.0).abs() < 1e-12, "{:?}", r.x);
    }

    /// The bounds in another unit give the same solution in that unit (#1628).
    #[test]
    fn small_bounds_give_a_solution_that_keeps_the_constraints() {
        let a = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
        for unit in [1.0, 1e-13, 1e-200, 1e200] {
            let b = [unit, 2.0 * unit, unit];
            let r = linprog(&[-1.0, -1.0], &a, &b).unwrap();
            assert!(r.success);
            assert_eq!(r.x, [unit, unit], "{unit:e}");
        }
    }

    #[test]
    fn non_finite_input_is_an_error() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for (c, a, b) in [(bad, 1.0, 1.0), (-1.0, bad, 1.0), (-1.0, 1.0, bad)] {
                let err = linprog(&[c], &[a], &[b]).unwrap_err().to_string();
                assert!(err.contains("NaN or infinity"), "{err}");
            }
        }
    }
}
