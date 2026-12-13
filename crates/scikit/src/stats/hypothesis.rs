//! Hypothesis testing functions (scipy.stats equivalent).
//!
//! Implements t-tests, ANOVA, chi-square tests, and correlation tests.

use super::distributions::{chi2_sf, f_sf, student_t_two_sided_p, ContinuousDistribution, Normal};
use crate::mean::{mean_and_rest, mean_of, rounded_away};
use std::cmp::Ordering;

/// Result of a statistical test.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct TestResult {
    /// Test statistic value.
    pub statistic: f64,
    /// P-value (two-tailed unless otherwise specified).
    pub pvalue: f64,
}

impl TestResult {
    /// Create a new test result.
    pub fn new(statistic: f64, pvalue: f64) -> Self {
        Self { statistic, pvalue }
    }

    /// Check if result is significant at given alpha level.
    pub fn is_significant(&self, alpha: f64) -> bool {
        self.pvalue < alpha
    }
}

// ============================================================================
// T-Tests
// ============================================================================

/// The t-test result for samples without variance, as in SciPy: an infinite
/// statistic and p-value 0 when the means differ, NaN for both when they are equal.
fn zero_variance_t(mean_diff: f64) -> TestResult {
    if mean_diff == 0.0 || mean_diff.is_nan() {
        return TestResult::new(f64::NAN, f64::NAN);
    }
    TestResult::new(f64::INFINITY.copysign(mean_diff), 0.0)
}

/// One-sample t-test.
///
/// Tests whether the mean of a sample differs from a specified value.
///
/// # Arguments
/// * `sample` - The sample data (must have at least 2 elements)
/// * `popmean` - The population mean to test against
///
/// # Returns
/// Test statistic and p-value. Returns NaN for both if sample size < 2.
/// When the data has no variance, the statistic is infinite and the p-value is 0
/// if the means differ, and both are NaN if the means are equal.
pub fn ttest_1samp(sample: &[f64], popmean: f64) -> TestResult {
    let n = sample.len() as f64;

    // Validate minimum sample size
    if sample.len() < 2 {
        return TestResult::new(f64::NAN, f64::NAN);
    }

    // Far from 0 the rounded mean has an error as large as the deviations. `rest` is that error.
    let (mean, rest) = mean_and_rest(sample);
    let var: f64 = sample
        .iter()
        .map(|&x| (x - mean - rest).powi(2))
        .sum::<f64>()
        / (n - 1.0);
    let se = (var / n).sqrt();
    let diff = (mean - popmean) + rest;

    if se == 0.0 {
        return zero_variance_t(diff);
    }

    let t = diff / se;
    let df = n - 1.0;

    let pvalue = student_t_two_sided_p(df, t);

    TestResult::new(t, pvalue)
}

/// Independent two-sample t-test.
///
/// Tests whether the means of two independent samples differ.
///
/// # Arguments
/// * `a` - First sample (must have at least 2 elements)
/// * `b` - Second sample (must have at least 2 elements)
/// * `equal_var` - If true, assume equal variances (pooled t-test)
///
/// # Returns
/// Test statistic and p-value. Returns NaN for both if sample sizes < 2.
/// When the data has no variance, the statistic is infinite and the p-value is 0
/// if the means differ, and both are NaN if the means are equal.
pub fn ttest_ind(a: &[f64], b: &[f64], equal_var: bool) -> TestResult {
    // Validate minimum sample sizes
    if a.len() < 2 || b.len() < 2 {
        return TestResult::new(f64::NAN, f64::NAN);
    }

    let n1 = a.len() as f64;
    let n2 = b.len() as f64;

    // Each rounded mean and the part that its rounding removed, as in `ttest_1samp`.
    let (mean1, rest1) = mean_and_rest(a);
    let (mean2, rest2) = mean_and_rest(b);

    let var1: f64 = a.iter().map(|&x| (x - mean1 - rest1).powi(2)).sum::<f64>() / (n1 - 1.0);
    let var2: f64 = b.iter().map(|&x| (x - mean2 - rest2).powi(2)).sum::<f64>() / (n2 - 1.0);
    let diff = (mean1 - mean2) + (rest1 - rest2);

    let (t, df) = if equal_var {
        // Pooled variance
        let sp = ((n1 - 1.0) * var1 + (n2 - 1.0) * var2) / (n1 + n2 - 2.0);
        let se = (sp * (1.0 / n1 + 1.0 / n2)).sqrt();
        if se == 0.0 {
            return zero_variance_t(diff);
        }
        let t = diff / se;
        let df = n1 + n2 - 2.0;
        (t, df)
    } else {
        // Welch's t-test
        let se = (var1 / n1 + var2 / n2).sqrt();
        if se == 0.0 {
            return zero_variance_t(diff);
        }
        let t = diff / se;

        // Welch-Satterthwaite degrees of freedom
        let num = (var1 / n1 + var2 / n2).powi(2);
        let den = (var1 / n1).powi(2) / (n1 - 1.0) + (var2 / n2).powi(2) / (n2 - 1.0);
        if den == 0.0 || den.is_nan() {
            return TestResult::new(f64::NAN, f64::NAN);
        }
        let df = num / den;
        (t, df)
    };

    let pvalue = student_t_two_sided_p(df, t);

    TestResult::new(t, pvalue)
}

/// Paired t-test.
///
/// Tests whether the mean difference between paired observations differs from zero.
///
/// # Arguments
/// * `a` - First set of observations
/// * `b` - Second set of observations (paired with a)
///
/// # Returns
/// Test statistic and p-value
pub fn ttest_rel(a: &[f64], b: &[f64]) -> TestResult {
    if a.len() != b.len() {
        return TestResult::new(f64::NAN, f64::NAN);
    }

    let diffs: Vec<f64> = a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect();
    ttest_1samp(&diffs, 0.0)
}

// ============================================================================
// ANOVA
// ============================================================================

/// One-way ANOVA.
///
/// Tests whether the means of multiple groups differ.
///
/// # Arguments
/// * `groups` - Slice of group data arrays (need at least 2 groups, each with at least 2 elements)
///
/// # Returns
/// F-statistic and p-value. Returns NaN if invalid input. When no group has variance, the
/// statistic is infinite and the p-value is 0 if the means differ, and both are NaN if the
/// means are equal.
pub fn f_oneway(groups: &[&[f64]]) -> TestResult {
    // Validate: need at least 2 groups
    if groups.len() < 2 {
        return TestResult::new(f64::NAN, f64::NAN);
    }

    // Validate: each group must have at least 2 elements for within-group variance
    if groups.iter().any(|g| g.len() < 2) {
        return TestResult::new(f64::NAN, f64::NAN);
    }

    let k = groups.len() as f64;

    // Total sample size
    let n: f64 = groups.iter().map(|g| g.len() as f64).sum();

    // Group means
    let group_means: Vec<f64> = groups.iter().map(|g| mean_of(g)).collect();

    // Grand mean
    let grand_mean = if group_means.iter().all(|m| *m == group_means[0]) {
        group_means[0]
    } else {
        mean_of(&groups.concat())
    };

    // A rounded mean has an error of up to half a unit in the last place. Far from 0 that error
    // is as large as the differences between the groups. So each group also has the part of its
    // mean that the rounding removed (#1705).
    let rounded_away: Vec<f64> = groups
        .iter()
        .zip(&group_means)
        .map(|(g, &m)| rounded_away(g, m))
        .collect();

    // The distance of each group mean from the grand mean
    let offsets: Vec<f64> = group_means
        .iter()
        .zip(&rounded_away)
        .map(|(&m, &r)| (m - grand_mean) + r)
        .collect();
    let center = if offsets.iter().all(|d| *d == offsets[0]) {
        offsets[0]
    } else {
        // The weights are at most 1, so the sum does not overflow.
        groups
            .iter()
            .zip(&offsets)
            .map(|(g, &d)| g.len() as f64 / n * d)
            .sum()
    };

    // Between-group sum of squares
    let ss_between: f64 = groups
        .iter()
        .zip(&offsets)
        .map(|(g, &d)| g.len() as f64 * (d - center).powi(2))
        .sum();

    // Within-group sum of squares
    // `x - m` is exact for a value near the mean.
    let ss_within: f64 = groups
        .iter()
        .zip(group_means.iter().zip(&rounded_away))
        .flat_map(|(g, (&m, &r))| g.iter().map(move |&x| (x - m - r).powi(2)))
        .sum();

    let df_between = k - 1.0;
    let df_within = n - k;

    let ms_between = ss_between / df_between;
    let ms_within = ss_within / df_within;

    let f = ms_between / ms_within;

    let pvalue = f_sf(df_between, df_within, f);

    TestResult::new(f, pvalue)
}

// ============================================================================
// Chi-Square Tests
// ============================================================================

/// Chi-square test for independence (contingency table).
///
/// # Arguments
/// * `observed` - 2D contingency table (row-major)
/// * `rows` - Number of rows
/// * `cols` - Number of columns
///
/// # Returns
/// Chi-square statistic and p-value. Returns NaN for both if the table has fewer
/// than 2 rows or fewer than 2 columns, if a value is negative, or if a row sum or a
/// column sum is not finite or is `<= 0`. SciPy raises `ValueError` there.
///
/// There is no continuity correction. For a table of 2 rows and 2 columns, SciPy uses the
/// Yates correction by default; the result here is the one of `correction=False`.
///
/// # Panics
///
/// Panics if `observed.len()` is not `rows * cols`.
pub fn chi2_contingency(observed: &[f64], rows: usize, cols: usize) -> TestResult {
    if rows < 2 || cols < 2 {
        return TestResult::new(f64::NAN, f64::NAN);
    }
    assert_eq!(observed.len(), rows * cols);

    // Calculate row and column sums
    let row_sums: Vec<f64> = (0..rows)
        .map(|r| (0..cols).map(|c| observed[r * cols + c]).sum())
        .collect();

    let col_sums: Vec<f64> = (0..cols)
        .map(|c| (0..rows).map(|r| observed[r * cols + c]).sum())
        .collect();

    if row_sums
        .iter()
        .chain(col_sums.iter())
        .any(|&s| !s.is_finite() || s <= 0.0)
        || observed.iter().any(|&o| o < 0.0)
    {
        return TestResult::new(f64::NAN, f64::NAN);
    }

    let total: f64 = row_sums.iter().sum();

    // Calculate expected frequencies and chi-square statistic
    let mut chi2 = 0.0;
    for r in 0..rows {
        for c in 0..cols {
            let expected = row_sums[r] * col_sums[c] / total;
            let obs = observed[r * cols + c];
            chi2 += (obs - expected).powi(2) / expected;
        }
    }

    let df = ((rows - 1) * (cols - 1)) as f64;
    let pvalue = chi2_sf(df, chi2);

    TestResult::new(chi2, pvalue)
}

/// Chi-square goodness of fit test.
///
/// # Arguments
/// * `observed` - Observed frequencies
/// * `expected` - Expected frequencies
///
/// # Returns
/// Chi-square statistic and p-value. Returns NaN for both if the lengths differ,
/// if there are fewer than 2 values, or if any expected value is NaN or `<= 0`.
///
/// The two sums must be equal for the p-value to have a meaning. This function does not
/// check it; SciPy raises `ValueError` when they differ.
pub fn chisquare(observed: &[f64], expected: &[f64]) -> TestResult {
    if observed.len() != expected.len()
        || observed.len() < 2
        || expected.iter().any(|&e| e.is_nan() || e <= 0.0)
    {
        return TestResult::new(f64::NAN, f64::NAN);
    }

    let chi2: f64 = observed
        .iter()
        .zip(expected.iter())
        .map(|(&o, &e)| (o - e).powi(2) / e)
        .sum();

    let df = (observed.len() - 1) as f64;
    let pvalue = chi2_sf(df, chi2);

    TestResult::new(chi2, pvalue)
}

// ============================================================================
// Correlation Tests
// ============================================================================

/// Pearson correlation coefficient with significance test.
///
/// # Arguments
/// * `x` - First variable (must have at least 3 elements)
/// * `y` - Second variable (must have same length as x)
///
/// # Returns
/// Correlation coefficient and p-value. Returns NaN if invalid input or zero variance.
pub fn pearsonr(x: &[f64], y: &[f64]) -> TestResult {
    // Validate inputs
    if x.len() != y.len() || x.len() < 3 {
        return TestResult::new(f64::NAN, f64::NAN);
    }

    let n = x.len() as f64;

    // The deviations from the exact means, as in `ttest_1samp`.
    let (mean_x, rest_x) = mean_and_rest(x);
    let (mean_y, rest_y) = mean_and_rest(y);
    let dev_x = |v: f64| v - mean_x - rest_x;
    let dev_y = |v: f64| v - mean_y - rest_y;

    // Divide the deviations by their largest absolute value, as SciPy does.
    // The squares then neither overflow nor underflow, and r does not change.
    let scale_x = x.iter().fold(0.0_f64, |m, &v| m.max(dev_x(v).abs()));
    let scale_y = y.iter().fold(0.0_f64, |m, &v| m.max(dev_y(v).abs()));

    // Handle zero variance case
    if scale_x == 0.0 || scale_y == 0.0 {
        return TestResult::new(f64::NAN, f64::NAN);
    }

    let mut cov = 0.0;
    let mut var_x = 0.0;
    let mut var_y = 0.0;

    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = dev_x(xi) / scale_x;
        let dy = dev_y(yi) / scale_y;
        cov += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }

    // A rounding error must not give a value outside [-1, 1], as in SciPy.
    let r = (cov / (var_x * var_y).sqrt()).clamp(-1.0, 1.0);

    // Handle perfect correlation (r = ±1)
    if (r.abs() - 1.0).abs() < 1e-15 {
        return TestResult::new(r, 0.0);
    }

    // T-statistic for testing r = 0
    let t = r * ((n - 2.0) / (1.0 - r * r)).sqrt();
    let df = n - 2.0;

    let pvalue = student_t_two_sided_p(df, t);

    TestResult::new(r, pvalue)
}

/// Spearman rank correlation coefficient.
///
/// # Arguments
/// * `x` - First variable (must have at least 3 elements)
/// * `y` - Second variable (must have same length as x)
///
/// # Returns
/// Correlation coefficient and p-value. Returns NaN if invalid input or if an
/// input holds NaN. A `-0.0` and a `0.0` tie.
pub fn spearmanr(x: &[f64], y: &[f64]) -> TestResult {
    // Validate inputs. A NaN has no rank. SciPy propagates it
    // (nan_policy="propagate").
    let has_nan = x.iter().chain(y.iter()).any(|v| v.is_nan());
    if x.len() != y.len() || x.len() < 3 || has_nan {
        return TestResult::new(f64::NAN, f64::NAN);
    }

    // Convert to ranks
    let rank_x = to_ranks(x);
    let rank_y = to_ranks(y);

    // Compute Pearson correlation on ranks
    pearsonr(&rank_x, &rank_y)
}

/// Convert values to ranks. Tied values get the average of their ranks.
fn to_ranks(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut indexed: Vec<(usize, f64)> = values.iter().enumerate().map(|(i, &v)| (i, v)).collect();
    indexed.sort_by(|a, b| crate::cmp_nan_last(a.1, b.1));

    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        // Group i..j holds equal values; their 1-based positions are i+1..=j
        let mut j = i;
        while j < n && crate::cmp_nan_last(indexed[j].1, indexed[i].1) == Ordering::Equal {
            j += 1;
        }
        let avg = ((i + 1) + j) as f64 / 2.0;
        for &(orig_idx, _) in &indexed[i..j] {
            ranks[orig_idx] = avg;
        }
        i = j;
    }
    ranks
}

// ============================================================================
// Normality Tests
// ============================================================================

/// Kolmogorov-Smirnov test for normality.
///
/// # Arguments
/// * `x` - Sample data
///
/// # Returns
/// D statistic and p-value. Both are NaN when `x` has fewer than 2 values, is
/// constant, or holds a NaN or an infinite value.
///
/// The mean and the standard deviation come from the data, so the p-value is the one of
/// the test of Lilliefors. Up to 0.1 it comes from the formula of Dallal and Wilkinson
/// (1986), as in statsmodels `lilliefors(x, pvalmethod='approx')`. Above 0.1 it comes from
/// the modified statistic of Stephens (1974). There statsmodels reads a table of simulated
/// values, so its p-value is a little different.
///
/// Both formulas are approximations for 5 or more values. With fewer values the test tells
/// almost nothing. The p-value is not continuous at 0.1: it can go up by some hundredths
/// where the formula changes. For some thousand values or more, a p-value below 0.1 is too
/// large: a true 0.05 gives 0.07 for 10,000 values.
pub fn kstest_normal(x: &[f64]) -> TestResult {
    let n = x.len() as f64;
    // The deviations from the exact mean, as in `ttest_1samp`.
    let (mean, rest) = mean_and_rest(x);
    let std: f64 = (x.iter().map(|&v| (v - mean - rest).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    // Fewer than 2 values, constant data, NaN and infinity have no valid z-scores.
    if !(std.is_finite() && std > 0.0) {
        return TestResult::new(f64::NAN, f64::NAN);
    }

    let normal = Normal::standard();

    // Sort data
    let mut sorted = x.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));

    // Calculate D statistic
    let mut d = 0.0f64;
    for (i, &xi) in sorted.iter().enumerate() {
        let z = (xi - mean - rest) / std;
        let fn_x = (i + 1) as f64 / n;
        let f_x = normal.cdf(z);

        let d_plus = (fn_x - f_x).abs();
        let d_minus = (f_x - i as f64 / n).abs();
        d = d.max(d_plus).max(d_minus);
    }

    TestResult::new(d, lilliefors_pvalue(d, n))
}

/// The p-value of the statistic `d` of `n` values, when the mean and the standard
/// deviation of the normal distribution come from the same values.
fn lilliefors_pvalue(d: f64, n: f64) -> f64 {
    // Dallal and Wilkinson: good for a p-value up to 0.1, with `n` up to 100. For a
    // larger `n` the statistic is moved to the one for 100 values.
    let (kd, nd) = if n <= 100.0 {
        (d, n)
    } else {
        (d * (n / 100.0).powf(0.49), 100.0)
    };
    let shifted = nd + 2.78019;
    let p = (-7.01256 * kd * kd * shifted + 2.99587 * kd * shifted.sqrt() - 0.122119
        + 0.974598 / nd.sqrt()
        + 1.67997 / nd)
        .exp();
    if p <= 0.1 {
        return p;
    }
    // Stephens: a polynomial in the modified statistic. A `p` above 0.1 has a `k`
    // below 0.9.
    let k = (n.sqrt() - 0.01 + 0.85 / n.sqrt()) * d;
    let c: [f64; 5] = if k <= 0.302 {
        return 1.0;
    } else if k <= 0.5 {
        [2.76773, -19.828315, 80.709644, -138.55152, 81.218052]
    } else {
        [-4.901232, 40.662806, -97.490286, 94.029866, -32.355711]
    };
    c.iter()
        .rev()
        .fold(0.0, |sum, a| sum * k + a)
        .clamp(0.0, 1.0)
}

// ============================================================================
// Mann-Whitney U Test
// ============================================================================

/// Mann-Whitney U test (Wilcoxon rank-sum test).
///
/// Non-parametric test for comparing two independent samples.
///
/// # Arguments
/// * `x` - First sample
/// * `y` - Second sample
///
/// # Returns
/// U statistic of the first sample (`U1`, as SciPy returns it) and the
/// two-sided p-value. `U1` counts the pairs in which an `x` value is above a `y`
/// value, with a tie counting 1/2.
///
/// The p-value is the normal approximation with a tie correction and without a
/// continuity correction: `method="asymptotic", use_continuity=False` in SciPy.
/// The SciPy defaults give a different p-value, above all for small samples.
pub fn mannwhitneyu(x: &[f64], y: &[f64]) -> TestResult {
    // A NaN has no rank. SciPy propagates it (nan_policy="propagate").
    let has_nan = x.iter().chain(y.iter()).any(|v| v.is_nan());
    if x.is_empty() || y.is_empty() || has_nan {
        return TestResult::new(f64::NAN, f64::NAN);
    }

    let n1 = x.len() as f64;
    let n2 = y.len() as f64;

    // Combine (x first) and rank with tie averaging
    let all: Vec<f64> = x.iter().chain(y.iter()).copied().collect();
    let ranks = to_ranks(&all);

    // Sum of ranks for first sample
    let r1: f64 = ranks[..x.len()].iter().sum();

    // U statistic
    let u1 = r1 - n1 * (n1 + 1.0) / 2.0;
    let u2 = n1 * n2 - u1;
    let u = u1.min(u2); // for the p-value only

    // Normal approximation for p-value. The variance has a tie correction
    // (as in SciPy's asymptotic method): t is the size of each tie group.
    let mean_u = n1 * n2 / 2.0;
    let n = n1 + n2;
    let mut sorted = all.clone();
    sorted.sort_by(|a, b| crate::cmp_nan_last(*a, *b));
    let mut tie_sum = 0.0;
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i;
        while j < sorted.len() && crate::cmp_nan_last(sorted[j], sorted[i]) == Ordering::Equal {
            j += 1;
        }
        let t = (j - i) as f64;
        tie_sum += t * t * t - t;
        i = j;
    }
    let var_u = n1 * n2 / 12.0 * ((n + 1.0) - tie_sum / (n * (n - 1.0)));
    let std_u = var_u.sqrt();

    let z = (u - mean_u) / std_u;
    let normal = Normal::standard();
    let pvalue = 2.0 * normal.cdf(-z.abs());

    TestResult::new(u1, pvalue)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Equal values have no variance, also when their sum has a rounding error (#1648).
    #[test]
    fn samples_of_equal_values_have_no_variance() {
        let nan = |r: TestResult| r.statistic.is_nan() && r.pvalue.is_nan();
        let differ = |r: TestResult| r.statistic.is_infinite() && r.pvalue == 0.0;
        let (a, b, c) = ([0.1; 3], [0.1; 6], [0.7; 6]);
        assert!(nan(ttest_1samp(&a, 0.1)) && differ(ttest_1samp(&a, 0.2)));
        for equal_var in [true, false] {
            assert!(nan(ttest_ind(&a, &b, equal_var)), "{equal_var}");
            assert!(differ(ttest_ind(&a, &c, equal_var)), "{equal_var}");
        }
        assert!(nan(f_oneway(&[&a, &b])) && differ(f_oneway(&[&a, &b, &c])));
        assert!(nan(pearsonr(&a, &a)) && nan(pearsonr(&a, &[1.0, 2.0, 4.0])));
        assert!(nan(pearsonr(&[1.0, 2.0, 4.0], &a)));
        assert!(nan(kstest_normal(&a)) && nan(kstest_normal(&b)));
    }

    #[test]
    fn chi2_contingency_refuses_a_negative_count() {
        let r = chi2_contingency(&[-5.0, 10.0, 20.0, 3.0], 2, 2);
        assert!(r.statistic.is_nan() && r.pvalue.is_nan(), "{r:?}");
    }

    /// The p-value of a normal sample is uniform, so 5 % of the samples have one below
    /// 0.05 (#1669). With the p-value for a known mean it was 1 in 5000.
    #[test]
    fn kstest_normal_refuses_5_percent_of_the_normal_samples() {
        let mut state = 7_u64;
        let mut uniform = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
        };
        for (n, total) in [(8, 4000), (50, 2000), (400, 1000)] {
            let mut below = [0.0; 3];
            for _ in 0..total {
                let x: Vec<f64> = (0..n)
                    .map(|_| {
                        (-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos()
                    })
                    .collect();
                let p = kstest_normal(&x).pvalue;
                for (count, level) in below.iter_mut().zip([0.05, 0.2, 0.5]) {
                    *count += f64::from(u8::from(p < level)) / f64::from(total);
                }
            }
            for (share, level) in below.iter().zip([0.05, 0.2, 0.5]) {
                assert!(
                    (share - level).abs() < 0.2 * level + 0.01,
                    "{n} {level}: {share}"
                );
            }
        }
        // Uniform values are not normal.
        let x: Vec<f64> = (0..400).map(|_| uniform()).collect();
        assert!(kstest_normal(&x).pvalue < 0.01);
        // Above 0.1: the 15 % point of Stephens (1974) is 0.775 for the modified statistic.
        for n in [10.0_f64, 50.0, 1000.0] {
            let d = 0.775 / (n.sqrt() - 0.01 + 0.85 / n.sqrt());
            let p = lilliefors_pvalue(d, n);
            assert!((p - 0.15).abs() < 0.005, "{n}: {p}");
        }
        // The ends of the approximation.
        assert_eq!(lilliefors_pvalue(0.01, 100.0), 1.0);
        assert!(lilliefors_pvalue(0.9, 100.0) < 1e-100);
    }

    /// The limits in `docs/limits.md`.
    #[test]
    fn the_limits_of_the_lilliefors_pvalue() {
        // The 5 % point of Stephens (1974) is 0.895 for the modified statistic.
        for (n, want) in [(100.0_f64, 0.050), (1e4, 0.069), (1e6, 0.097)] {
            let d = 0.895 / (n.sqrt() - 0.01 + 0.85 / n.sqrt());
            let p = lilliefors_pvalue(d, n);
            assert!((p - want).abs() < 0.001, "{n}: {p}");
        }
        // The step at 0.1.
        let steps = (0..10_000).map(|i| lilliefors_pvalue(0.005 + f64::from(i) * 1e-6, 1e4));
        let steps: Vec<f64> = steps.collect();
        let up = steps.windows(2).map(|w| w[1] - w[0]).fold(0.0, f64::max);
        assert!((0.01..0.05).contains(&up), "{up}");
        // Two values always give the same p-value.
        assert_eq!(
            kstest_normal(&[1.0, 2.0]).pvalue,
            kstest_normal(&[0.0, 9.0]).pvalue
        );
        assert!(kstest_normal(&[1e300, 2e300, 4e300]).pvalue.is_nan());
        assert!(kstest_normal(&[1e-300, 2e-300, 4e-300]).pvalue.is_nan());
    }

    #[test]
    fn chi2_contingency_needs_two_rows_and_two_columns() {
        for (observed, rows, cols) in [
            (vec![1.0, 2.0, 3.0], 1, 3),
            (vec![1.0, 2.0, 3.0], 3, 1),
            (vec![], 0, 3),
            (vec![], 3, 0),
        ] {
            let result = chi2_contingency(&observed, rows, cols);
            assert!(result.statistic.is_nan() && result.pvalue.is_nan());
        }
    }

    #[test]
    fn chi2_contingency_zero_row_or_column_sum_is_nan() {
        // SciPy raises ValueError for a zero expected frequency.
        for observed in [
            [0.0, 0.0, 5.0, 5.0],
            [0.0, 5.0, 0.0, 5.0],
            [0.0; 4],
            [f64::INFINITY, 1.0, 1.0, 1.0],
        ] {
            let result = chi2_contingency(&observed, 2, 2);
            assert!(result.statistic.is_nan() && result.pvalue.is_nan());
        }
    }

    #[test]
    #[should_panic]
    fn chi2_contingency_panics_on_length_mismatch() {
        chi2_contingency(&[1.0, 2.0, 3.0], 2, 2);
    }

    #[test]
    fn kstest_normal_degenerate_data_is_nan() {
        for x in [
            &[3.0, 3.0, 3.0][..],
            &[5.0],
            &[1.0, f64::NAN, 2.0, 3.0],
            &[1.0, f64::INFINITY, 2.0],
        ] {
            let result = kstest_normal(x);
            assert!(result.statistic.is_nan() && result.pvalue.is_nan());
        }
    }

    #[test]
    fn kstest_normal_empty_pvalue_is_nan() {
        assert!(kstest_normal(&[]).pvalue.is_nan());
    }

    #[test]
    fn test_ttest_1samp() {
        let sample = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = ttest_1samp(&sample, 3.0);
        assert!(result.pvalue > 0.9); // Mean is exactly 3
    }

    #[test]
    fn test_ttest_ind() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![1.0, 2.0, 3.0];
        let result = ttest_ind(&a, &b, true);
        assert!(result.pvalue > 0.9); // Same samples
    }

    #[test]
    fn test_ttest_rel() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = ttest_rel(&a, &b);
        // When samples are identical, differences are all 0
        // t-statistic should be 0 or NaN, and p-value should be 1
        assert!(result.pvalue.is_nan() || result.pvalue > 0.5);
    }

    #[test]
    fn test_f_oneway() {
        let g1 = vec![1.0, 2.0, 3.0];
        let g2 = vec![1.0, 2.0, 3.0];
        let g3 = vec![1.0, 2.0, 3.0];
        let result = f_oneway(&[&g1, &g2, &g3]);
        assert!(result.pvalue > 0.9); // Same groups
    }

    #[test]
    fn test_chi2() {
        // 2x2 contingency table
        let observed = vec![10.0, 10.0, 10.0, 10.0];
        let result = chi2_contingency(&observed, 2, 2);
        assert!(result.pvalue > 0.9); // Independent
    }

    #[test]
    fn test_pearsonr() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let y = vec![2.0, 4.0, 6.0, 8.0, 10.0];
        let result = pearsonr(&x, &y);
        assert!((result.statistic - 1.0).abs() < 1e-10); // Perfect correlation
    }

    #[test]
    fn test_spearmanr() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let y = vec![2.0, 4.0, 6.0, 8.0, 10.0];
        let result = spearmanr(&x, &y);
        assert!((result.statistic - 1.0).abs() < 1e-10); // Perfect rank correlation
    }

    #[test]
    fn test_mannwhitneyu() {
        let x = vec![1.0, 2.0, 3.0];
        let y = vec![1.0, 2.0, 3.0];
        let result = mannwhitneyu(&x, &y);
        assert!(result.pvalue > 0.5); // Same samples
    }

    #[test]
    fn test_chisquare() {
        let observed = vec![10.0, 10.0, 10.0, 10.0];
        let expected = vec![10.0, 10.0, 10.0, 10.0];
        let result = chisquare(&observed, &expected);
        assert_eq!(result.statistic, 0.0); // Exactly as expected
        assert!(result.pvalue > 0.99);
    }

    #[test]
    fn test_kstest_normal() {
        // Approximately normal data
        let x = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
        let result = kstest_normal(&x);
        assert!(result.statistic >= 0.0 && result.statistic <= 1.0);
        assert!(result.pvalue >= 0.0 && result.pvalue <= 1.0);
    }

    #[test]
    fn test_is_significant() {
        let result = TestResult::new(2.0, 0.03);
        assert!(result.is_significant(0.05));
        assert!(!result.is_significant(0.01));
    }

    #[test]
    fn mannwhitneyu_statistic_is_u1_of_the_first_sample() {
        // scipy.stats.mannwhitneyu(x, y, use_continuity=False,
        // method='asymptotic').statistic = 31.5 for x of the large ranks.
        let x = [2.0, 3.0, 4.0, 4.0, 7.0, 8.0, 9.0];
        let y = [1.0, 2.0, 2.0, 3.0, 5.0, 6.0];
        let swapped = mannwhitneyu(&x, &y);
        let direct = mannwhitneyu(&y, &x);
        assert_eq!(swapped.statistic, 31.5);
        assert_eq!(direct.statistic, 10.5);
        assert!((swapped.pvalue - direct.pvalue).abs() < 1e-12);
    }

    #[test]
    fn rank_tests_propagate_nan_and_tie_signed_zeros() {
        // SciPy: nan_policy="propagate" gives nan for a NaN input.
        let r = spearmanr(&[1.0, 2.0, f64::NAN], &[1.0, 2.0, 3.0]);
        assert!(r.statistic.is_nan() && r.pvalue.is_nan());
        let r = spearmanr(&[1.0, 2.0, 3.0], &[1.0, f64::NAN, 3.0]);
        assert!(r.statistic.is_nan() && r.pvalue.is_nan());
        let r = mannwhitneyu(&[f64::NAN], &[1.0, 2.0]);
        assert!(r.statistic.is_nan() && r.pvalue.is_nan());
        let r = mannwhitneyu(&[1.0, 2.0], &[f64::NAN]);
        assert!(r.statistic.is_nan() && r.pvalue.is_nan());
        // SciPy: mannwhitneyu([0.0], [-0.0]) has U1 = 0.5.
        assert_eq!(mannwhitneyu(&[0.0], &[-0.0]).statistic, 0.5);
        // SciPy ranks [-0.0, 0.0, 1.0] as 1.5, 1.5, 3.
        assert_eq!(to_ranks(&[-0.0, 0.0, 1.0]), vec![1.5, 1.5, 3.0]);
    }

    /// A linear relation has a correlation of at most 1 and a small p-value (#1651).
    #[test]
    fn pearsonr_is_never_above_one() {
        for n in 3..200 {
            let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() * 0.1).collect();
            let y: Vec<f64> = x.iter().map(|v| 3.0 * v).collect();
            let r = pearsonr(&x, &y);
            assert!(r.statistic <= 1.0 && r.statistic > 1.0 - 1e-12, "{n}");
            assert!(r.pvalue < 1e-6, "{n}: {}", r.pvalue);
        }
    }

    #[test]
    fn pearsonr_does_not_overflow_or_underflow() {
        // SciPy divides the deviations by their largest absolute value, so
        // pearsonr([1e200, 2e200, 3e200], [1, 2, 3]) has r = 1.0.
        let y = [1.0, 2.0, 3.0];
        for scale in [1e200, 1e-200, 1e150, 1e-150] {
            let x = [scale, 2.0 * scale, 3.0 * scale];
            let r = pearsonr(&x, &y).statistic;
            assert!((r - 1.0).abs() < 1e-12, "scale {scale}: r = {r}");
            let r = pearsonr(&y, &x).statistic;
            assert!((r - 1.0).abs() < 1e-12, "scale {scale}: r = {r}");
        }
        let r = pearsonr(&[1e200, 2e200, 4e200], &[1e-200, 3e-200, 2e-200]);
        assert!((r.statistic - 0.327_326_835_353_988_8).abs() < 1e-12);
    }

    fn close_rel(actual: f64, expected: f64) {
        assert!(
            ((actual - expected) / expected).abs() < 1e-9,
            "actual {actual}, expected {expected}"
        );
    }

    #[test]
    fn p_values_do_not_round_to_zero_in_the_far_tail() {
        // chi2 = 100, df = 1: p = erfc(10 / sqrt(2)) = 1.523970604832105e-23
        // (SciPy: chisquare([100, 0], [50, 50])).
        let r = chisquare(&[100.0, 0.0], &[50.0, 50.0]);
        assert_eq!(r.statistic, 100.0);
        close_rel(r.pvalue, 1.523_970_604_832_105e-23);
        // chi2_contingency uses the same tail. For df = 1, chi2 = 100 here.
        let r = chi2_contingency(&[100.0, 0.0, 0.0, 100.0], 2, 2);
        assert!(r.pvalue > 0.0 && r.pvalue < 1e-20, "p = {}", r.pvalue);
        // A t statistic of 1e20 with df = 1 has two-sided p = (2 / pi) * 1e-20.
        let r = ttest_1samp(&[-1.0, 1.0], 1e20);
        assert!(r.pvalue > 0.0 && r.pvalue < 1e-18, "p = {}", r.pvalue);
        // One-way ANOVA with a huge F ratio keeps a positive p-value.
        let r = f_oneway(&[&[1.0, 1.01, 0.99, 1.0], &[100.0, 100.01, 99.99, 100.0]]);
        assert!(r.pvalue > 0.0 && r.pvalue < 1e-12, "p = {}", r.pvalue);
    }

    /// The statistic is exact also when the values are far from 0 (#1705). The expected values
    /// are those of rational arithmetic on the same floats.
    #[test]
    fn f_oneway_is_exact_far_from_zero() {
        for t in [1e9, 1.7e12, -1.7e12] {
            let check = |groups: &[&[f64]], want: f64| {
                let f = f_oneway(groups).statistic;
                assert!(
                    ((f - want) / want).abs() < 1e-12,
                    "t = {t}: {f}, expected {want}"
                );
            };
            let at = |offsets: &[f64]| offsets.iter().map(|x| t + x).collect::<Vec<f64>>();
            check(&[&at(&[0.0, 1.0, 3.0]), &at(&[1.0, 2.0, 3.0])], 0.4);
            check(&[&at(&[0.0, 0.0, 1.0]), &at(&[0.0, 1.0, 1.0])], 0.5);
            let (a, b) = (at(&[0.0, 0.01, 0.03]), at(&[0.01, 0.02, 0.03]));
            check(&[&a, &b], exact_two_groups(t, &a, &b));
            let (a, b) = (at(&[0.0, 0.01]), at(&[0.02, 0.05, 0.04]));
            let c = at(&[0.01, 0.01, 0.02, 0.0]);
            let zeroed = |g: &[f64]| g.iter().map(|x| x - t).collect::<Vec<f64>>();
            let near_zero = f_oneway(&[&zeroed(&a), &zeroed(&b), &zeroed(&c)]).statistic;
            check(&[&a, &b, &c], near_zero);
        }
    }

    /// Far from 0 the mean is rounded by up to half a step of 256. The deviations and the
    /// difference of the means take back the part that the rounding removed (#1713). The
    /// expected values come from rational arithmetic on the same floats.
    #[test]
    fn t_tests_and_pearsonr_keep_the_rounded_part_of_the_mean() {
        let x = 1.7e18;
        let a = [x, x + 256.0, x + 256.0];
        let b = [x, x, x + 256.0];
        close_rel(
            ttest_ind(&a, &b, true).statistic,
            std::f64::consts::FRAC_1_SQRT_2,
        );
        close_rel(
            ttest_ind(&a, &b, false).statistic,
            std::f64::consts::FRAC_1_SQRT_2,
        );
        close_rel(ttest_1samp(&a, x).statistic, 2.0);
        close_rel(ttest_rel(&a, &[x; 3]).statistic, 2.0);
        close_rel(pearsonr(&a, &b).statistic, 0.5);
        let c = [0.0, 3.0, 3.0, 3.0, 7.0].map(|k| x + 256.0 * k);
        close_rel(kstest_normal(&c).statistic, 0.332_009_392_677_000_86);
    }

    /// Equal values keep no variance, and NaN and infinity give the results that they gave
    /// before #1713.
    #[test]
    fn the_rounded_part_of_the_mean_keeps_extreme_results() {
        let x = 1.7e18;
        let same = [x + 256.0; 3];
        assert_eq!(ttest_1samp(&same, x).statistic, f64::INFINITY);
        assert!(ttest_1samp(&same, x + 256.0).statistic.is_nan());
        assert_eq!(ttest_ind(&same, &[x; 3], true).statistic, f64::INFINITY);
        assert!(pearsonr(&same, &[1.0, 2.0, 3.0]).statistic.is_nan());
        assert!(kstest_normal(&same).statistic.is_nan());
        for bad in [f64::NAN, f64::INFINITY] {
            let data = [1.0, 2.0, bad];
            assert!(ttest_1samp(&data, 0.0).statistic.is_nan(), "{bad}");
            assert!(
                ttest_ind(&data, &[1.0, 2.0], true).statistic.is_nan(),
                "{bad}"
            );
            assert!(
                pearsonr(&data, &[1.0, 2.0, 4.0]).statistic.is_nan(),
                "{bad}"
            );
        }
    }

    /// The statistic of two groups near `t`. `x - t` has no rounding error for them.
    fn exact_two_groups(t: f64, a: &[f64], b: &[f64]) -> f64 {
        let zeroed = |g: &[f64]| g.iter().map(|x| x - t).collect::<Vec<f64>>();
        f_oneway(&[&zeroed(a), &zeroed(b)]).statistic
    }

    /// Extreme input keeps the results that it had before #1705.
    #[test]
    fn f_oneway_of_extreme_input() {
        let big = 1.7e308;
        let f = |a: &[f64], b: &[f64]| f_oneway(&[a, b]).statistic;
        assert_eq!(f(&[1.0, 3.0], &[2.0, 2.0]), 0.0);
        assert!(f(&[2.0, 2.0], &[2.0, 2.0]).is_nan());
        assert_eq!(f(&[1.0, 1.0], &[2.0, 2.0]), f64::INFINITY);
        assert!(f(&[1.0, f64::NAN], &[2.0, 3.0]).is_nan());
        assert!(f(&[1.0, f64::INFINITY], &[2.0, 3.0]).is_nan());
        assert!(f(&[1.0, f64::NEG_INFINITY], &[2.0, f64::INFINITY]).is_nan());
        // The sum of the first group overflows.
        assert!(f(&[big, big, -big], &[0.0, 1.0]).is_nan());
        assert_eq!(f(&[big, -big], &[0.0, 1.0]), 0.0);
    }
}
