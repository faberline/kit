//! Descriptive statistics functions.
//!
//! Implements advanced statistical measures: skewness, kurtosis, z-scores, moments.

use crate::mean::{mean_and_rest, mean_of};

/// The value at the part `t` (above 0, below 1) of the way from `a` to `b`, as NumPy computes it.
/// It is never outside of `a` and `b`, and the value of two equal numbers is that number.
fn between(a: f64, b: f64, t: f64) -> f64 {
    let step = b - a;
    if a == b {
        a
    } else if !step.is_finite() {
        a * (1.0 - t) + b * t
    } else if t < 0.5 {
        a + step * t
    } else {
        b - step * (1.0 - t)
    }
}

/// True when the data are constant up to rounding error of the mean.
///
/// This is the test of SciPy: `m2 <= (eps * mean)^2`. `m2` is the population variance.
fn is_constant(m2: f64, mean: f64) -> bool {
    m2 <= (f64::EPSILON * mean).powi(2)
}

/// Calculate the skewness of a dataset.
///
/// Skewness measures the asymmetry of the distribution.
/// - Positive skew: tail extends to the right
/// - Negative skew: tail extends to the left
/// - Zero skew: symmetric distribution
///
/// Uses Fisher's definition (adjusted for sample size).
/// Returns NaN for fewer than 3 values and for data with zero variance (up to rounding error), as scipy.stats.skew.
pub fn skew(data: &[f64]) -> f64 {
    let n = data.len() as f64;
    if n < 3.0 {
        return f64::NAN;
    }

    let (mean, rest) = mean_and_rest(data);
    let m2: f64 = data.iter().map(|&x| (x - mean - rest).powi(2)).sum::<f64>() / n;
    let m3: f64 = data.iter().map(|&x| (x - mean - rest).powi(3)).sum::<f64>() / n;

    if is_constant(m2, mean) {
        return f64::NAN;
    }

    let g1 = m3 / m2.powf(1.5);

    // Adjust for sample bias (Fisher's adjustment)
    let adjustment = ((n * (n - 1.0)).sqrt()) / (n - 2.0);
    adjustment * g1
}

/// Calculate the kurtosis of a dataset.
///
/// Kurtosis measures the "tailedness" of the distribution.
/// - Excess kurtosis > 0: heavy tails (leptokurtic)
/// - Excess kurtosis < 0: light tails (platykurtic)
/// - Excess kurtosis = 0: normal distribution (mesokurtic)
///
/// Returns excess kurtosis (kurtosis - 3).
/// Returns NaN for fewer than 4 values and for data with zero variance (up to rounding error), as scipy.stats.kurtosis.
pub fn kurtosis(data: &[f64]) -> f64 {
    let n = data.len() as f64;
    if n < 4.0 {
        return f64::NAN;
    }

    let (mean, rest) = mean_and_rest(data);
    let m2: f64 = data.iter().map(|&x| (x - mean - rest).powi(2)).sum::<f64>() / n;
    let m4: f64 = data.iter().map(|&x| (x - mean - rest).powi(4)).sum::<f64>() / n;

    if is_constant(m2, mean) {
        return f64::NAN;
    }

    let g2 = m4 / (m2 * m2) - 3.0;

    // Adjust for sample bias
    let adjustment = (n - 1.0) / ((n - 2.0) * (n - 3.0));
    adjustment * ((n + 1.0) * g2 + 6.0)
}

/// Calculate z-scores (standard scores) for each data point.
///
/// Z-score = (x - mean) / std
///
/// Returns all NaN when there is one value or when the standard deviation is zero,
/// as scipy.stats.zscore.
pub fn zscore(data: &[f64]) -> Vec<f64> {
    let n = data.len() as f64;
    if n < 2.0 {
        return vec![f64::NAN; data.len()];
    }

    let (mean, rest) = mean_and_rest(data);
    let ss: f64 = data.iter().map(|&x| (x - mean - rest).powi(2)).sum();
    let std = (ss / (n - 1.0)).sqrt();

    if is_constant(ss / n, mean) {
        return vec![f64::NAN; data.len()];
    }

    data.iter().map(|&x| (x - mean - rest) / std).collect()
}

/// Calculate the nth central moment.
///
/// Central moment = E[(X - μ)^n]
pub fn moment(data: &[f64], n: i32) -> f64 {
    if data.is_empty() {
        return f64::NAN;
    }

    let (mean, rest) = mean_and_rest(data);
    data.iter().map(|&x| (x - mean - rest).powi(n)).sum::<f64>() / data.len() as f64
}

/// Calculate the nth raw moment.
///
/// Raw moment = E[X^n]
pub fn raw_moment(data: &[f64], n: i32) -> f64 {
    if data.is_empty() {
        return f64::NAN;
    }

    data.iter().map(|&x| x.powi(n)).sum::<f64>() / data.len() as f64
}

/// Calculate the mode of a dataset.
///
/// Returns the most frequent value. Values count as equal only when they
/// compare equal (`==`), so `0.0` and `-0.0` are one value. For continuous
/// data, this may not be meaningful.
/// On a tie, returns the smallest of the most frequent values, as
/// `scipy.stats.mode` does.
/// A NaN in the data gives NaN, as `scipy.stats.mode` does by default
/// and as [`median`] and [`percentile`] do (issue #521).
pub fn mode(data: &[f64]) -> Option<f64> {
    if data.is_empty() {
        return None;
    }
    if data.iter().any(|x| x.is_nan()) {
        return Some(f64::NAN);
    }

    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));

    // Count runs of equal values in ascending order. A later run replaces
    // the best run only when it is strictly longer, so a tie keeps the
    // smallest value.
    let mut best = (sorted[0], 0usize);
    let mut run = (sorted[0], 0usize);
    for &x in &sorted {
        if x == run.0 {
            run.1 += 1;
        } else {
            run = (x, 1);
        }
        if run.1 > best.1 {
            best = run;
        }
    }
    Some(best.0)
}

/// Calculate the median of a dataset.
/// A NaN in the data gives NaN, as `numpy.median` does (issue #521).
pub fn median(data: &[f64]) -> Option<f64> {
    if data.is_empty() {
        return None;
    }
    if data.iter().any(|x| x.is_nan()) {
        return Some(f64::NAN);
    }

    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));

    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        Some((sorted[mid - 1] + sorted[mid]) / 2.0)
    } else {
        Some(sorted[mid])
    }
}

/// Calculate the interquartile range (IQR).
pub fn iqr(data: &[f64]) -> Option<f64> {
    let q1 = percentile(data, 25.0)?;
    let q3 = percentile(data, 75.0)?;
    Some(q3 - q1)
}

/// Calculate the percentile of a dataset.
///
/// Uses linear interpolation between closest ranks.
/// A NaN in the data gives NaN, as `numpy.percentile` does (issue #521).
pub fn percentile(data: &[f64], p: f64) -> Option<f64> {
    if data.is_empty() || !(0.0..=100.0).contains(&p) {
        return None;
    }
    if data.iter().any(|x| x.is_nan()) {
        return Some(f64::NAN);
    }

    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));

    let idx = (p / 100.0) * (sorted.len() - 1) as f64;
    let lower = idx.floor() as usize;
    let upper = idx.ceil() as usize;

    if lower == upper {
        Some(sorted[lower])
    } else {
        Some(between(sorted[lower], sorted[upper], idx - lower as f64))
    }
}

/// Calculate the geometric mean.
pub fn geometric_mean(data: &[f64]) -> f64 {
    if data.is_empty() {
        return f64::NAN;
    }

    // A negative value or a NaN gives NaN. A zero gives 0, as SciPy.
    if data.iter().any(|&x| x < 0.0 || x.is_nan()) {
        return f64::NAN;
    }
    if data.contains(&0.0) {
        return 0.0;
    }

    let log_sum: f64 = data.iter().map(|&x| x.ln()).sum();
    (log_sum / data.len() as f64).exp()
}

/// Calculate the harmonic mean.
pub fn harmonic_mean(data: &[f64]) -> f64 {
    if data.is_empty() {
        return f64::NAN;
    }

    // A negative value or a NaN gives NaN. A zero gives 0, as SciPy.
    if data.iter().any(|&x| x < 0.0 || x.is_nan()) {
        return f64::NAN;
    }
    if data.contains(&0.0) {
        return 0.0;
    }

    let inv_sum: f64 = data.iter().map(|&x| 1.0 / x).sum();
    data.len() as f64 / inv_sum
}

/// Calculate the trimmed mean: the mean without the fraction `proportiontocut` of the values at
/// each end.
///
/// A fraction that leaves no value gives the median; SciPy raises an error there. A NaN in the
/// data or a NaN fraction gives NaN.
pub fn trim_mean(data: &[f64], proportiontocut: f64) -> f64 {
    // A NaN sorts to an end, so the cut could remove it without a trace.
    if data.is_empty() || proportiontocut.is_nan() || data.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }

    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));

    let n = sorted.len();
    let k = (n as f64 * proportiontocut) as usize;

    if k >= n.div_ceil(2) {
        return median(data).unwrap_or(f64::NAN);
    }

    let trimmed = &sorted[k..n - k];
    mean_of(trimmed)
}

/// Calculate the standard error of the mean.
pub fn sem(data: &[f64]) -> f64 {
    if data.len() < 2 {
        return f64::NAN;
    }

    let n = data.len() as f64;
    let (mean, rest) = mean_and_rest(data);
    let std = (data.iter().map(|&x| (x - mean - rest).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    std / n.sqrt()
}

/// Calculate the coefficient of variation: the sample standard deviation (ddof 1)
/// divided by the absolute value of the mean. The result is never negative;
/// `scipy.stats.variation` divides by the mean and keeps its sign.
pub fn variation(data: &[f64]) -> f64 {
    if data.is_empty() {
        return f64::NAN;
    }

    let n = data.len() as f64;
    let (mean, rest) = mean_and_rest(data);

    if mean == 0.0 {
        return f64::NAN;
    }

    let std = (data.iter().map(|&x| (x - mean - rest).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    std / mean.abs()
}

/// Calculate the median absolute deviation (MAD).
pub fn median_abs_deviation(data: &[f64]) -> f64 {
    if data.is_empty() {
        return f64::NAN;
    }

    let med = median(data).unwrap();
    let deviations: Vec<f64> = data.iter().map(|&x| (x - med).abs()).collect();
    median(&deviations).unwrap_or(f64::NAN)
}

/// Describe basic statistics of a dataset.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DescribeResult {
    /// Number of values in the data, NaN values included.
    pub count: usize,
    /// Arithmetic mean. NaN for empty data.
    pub mean: f64,
    /// Sample standard deviation (divisor `n - 1`). NaN for fewer than two values.
    pub std: f64,
    /// Smallest value. NaN for empty data or when the data holds a NaN.
    pub min: f64,
    /// First quartile (25th percentile, linear interpolation).
    pub q1: f64,
    /// Median (50th percentile).
    pub median: f64,
    /// Third quartile (75th percentile, linear interpolation).
    pub q3: f64,
    /// Largest value. NaN for empty data or when the data holds a NaN.
    pub max: f64,
    /// Skewness, as returned by [`skew`].
    pub skewness: f64,
    /// Excess kurtosis, as returned by [`kurtosis`].
    pub kurtosis: f64,
}

/// Calculate descriptive statistics for a dataset.
///
/// A NaN in the data gives NaN for every field except `count`, as
/// `scipy.stats.describe` does by default.
///
/// # Examples
///
/// ```
/// use scikit::stats::describe;
///
/// let d = describe(&[1.0, 2.0, 3.0, 4.0, 5.0]);
/// assert_eq!(d.count, 5);
/// assert!((d.mean - 3.0).abs() < 1e-12);
/// assert!((d.median - 3.0).abs() < 1e-12);
/// assert!((d.min - 1.0).abs() < 1e-12);
/// assert!((d.max - 5.0).abs() < 1e-12);
/// // Sample standard deviation: sqrt(10 / 4).
/// assert!((d.std - 2.5_f64.sqrt()).abs() < 1e-12);
/// ```
pub fn describe(data: &[f64]) -> DescribeResult {
    let n = data.len() as f64;

    let (mean, rest) = mean_and_rest(data);

    let std = if n > 1.0 {
        (data.iter().map(|&x| (x - mean - rest).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
    } else {
        f64::NAN
    };

    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    // A NaN in the data gives NaN for min and max too (issue #521).
    if data.iter().any(|x| x.is_nan()) {
        sorted = vec![f64::NAN];
    }

    DescribeResult {
        count: data.len(),
        mean,
        std,
        min: sorted.first().copied().unwrap_or(f64::NAN),
        q1: percentile(data, 25.0).unwrap_or(f64::NAN),
        median: median(data).unwrap_or(f64::NAN),
        q3: percentile(data, 75.0).unwrap_or(f64::NAN),
        max: sorted.last().copied().unwrap_or(f64::NAN),
        skewness: skew(data),
        kurtosis: kurtosis(data),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sum of many equal values has a rounding error. It is not a variance (#1648).
    #[test]
    fn equal_values_have_no_variance_for_any_length() {
        for n in [4, 7, 1000, 100_000] {
            for value in [0.1, -0.7, 1e-9, 1e15 + 0.3] {
                let data = vec![value; n];
                assert!(
                    skew(&data).is_nan() && kurtosis(&data).is_nan(),
                    "{value} {n}"
                );
                assert!(zscore(&data).iter().all(|z| z.is_nan()), "{value} {n}");
                assert_eq!(sem(&data), 0.0);
                assert_eq!(variation(&data), 0.0);
                assert_eq!(moment(&data, 2), 0.0);
                let d = describe(&data);
                assert_eq!((d.mean, d.std), (value, 0.0));
            }
        }
        assert!(describe(&[]).mean.is_nan());
    }

    #[test]
    fn percentile_nan_p_is_none() {
        assert_eq!(percentile(&[1.0, 2.0, 3.0], f64::NAN), None);
    }

    #[test]
    fn test_skew_symmetric() {
        // Symmetric distribution should have skewness near 0
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        assert!(skew(&data).abs() < 0.1);
    }

    #[test]
    fn test_skew_positive() {
        // Right-skewed distribution
        let data = vec![1.0, 1.0, 1.0, 1.0, 10.0];
        assert!(skew(&data) > 0.0);
    }

    #[test]
    fn test_kurtosis_normal() {
        // Normal-like distribution should have excess kurtosis near 0
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        assert!(kurtosis(&data).abs() < 2.0);
    }

    #[test]
    fn test_zscore() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let z = zscore(&data);
        assert_eq!(z.len(), 5);
        // Mean of z-scores should be 0
        let mean_z: f64 = z.iter().sum::<f64>() / z.len() as f64;
        assert!(mean_z.abs() < 1e-10);
    }

    #[test]
    fn test_mode() {
        let data = vec![1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0];
        assert_eq!(mode(&data), Some(3.0));
    }

    #[test]
    fn test_mode_large_values_stay_distinct() {
        assert_eq!(mode(&[1e9, 2e9, 2e9]), Some(2e9));
        assert_eq!(mode(&[1e12, 1e12 + 1.0, 1e12 + 1.0]), Some(1e12 + 1.0));
        assert_eq!(mode(&[-1e12, -1e12 - 1.0, -1e12 - 1.0]), Some(-1e12 - 1.0));
    }

    #[test]
    fn test_mode_tie_picks_smallest() {
        assert_eq!(mode(&[2.0, 1.0]), Some(1.0));
        assert_eq!(mode(&[3.0, 3.0, -1.0, 2.0, 2.0, -1.0]), Some(-1.0));
        assert_eq!(mode(&[5.0]), Some(5.0));
    }

    #[test]
    fn test_mode_is_deterministic() {
        let data: Vec<f64> = (0..64).map(|i| f64::from(i % 8) * 1.5).collect();
        let first = mode(&data);
        assert_eq!(first, Some(0.0));
        for _ in 0..32 {
            assert_eq!(mode(&data), first);
        }
    }

    #[test]
    fn test_median() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(median(&data), Some(3.0));

        let data2 = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(median(&data2), Some(2.5));
    }

    #[test]
    fn test_iqr() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let result = iqr(&data).unwrap();
        assert!((result - 4.0).abs() < 0.5);
    }

    #[test]
    fn test_geometric_mean() {
        let data = vec![2.0, 8.0];
        assert!((geometric_mean(&data) - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_harmonic_mean() {
        let data = vec![1.0, 2.0, 4.0];
        let hm = harmonic_mean(&data);
        assert!((hm - 12.0 / 7.0).abs() < 1e-10);
    }

    #[test]
    fn test_trim_mean() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let tm = trim_mean(&data, 0.1);
        // Should remove 1 element from each end
        assert!((tm - 5.5).abs() < 0.5);
    }

    #[test]
    fn test_sem() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let s = sem(&data);
        // std = sqrt(2.5), sem = sqrt(2.5) / sqrt(5)
        assert!((s - (2.5_f64.sqrt() / 5.0_f64.sqrt())).abs() < 1e-10);
    }

    #[test]
    fn test_variation() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let cv = variation(&data);
        // mean = 3, std = sqrt(2.5), cv = sqrt(2.5) / 3
        assert!((cv - 2.5_f64.sqrt() / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_describe() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = describe(&data);
        assert_eq!(result.count, 5);
        assert!((result.mean - 3.0).abs() < 1e-10);
        assert!((result.min - 1.0).abs() < 1e-10);
        assert!((result.max - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_moment() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        // Second central moment = variance (population)
        let m2 = moment(&data, 2);
        // Variance of [1,2,3,4,5] = 2.0 (population)
        assert!((m2 - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_raw_moment() {
        let data = vec![1.0, 2.0, 3.0];
        // First raw moment = mean
        let m1 = raw_moment(&data, 1);
        assert!((m1 - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_percentile() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        assert_eq!(percentile(&data, 50.0), Some(5.5)); // Median
        assert_eq!(percentile(&data, 0.0), Some(1.0));
        assert_eq!(percentile(&data, 100.0), Some(10.0));
    }

    #[test]
    fn test_median_abs_deviation() {
        let data = vec![1.0, 1.0, 2.0, 2.0, 4.0, 6.0, 9.0];
        let mad = median_abs_deviation(&data);
        // Median = 2, deviations = [1, 1, 0, 0, 2, 4, 7], median of deviations = 1
        assert!((mad - 1.0).abs() < 1e-10);
    }

    /// SciPy: NaN, also when the cut takes the place of the NaN.
    #[test]
    fn trim_mean_of_data_with_a_nan_is_nan() {
        for place in 0..5 {
            let mut data = [1.0, 2.0, 3.0, 4.0, 5.0];
            data[place] = f64::NAN;
            assert!(trim_mean(&data, 0.2).is_nan(), "{place}");
        }
        assert!(trim_mean(&[1.0, 2.0], f64::NAN).is_nan());
        assert_eq!(trim_mean(&[1.0, 2.0, 3.0, 4.0, 90.0], 0.2), 3.0);
        assert_eq!(trim_mean(&[1.0, 2.0, 3.0], 0.6), 2.0);
        assert!(trim_mean(&[], 0.1).is_nan());
    }

    /// The value between two equal numbers was one step above them (#1692).
    #[test]
    fn a_value_between_two_numbers_is_not_outside_of_them() {
        assert_eq!(between(0.1, 0.1, 0.18), 0.1);
        assert_eq!(between(1.0, 2.0, 0.25), 1.25);
        assert_eq!(between(1.0, 2.0, 0.75), 1.75);
        // The distance of the two numbers is above the largest f64.
        assert_eq!(between(-f64::MAX, f64::MAX, 0.5), 0.0);
        assert_eq!(between(f64::INFINITY, f64::INFINITY, 0.5), f64::INFINITY);
        for i in 1..1000 {
            let (b, t) = (0.1 + f64::from(i) * 1e-17, f64::from(i) / 1000.0);
            assert!((0.1..=b).contains(&between(0.1, b, t)), "{i}");
        }
    }

    #[test]
    fn the_percentile_of_equal_values_is_the_value() {
        assert_eq!(percentile(&[0.1, 0.1], 18.0), Some(0.1));
    }

    /// The sum of many Unix times has a rounding error, and the mean must not get it (#1688).
    #[test]
    fn the_mean_of_large_values_has_no_error_of_the_sum() {
        let base = 1.7e9;
        let data: Vec<f64> = (0..20_000).map(|i| base + (i % 7) as f64 * 0.1).collect();
        let offsets: Vec<f64> = data.iter().map(|x| x - base).collect();
        let want = base + offsets.iter().sum::<f64>() / 20_000.0;
        assert!((mean_of(&data) - want).abs() <= 2.4e-7);
        // An infinite mean stays infinite.
        assert_eq!(mean_of(&[1.0, f64::INFINITY]), f64::INFINITY);
    }

    /// The sum of `data` without a rounding error before the last step (Shewchuk), over the number.
    #[cfg(feature = "ts")]
    fn exact_mean(data: &[f64]) -> f64 {
        let mut parts: Vec<f64> = Vec::new();
        for &value in data {
            let mut x = value;
            let mut kept = Vec::new();
            for &y in &parts {
                let (big, small) = if x.abs() < y.abs() { (y, x) } else { (x, y) };
                let high = big + small;
                let low = small - (high - big);
                if low != 0.0 {
                    kept.push(low);
                }
                x = high;
            }
            kept.push(x);
            parts = kept;
        }
        parts.iter().sum::<f64>() / data.len() as f64
    }

    /// The correction of round 57 gave 0.5625 for the first case (#1690).
    #[test]
    fn the_mean_is_exact_when_large_values_cancel() {
        assert_eq!(mean_of(&[1e16, -1e16, 1.0, 0.5]), 0.375);
        assert_eq!(mean_of(&[1e300, -1e300, 1.0, 2.0, 3.0]), 1.2);
        assert_eq!(mean_of(&[f64::MAX, -f64::MAX, 3.0]), 1.0);
        assert_eq!(mean_of(&[f64::MAX, f64::MAX, 3.0]), f64::INFINITY);
        assert!(mean_of(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        assert!(mean_of(&[]).is_nan());
    }

    /// Far from 0 the mean is rounded by up to half a step of 256. The deviations take back the
    /// part that the rounding removed (#1713). The expected values come from rational
    /// arithmetic on the same floats.
    #[test]
    fn deviations_from_a_rounded_mean_keep_the_rounded_part() {
        let at = |steps: &[f64]| -> Vec<f64> { steps.iter().map(|k| 1.7e18 + 256.0 * k).collect() };
        let close = |got: f64, want: f64| {
            assert!(
                ((got - want) / want).abs() < 1e-12,
                "{got}, expected {want}"
            );
        };
        close(sem(&at(&[0.0, 1.0, 1.0])), 256.0 / 3.0);
        let data = at(&[0.0, 3.0, 3.0, 3.0, 7.0]);
        close(skew(&data), 0.595_936_921_443_789_5);
        close(kurtosis(&data), 2.190_426_638_917_793_8);
        let want = [
            -1.285_150_926_243_998_4,
            -0.080_321_932_890_249_9,
            1.526_116_724_914_747_8,
        ];
        for (got, want) in zscore(&data)
            .into_iter()
            .zip([0, 1, 1, 1, 2].map(|i| want[i]))
        {
            close(got, want);
        }
        assert!(moment(&data, 1).abs() < 1e-9, "{}", moment(&data, 1));
        close(moment(&data, 2), 325_058.56);
        close(moment(&data, 3), 74_088_185.856);
        close(variation(&data), 3.749_616_820_100_134e-16);
        close(describe(&data).std, 637.434_859_417_023_1);
    }

    /// The correction keeps equal values without variance, and NaN, infinity and an overflow give
    /// the results that they gave before #1713.
    #[test]
    fn the_rounded_part_of_the_mean_keeps_extreme_results() {
        let far = [1.7e18 + 256.0; 5];
        assert_eq!(sem(&far), 0.0);
        assert_eq!(moment(&far, 2), 0.0);
        assert!(skew(&far).is_nan() && kurtosis(&far).is_nan());
        assert!(zscore(&far).iter().all(|z| z.is_nan()));
        for bad in [f64::NAN, f64::INFINITY] {
            let data = [1.0, 2.0, bad, 4.0];
            assert!(sem(&data).is_nan() && moment(&data, 2).is_nan(), "{bad}");
            assert!(skew(&data).is_nan() && kurtosis(&data).is_nan(), "{bad}");
        }
        // The sum overflows: the mean is infinite, as before.
        let big = [f64::MAX, f64::MAX, -f64::MAX, 1.0];
        assert_eq!(sem(&big), f64::INFINITY);
        assert_eq!(moment(&[f64::MAX, f64::MAX, 0.0], 1), f64::NEG_INFINITY);
    }

    /// `docs/limits.md` states this limit. The exact mean is 0.2.
    #[test]
    fn the_mean_is_not_exact_when_values_of_1e35_cancel() {
        assert_ne!(mean_of(&[1e35, 1e18, 1.0, -1e35, -1e18]), 0.2);
        assert_eq!(mean_of(&[1e16, 1e14, 1.0, -1e16, -1e14]), 0.2);
    }

    /// Never worse than the plain sum, within the known bound of the exact sum, and the same bits
    /// in the three crates that have this mean.
    #[cfg(feature = "ts")]
    #[test]
    fn the_mean_of_random_data_is_as_good_as_the_exact_sum() {
        let mut state = 5_u64;
        let mut uniform = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        for case in 0..2000 {
            let n = 2 + case % 60;
            let mut data: Vec<f64> = (0..n).map(|_| uniform()).collect();
            match case % 6 {
                // Large values that cancel.
                0 => {
                    for i in 0..n / 2 {
                        let big = uniform() * 10f64.powi(12 + (case % 290) as i32);
                        data.push(big);
                        data.insert(i, -big);
                    }
                }
                1 => data.iter_mut().for_each(|x| *x += 1.7e9),
                2 => data.iter_mut().for_each(|x| *x *= 1e-310),
                3 => data.iter_mut().for_each(|x| *x *= f64::MAX / n as f64),
                4 => data.iter_mut().for_each(|x| *x = (*x * 1e6).round()),
                _ => {}
            }
            let got = mean_of(&data);
            let want = exact_mean(&data);
            let plain = data.iter().sum::<f64>() / data.len() as f64;
            let one_step = want.abs() * f64::EPSILON + f64::from_bits(1);
            let limit = (plain - want).abs().max(one_step);
            assert!((got - want).abs() <= limit, "{case}: {got} {want} {plain}");
            // The known bound of a compensated sum. The plain sum has one factor epsilon only.
            let size: f64 = data.iter().map(|x| x.abs() / data.len() as f64).sum();
            let rest = data.len() as f64 * f64::EPSILON.powi(2) * size;
            let error = (got - want).abs();
            assert!(error <= one_step + rest, "{case}: {got} {want}");

            let series = frame::Series::new(data.clone());
            assert_eq!(series.mean().unwrap().to_bits(), got.to_bits(), "{case}");
            let up_to_last = series.expanding().mean();
            let last = up_to_last.values().last().and_then(|v| v.as_float());
            assert_eq!(last.map(f64::to_bits), Some(got.to_bits()), "{case}");
            let length = vec![data.len()];
            let array = arraykit::NdArray::new(data, length).unwrap();
            assert_eq!(array.mean_f64().to_bits(), got.to_bits(), "{case}");
        }
    }
}
