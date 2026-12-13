//! Window functions: expanding and exponentially weighted moving (EWM).

use crate::frame::series::Series;
use crate::frame::value::{add_exact, mean_of_sum, Value};

/// Expanding window: accumulates all data from the start up to each point.
pub struct Expanding<'a> {
    series: &'a Series,
    min_periods: usize,
}

impl<'a> Expanding<'a> {
    /// Create a new expanding window.
    pub fn new(series: &'a Series) -> Self {
        Self {
            series,
            min_periods: 1,
        }
    }

    /// Set minimum periods required.
    pub fn min_periods(mut self, min_periods: usize) -> Self {
        self.min_periods = min_periods;
        self
    }

    /// Expanding sum.
    pub fn sum(&self) -> Series {
        // `-0.0` is the start value of `Iterator::sum`, so the sum of `-0.0` keeps its sign.
        self.scan(
            false,
            -0.0,
            |sum, x, _| sum + x,
            |sum, n| if n == 0 { 0.0 } else { sum },
        )
    }

    /// Expanding mean.
    pub fn mean(&self) -> Series {
        // The mean of equal values is that value, without the rounding error of their sum.
        self.scan(
            true,
            ((0.0, 0.0), None),
            |(sum, equal), x, n| {
                let equal = if n == 1 {
                    Some(x)
                } else {
                    equal.filter(|e| *e == x)
                };
                (add_exact(sum, x), equal)
            },
            |(sum, equal), n| equal.unwrap_or_else(|| mean_of_sum(sum, n)),
        )
    }

    /// Expanding min.
    pub fn min(&self) -> Series {
        self.scan(
            true,
            f64::INFINITY,
            |min, x, _| f64::min(min, x),
            |min, _| min,
        )
    }

    /// Expanding max.
    pub fn max(&self) -> Series {
        self.scan(
            true,
            f64::NEG_INFINITY,
            |max, x, _| f64::max(max, x),
            |max, _| max,
        )
    }

    /// Expanding standard deviation (sample).
    pub fn std(&self) -> Series {
        self.scan(false, (0.0, 0.0), add_to_variance, |s, n| {
            sample_variance(s, n).sqrt()
        })
    }

    /// Expanding variance (sample).
    pub fn var(&self) -> Series {
        self.scan(false, (0.0, 0.0), add_to_variance, sample_variance)
    }

    /// Run over the series once. `add(state, x, n)` adds the non-null value `x`, the `n`-th one.
    /// `value(state, n)` is the statistic of the `n` values up to here. When `null_when_empty`
    /// is true, a window with no non-null value gives Null, because the statistic has no
    /// value there.
    fn scan<S: Copy>(
        &self,
        null_when_empty: bool,
        mut state: S,
        add: impl Fn(S, f64, usize) -> S,
        value: impl Fn(S, usize) -> f64,
    ) -> Series {
        let mut count = 0;
        let result: Vec<Value> = self
            .series
            .values()
            .iter()
            .map(|v| {
                if let Some(x) = v.as_float().filter(|x| !x.is_nan()) {
                    count += 1;
                    state = add(state, x, count);
                }
                if (null_when_empty && count == 0) || count < self.min_periods {
                    Value::Null
                } else {
                    Value::Float(value(state, count))
                }
            })
            .collect();
        self.series.with_same_labels(result)
    }
}

/// The update of Welford for the mean and the sum of the squared deviations.
fn add_to_variance((mean, squares): (f64, f64), x: f64, n: usize) -> (f64, f64) {
    let delta = x - mean;
    let mean = mean + delta / n as f64;
    (mean, squares + delta * (x - mean))
}

/// The sample variance of `n` values; NaN for fewer than 2.
fn sample_variance((_, squares): (f64, f64), n: usize) -> f64 {
    if n < 2 {
        f64::NAN
    } else {
        squares / (n - 1) as f64
    }
}

/// Exponentially Weighted Moving (EWM) window.
///
/// A Null gives Null at its place and does not change the weights of the other values, as pandas
/// does with `ignore_na=True`. The default of pandas is `ignore_na=False`.
pub struct Ewm<'a> {
    series: &'a Series,
    /// Smoothing factor (0 < alpha <= 1). Higher = more weight on recent values.
    alpha: f64,
    /// Minimum number of non-null periods.
    min_periods: usize,
    /// Whether to adjust weights (divide by decaying adjustment factor).
    adjust: bool,
}

impl<'a> Ewm<'a> {
    /// Create EWM with a span parameter (alpha = 2 / (span + 1)).
    ///
    /// # Panics
    ///
    /// Panics when `span` is below 1 or not finite, as pandas raises `ValueError`.
    pub fn with_span(series: &'a Series, span: f64) -> Self {
        assert!(
            span.is_finite() && span >= 1.0,
            "ewm span must be a finite number of at least 1"
        );
        Self {
            series,
            alpha: 2.0 / (span + 1.0),
            min_periods: 1,
            adjust: true,
        }
    }

    /// Create EWM with an alpha parameter directly.
    ///
    /// # Panics
    ///
    /// Panics when `alpha` is not in (0, 1], as pandas raises `ValueError`.
    pub fn with_alpha(series: &'a Series, alpha: f64) -> Self {
        assert!(alpha > 0.0 && alpha <= 1.0, "ewm alpha must be in (0, 1]");
        Self {
            series,
            alpha,
            min_periods: 1,
            adjust: true,
        }
    }

    /// Create EWM with a halflife parameter (alpha = 1 - exp(-ln(2) / halflife)).
    ///
    /// # Panics
    ///
    /// Panics when `halflife` is not above 0 or not finite, as pandas raises `ValueError`.
    pub fn with_halflife(series: &'a Series, halflife: f64) -> Self {
        assert!(
            halflife.is_finite() && halflife > 0.0,
            "ewm halflife must be a finite number above 0"
        );
        // `exp_m1` keeps alpha above 0 for a very large halflife.
        let alpha = -(-f64::ln(2.0) / halflife).exp_m1();
        Self {
            series,
            alpha,
            min_periods: 1,
            adjust: true,
        }
    }

    /// Set minimum periods.
    pub fn min_periods(mut self, min_periods: usize) -> Self {
        self.min_periods = min_periods;
        self
    }

    /// Set adjust flag.
    pub fn adjust(mut self, adjust: bool) -> Self {
        self.adjust = adjust;
        self
    }

    /// EWM mean.
    pub fn mean(&self) -> Series {
        let vals: Vec<f64> = self
            .series
            .values()
            .iter()
            .map(|v| v.as_float().unwrap_or(f64::NAN))
            .collect();

        // The recursive form of pandas. The old mean has the weight of all values before:
        // their sum of weights for `adjust`, else 1.
        let new_wt = if self.adjust { 1.0 } else { self.alpha };
        let mut result = Vec::with_capacity(vals.len());
        let mut count = 0usize;
        let mut mean = 0.0;
        let mut old_wt = 0.0;

        for &x in &vals {
            if x.is_nan() {
                result.push(Value::Null);
                continue;
            }
            count += 1;
            if count == 1 {
                mean = x;
                old_wt = 1.0;
            } else {
                old_wt *= 1.0 - self.alpha;
                // A value equal to the mean does not change it, also not by a rounding error.
                if x != mean {
                    mean = (old_wt * mean + new_wt * x) / (old_wt + new_wt);
                }
                old_wt = if self.adjust { old_wt + new_wt } else { 1.0 };
            }
            result.push(if count >= self.min_periods {
                Value::Float(mean)
            } else {
                Value::Null
            });
        }

        self.series.with_same_labels(result)
    }

    /// EWM standard deviation.
    pub fn std(&self) -> Series {
        let var = self.var_internal();
        let data: Vec<Value> = var
            .iter()
            .map(|v| match v {
                Value::Float(f) if !f.is_nan() => Value::Float(f.sqrt()),
                _ => Value::Null,
            })
            .collect();
        self.series.with_same_labels(data)
    }

    /// EWM variance.
    pub fn var(&self) -> Series {
        self.series.with_same_labels(self.var_internal())
    }

    /// Internal: compute EWM variance values, as pandas does with `bias=False`.
    ///
    /// This is the weighted covariance of the series with itself, scaled by the
    /// bias factor `sum_wt^2 / (sum_wt^2 - sum_wt2)`. A null input gives `Null`.
    fn var_internal(&self) -> Vec<Value> {
        let decay = 1.0 - self.alpha;
        let new_wt = if self.adjust { 1.0 } else { self.alpha };
        let mut result = Vec::with_capacity(self.series.len());
        let mut count = 0usize;
        let mut mean = 0.0;
        let mut cov = 0.0;
        let mut sum_wt = 0.0;
        let mut sum_wt2 = 0.0;
        let mut old_wt = 0.0;

        for v in self.series.values() {
            let x = match v.as_float() {
                Some(x) if !x.is_nan() => x,
                _ => {
                    result.push(Value::Null);
                    continue;
                }
            };
            count += 1;

            if count == 1 {
                mean = x;
                cov = 0.0;
                sum_wt = 1.0;
                sum_wt2 = 1.0;
                old_wt = 1.0;
            } else {
                sum_wt *= decay;
                sum_wt2 *= decay * decay;
                old_wt *= decay;
                let old_mean = mean;
                // A value equal to the mean does not change it, also not by a rounding error.
                if x != mean {
                    mean = (old_wt * old_mean + new_wt * x) / (old_wt + new_wt);
                }
                cov = (old_wt * (cov + (old_mean - mean).powi(2)) + new_wt * (x - mean).powi(2))
                    / (old_wt + new_wt);
                sum_wt += new_wt;
                sum_wt2 += new_wt * new_wt;
                old_wt += new_wt;
                if !self.adjust {
                    sum_wt /= old_wt;
                    sum_wt2 /= old_wt * old_wt;
                    old_wt = 1.0;
                }
            }

            if count >= self.min_periods.max(2) {
                let num = sum_wt * sum_wt;
                let den = num - sum_wt2;
                if den > 0.0 {
                    result.push(Value::Float(cov * num / den));
                } else {
                    result.push(Value::Null);
                }
            } else {
                result.push(Value::Null);
            }
        }

        result
    }
}

// Extension methods for Series
impl Series {
    /// Create an expanding window.
    pub fn expanding(&self) -> Expanding<'_> {
        Expanding::new(self)
    }

    /// Create an EWM window with span.
    pub fn ewm_span(&self, span: f64) -> Ewm<'_> {
        Ewm::with_span(self, span)
    }

    /// Create an EWM window with alpha.
    pub fn ewm_alpha(&self, alpha: f64) -> Ewm<'_> {
        Ewm::with_alpha(self, alpha)
    }

    /// Create an EWM window with halflife.
    pub fn ewm_halflife(&self, halflife: f64) -> Ewm<'_> {
        Ewm::with_halflife(self, halflife)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One pass gives the same result as a new computation for each window (#1651).
    #[test]
    fn expanding_equals_the_statistic_of_each_prefix() {
        let mut seed = 5u64;
        let values: Vec<Value> = (0..300)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                match seed >> 61 {
                    0 => Value::Null,
                    1 => Value::Float(f64::NAN),
                    _ => Value::Float((seed >> 20) as f64 / 1e12 - 8.0),
                }
            })
            .collect();
        let s = Series::new(values.clone());
        let e = s.expanding().min_periods(3);
        let got = [e.sum(), e.mean(), e.min(), e.max(), e.var(), e.std()];
        for i in 0..values.len() {
            let w: Vec<f64> = values[..=i]
                .iter()
                .filter_map(|v| v.as_float().filter(|x| !x.is_nan()))
                .collect();
            if w.len() < 3 {
                assert!(got.iter().all(|g| g.values()[i].is_null()), "{i}");
                continue;
            }
            let n = w.len() as f64;
            let sum: f64 = w.iter().sum();
            let var = w.iter().map(|x| (x - sum / n).powi(2)).sum::<f64>() / (n - 1.0);
            let min = w.iter().copied().fold(f64::INFINITY, f64::min);
            let max = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for (g, want) in got.iter().zip([sum, sum / n, min, max, var, var.sqrt()]) {
                let g = g.values()[i].as_float().unwrap();
                assert!(
                    (g - want).abs() <= 1e-9 * want.abs().max(1.0),
                    "{i}: {g} {want}"
                );
            }
        }
    }

    #[test]
    fn a_very_large_halflife_keeps_a_weight_for_new_values() {
        let s = Series::new(vec![0.0, 1.0]);
        let out = s.ewm_halflife(1e20).adjust(false).mean();
        assert!(out.values()[1].as_float().unwrap() > 0.0);
    }

    #[test]
    fn test_expanding_sum() {
        let s = Series::new(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = s.expanding().sum();
        assert_eq!(result.iloc(0).unwrap(), &Value::Float(1.0));
        assert_eq!(result.iloc(1).unwrap(), &Value::Float(3.0));
        assert_eq!(result.iloc(2).unwrap(), &Value::Float(6.0));
        assert_eq!(result.iloc(3).unwrap(), &Value::Float(10.0));
        assert_eq!(result.iloc(4).unwrap(), &Value::Float(15.0));
    }

    #[test]
    fn test_expanding_mean() {
        let s = Series::new(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = s.expanding().mean();
        assert_eq!(result.iloc(0).unwrap(), &Value::Float(1.0));
        assert_eq!(result.iloc(1).unwrap(), &Value::Float(1.5));
        assert_eq!(result.iloc(2).unwrap(), &Value::Float(2.0));
        assert_eq!(result.iloc(4).unwrap(), &Value::Float(3.0));
    }

    #[test]
    fn test_expanding_min_max() {
        let s = Series::new(vec![3.0, 1.0, 4.0, 1.0, 5.0]);
        let mins = s.expanding().min();
        assert_eq!(mins.iloc(0).unwrap(), &Value::Float(3.0));
        assert_eq!(mins.iloc(1).unwrap(), &Value::Float(1.0));
        assert_eq!(mins.iloc(2).unwrap(), &Value::Float(1.0));

        let maxs = s.expanding().max();
        assert_eq!(maxs.iloc(0).unwrap(), &Value::Float(3.0));
        assert_eq!(maxs.iloc(2).unwrap(), &Value::Float(4.0));
        assert_eq!(maxs.iloc(4).unwrap(), &Value::Float(5.0));
    }

    #[test]
    fn test_expanding_std() {
        let s = Series::new(vec![1.0, 2.0, 3.0, 4.0]);
        let result = s.expanding().min_periods(2).std();
        assert!(result.iloc(0).unwrap().is_null());
        // std of [1, 2] = sqrt(0.5) ~ 0.707
        let v = result.iloc(1).unwrap().as_float().unwrap();
        assert!((v - 0.5f64.sqrt()).abs() < 1e-10);
    }

    #[test]
    fn test_expanding_min_periods() {
        let s = Series::new(vec![1.0, 2.0, 3.0]);
        let result = s.expanding().min_periods(3).sum();
        assert!(result.iloc(0).unwrap().is_null());
        assert!(result.iloc(1).unwrap().is_null());
        assert_eq!(result.iloc(2).unwrap(), &Value::Float(6.0));
    }

    #[test]
    fn test_ewm_mean_span() {
        let s = Series::new(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = s.ewm_span(3.0).mean();
        assert_eq!(result.len(), 5);
        // First value should be the value itself
        assert_eq!(result.iloc(0).unwrap(), &Value::Float(1.0));
        // Subsequent values should be weighted averages
        assert!(result.iloc(1).unwrap().as_float().is_some());
        assert!(result.iloc(4).unwrap().as_float().is_some());
    }

    #[test]
    fn test_ewm_mean_alpha() {
        let s = Series::new(vec![1.0, 2.0, 3.0]);
        let result = s.ewm_alpha(0.5).mean();
        assert_eq!(result.len(), 3);
        assert_eq!(result.iloc(0).unwrap(), &Value::Float(1.0));
    }

    #[test]
    fn test_ewm_non_adjusted() {
        let s = Series::new(vec![1.0, 2.0, 3.0]);
        let result = s.ewm_alpha(0.5).adjust(false).mean();
        assert_eq!(result.len(), 3);
        assert_eq!(result.iloc(0).unwrap(), &Value::Float(1.0));
        // ewma_1 = 0.5 * 2 + 0.5 * 1 = 1.5
        assert_eq!(result.iloc(1).unwrap(), &Value::Float(1.5));
        // ewma_2 = 0.5 * 3 + 0.5 * 1.5 = 2.25
        assert_eq!(result.iloc(2).unwrap(), &Value::Float(2.25));
    }

    #[test]
    fn test_ewm_var_std() {
        let s = Series::new(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let var_result = s.ewm_span(3.0).var();
        let std_result = s.ewm_span(3.0).std();
        assert_eq!(var_result.len(), 5);
        assert_eq!(std_result.len(), 5);
        // First value should be null (need at least 2 for variance)
        assert!(var_result.iloc(0).unwrap().is_null());
    }

    #[test]
    fn test_ewm_halflife() {
        let s = Series::new(vec![1.0, 2.0, 3.0, 4.0]);
        let result = s.ewm_halflife(1.0).mean();
        assert_eq!(result.len(), 4);
        assert!(result.iloc(0).unwrap().as_float().is_some());
    }

    /// The sum of equal values has a rounding error. It is not a variance, as in pandas (#1680).
    #[test]
    fn equal_values_have_no_spread_in_a_window_or_a_group() {
        use crate::frame::{AggFunc, DataFrame};
        for n in [3usize, 7, 30] {
            let s = Series::new(vec![0.1; n]);
            let last = |s: Series| s.values()[n - 1].clone();
            assert_eq!(s.mean().unwrap(), 0.1);
            assert_eq!((s.std().unwrap(), s.var().unwrap()), (0.0, 0.0));
            let zero = [
                s.rolling(3).std(),
                s.rolling(3).var(),
                s.expanding().std(),
                s.expanding().var(),
                s.ewm_alpha(0.3).std(),
                s.ewm_alpha(0.3).adjust(false).var(),
            ];
            for (i, got) in zero.into_iter().enumerate() {
                assert_eq!(last(got), Value::Float(0.0), "{i} {n}");
            }
            let same = [
                s.rolling(3).mean(),
                s.expanding().mean(),
                s.ewm_alpha(0.3).mean(),
                s.ewm_alpha(0.3).adjust(false).mean(),
            ];
            for (i, got) in same.into_iter().enumerate() {
                assert_eq!(last(got), Value::Float(0.1), "{i} {n}");
            }
            let df = DataFrame::from_columns(vec![
                ("g", Series::new(vec!["a"; n])),
                ("c", Series::new(vec!["k"; n])),
                ("v", s),
            ])
            .unwrap();
            let values = df.select(&["g", "v"]).unwrap();
            let groups = values.groupby(&["g"]).unwrap();
            for (got, want) in [
                (groups.mean(), 0.1),
                (groups.std(), 0.0),
                (groups.var(), 0.0),
                (groups.agg(&[("v", "mean")]), 0.1),
            ] {
                let got = got.unwrap();
                assert_eq!(got.col("v").unwrap().values()[0], Value::Float(want));
            }
            assert_eq!(df.describe()["v"]["mean"], 0.1);
            let table = df.pivot_table("v", "g", "c", AggFunc::Mean).unwrap();
            assert_eq!(table.col("k").unwrap().values()[0], Value::Float(0.1));
        }
    }

    /// A value that differs from the first one ends the rule for equal values.
    #[test]
    fn expanding_mean_after_equal_values_is_the_mean() {
        let s = Series::new(vec![2.0, 2.0, 5.0, 2.0, 5.0]);
        let want = [2.0, 2.0, 3.0, 2.75, 3.2].map(Value::Float);
        assert_eq!(s.expanding().mean().values(), want);
    }

    /// The labels and the name stay, as for `rolling`. Without them, `loc` gives another row.
    #[test]
    fn expanding_and_ewm_keep_the_labels_and_the_name() {
        let s = Series::with_name(vec![3.0, 1.0, 2.0], "v").sort(true);
        let labels = [1, 2, 0].map(Value::Int);
        assert_eq!(s.index().to_values(), labels);
        let (e, w) = (s.expanding(), s.ewm_alpha(0.5));
        let results = [
            e.sum(),
            e.mean(),
            e.min(),
            e.max(),
            e.std(),
            e.var(),
            w.mean(),
            w.std(),
            w.var(),
            s.rolling(2).sum(),
            s.cumsum(),
        ];
        for r in results {
            assert_eq!(r.index().to_values(), labels);
            assert_eq!(r.name(), Some("v"));
        }
        assert_eq!(e.max().loc(&Value::Int(0)).unwrap(), &Value::Float(3.0));
    }
}
