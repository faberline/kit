//! GroupBy operations for DataFrame.

use crate::frame::dataframe::DataFrame;
use crate::frame::error::{FrameError, Result};
use crate::frame::series::Series;
use crate::frame::value::{mean_f64, median_f64, var_f64, Value};
use std::collections::HashMap;

/// GroupBy object for aggregation operations.
pub struct GroupBy<'a> {
    df: &'a DataFrame,
    by: Vec<String>,
    groups: HashMap<Vec<Value>, Vec<usize>>,
}

impl<'a> GroupBy<'a> {
    /// Create a new GroupBy from DataFrame and column names.
    /// Rows with a null in any key column are dropped.
    ///
    /// # Errors
    ///
    /// As [`DataFrame::groupby`].
    pub fn new(df: &'a DataFrame, by: &[&str]) -> Result<Self> {
        if by.is_empty() {
            return Err(FrameError::InvalidOperation(
                "groupby needs at least one column".into(),
            ));
        }
        // Validate columns exist
        for &col_name in by {
            df.get(col_name)?;
        }

        // Build groups
        let mut groups: HashMap<Vec<Value>, Vec<usize>> = HashMap::new();

        for i in 0..df.nrows() {
            let key: Vec<Value> = by
                .iter()
                .map(|&col_name| df.get(col_name).unwrap().iloc(i).unwrap().clone())
                .collect();

            if key.iter().any(|v| v.is_null()) {
                continue;
            }
            groups.entry(key).or_default().push(i);
        }

        Ok(Self {
            df,
            by: by.iter().map(|s| s.to_string()).collect(),
            groups,
        })
    }

    /// Get number of groups.
    pub fn ngroups(&self) -> usize {
        self.groups.len()
    }

    /// Get group keys.
    pub fn groups(&self) -> &HashMap<Vec<Value>, Vec<usize>> {
        &self.groups
    }

    /// Sum aggregation.
    pub fn sum(&self) -> Result<DataFrame> {
        self.try_aggregate(|series, indices| {
            let vals = numeric_values(series, indices)?;
            Ok(Value::Float(crate::frame::value::sum_f64(&vals)))
        })
    }

    /// Mean aggregation.
    pub fn mean(&self) -> Result<DataFrame> {
        self.try_aggregate(|series, indices| {
            let vals = numeric_values(series, indices)?;
            Ok(if vals.is_empty() {
                Value::Null
            } else {
                Value::Float(mean_f64(&vals))
            })
        })
    }

    /// Count aggregation.
    pub fn count(&self) -> Result<DataFrame> {
        self.aggregate(|series, indices| {
            let count = indices
                .iter()
                .filter(|&&i| !series.iloc(i).map(|v| v.is_null()).unwrap_or(true))
                .count();
            Value::Int(count as i64)
        })
    }

    /// Min aggregation.
    pub fn min(&self) -> Result<DataFrame> {
        self.aggregate(|series, indices| {
            indices
                .iter()
                .filter_map(|&i| series.iloc(i).ok())
                .filter(|v| !v.is_null())
                .min()
                .cloned()
                .unwrap_or(Value::Null)
        })
    }

    /// Max aggregation.
    pub fn max(&self) -> Result<DataFrame> {
        self.aggregate(|series, indices| {
            indices
                .iter()
                .filter_map(|&i| series.iloc(i).ok())
                .filter(|v| !v.is_null())
                .max()
                .cloned()
                .unwrap_or(Value::Null)
        })
    }

    /// First non-null value in each group.
    pub fn first(&self) -> Result<DataFrame> {
        self.aggregate(first_non_null)
    }

    /// Last non-null value in each group.
    pub fn last(&self) -> Result<DataFrame> {
        self.aggregate(last_non_null)
    }

    /// Apply custom aggregation function.
    pub fn aggregate<F>(&self, agg_fn: F) -> Result<DataFrame>
    where
        F: Fn(&Series, &[usize]) -> Value,
    {
        self.try_aggregate(|series, indices| Ok(agg_fn(series, indices)))
    }

    /// Like `aggregate`, but the function can fail, and the error is returned.
    fn try_aggregate<F>(&self, agg_fn: F) -> Result<DataFrame>
    where
        F: Fn(&Series, &[usize]) -> Result<Value>,
    {
        // Get non-groupby columns
        let agg_cols: Vec<&str> = self
            .df
            .columns()
            .iter()
            .filter(|c| !self.by.contains(c))
            .map(|s| s.as_str())
            .collect();

        // Materialize groups as a sorted vector to ensure stable, deterministic iteration order
        let mut sorted_groups: Vec<(&Vec<Value>, &Vec<usize>)> = self.groups.iter().collect();
        sorted_groups.sort_by_key(|(k, _)| *k);

        // Build result columns
        let mut result_columns: Vec<(&str, Vec<Value>)> = Vec::new();

        // Add groupby columns
        for by_col in &self.by {
            let values: Vec<Value> = sorted_groups
                .iter()
                .map(|(key, _)| {
                    let idx = self.by.iter().position(|b| b == by_col).unwrap();
                    key[idx].clone()
                })
                .collect();
            result_columns.push((by_col.as_str(), values));
        }

        // Add aggregated columns
        for &col_name in &agg_cols {
            let series = self.df.get(col_name)?;
            let values: Vec<Value> = sorted_groups
                .iter()
                .map(|(_, indices)| agg_fn(series, indices))
                .collect::<Result<_>>()?;
            result_columns.push((col_name, values));
        }

        // Build DataFrame
        let columns: Vec<_> = result_columns
            .into_iter()
            .map(|(name, values)| (name, Series::new(values)))
            .collect();

        DataFrame::from_columns(columns)
    }

    /// Transform: apply a function and return result aligned with original DataFrame.
    ///
    /// Unlike aggregate, transform returns a value for each row in the original DataFrame.
    /// `transform_fn` gives one value for each of its row positions. A row without a value, also
    /// when the vector is too short, is Null, and more values than rows have no effect.
    ///
    /// # Example
    /// ```
    /// use frame::frame::{DataFrame, Series, Value};
    ///
    /// let category = Series::new(vec!["a", "a", "b", "b"]);
    /// let value = Series::new(vec![1.0, 3.0, 10.0, 14.0]);
    /// let df = DataFrame::from_columns(vec![("category", category), ("value", value)]).unwrap();
    /// // Z-score within each group
    /// let result = df.groupby(&["category"]).unwrap().transform(|series, indices| {
    ///     let vals: Vec<f64> = indices.iter()
    ///         .filter_map(|&i| series.iloc(i).ok()?.as_float())
    ///         .collect();
    ///     let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    ///     let std = (vals.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (vals.len() - 1) as f64).sqrt();
    ///     indices.iter().map(|&i| {
    ///         let v = series.iloc(i).ok()?.as_float()?;
    ///         Some(Value::Float((v - mean) / std))
    ///     }).collect()
    /// });
    /// assert_eq!(result.unwrap().nrows(), 4);
    /// ```
    pub fn transform<F>(&self, transform_fn: F) -> Result<DataFrame>
    where
        F: Fn(&Series, &[usize]) -> Vec<Option<Value>>,
    {
        // Get non-groupby columns
        let transform_cols: Vec<&str> = self
            .df
            .columns()
            .iter()
            .filter(|c| !self.by.contains(c))
            .map(|s| s.as_str())
            .collect();

        let n = self.df.nrows();

        // Build result columns with original data structure
        let mut result_columns: Vec<(&str, Vec<Value>)> = Vec::new();

        // Keep groupby columns
        for by_col in &self.by {
            let series = self.df.get(by_col)?;
            let values: Vec<Value> = (0..n)
                .map(|i| series.iloc(i).cloned().unwrap_or(Value::Null))
                .collect();
            result_columns.push((by_col.as_str(), values));
        }

        // Transform each column
        for &col_name in &transform_cols {
            let series = self.df.get(col_name)?;
            let mut result = vec![Value::Null; n];

            for indices in self.groups.values() {
                let transformed = transform_fn(series, indices);
                for (i, &row_idx) in indices.iter().enumerate() {
                    if let Some(Some(value)) = transformed.get(i) {
                        result[row_idx] = value.clone();
                    }
                }
            }

            result_columns.push((col_name, result));
        }

        let columns: Vec<_> = result_columns
            .into_iter()
            .map(|(name, values)| (name, Series::new(values)))
            .collect();

        let mut result = DataFrame::from_columns(columns)?;
        result.set_index(self.df.index().clone())?;
        Ok(result)
    }

    /// Filter: keep only groups that satisfy the predicate.
    ///
    /// # Example
    /// ```
    /// use frame::frame::{DataFrame, Series};
    ///
    /// let category = Series::new(vec!["a", "a", "b", "b"]);
    /// let value = Series::new(vec![10.0, 20.0, 40.0, 50.0]);
    /// let df = DataFrame::from_columns(vec![("category", category), ("value", value)]).unwrap();
    /// // Keep groups with mean > 30
    /// let result = df.groupby(&["category"]).unwrap().filter_groups(|df, indices| {
    ///     let vals: Vec<f64> = indices.iter()
    ///         .filter_map(|&i| df.get("value").ok()?.iloc(i).ok()?.as_float())
    ///         .collect();
    ///     vals.iter().sum::<f64>() / vals.len() as f64 > 30.0
    /// });
    /// assert_eq!(result.unwrap().nrows(), 2);
    /// ```
    pub fn filter_groups<F>(&self, predicate: F) -> Result<DataFrame>
    where
        F: Fn(&DataFrame, &[usize]) -> bool,
    {
        let mut keep_indices: Vec<usize> = Vec::new();

        for indices in self.groups.values() {
            if predicate(self.df, indices) {
                keep_indices.extend(indices);
            }
        }

        // Sort to maintain original order
        keep_indices.sort_unstable();

        self.df.iloc(&keep_indices)
    }

    /// Compute variance within each group.
    pub fn var(&self) -> Result<DataFrame> {
        self.try_aggregate(|series, indices| {
            let vals = numeric_values(series, indices)?;
            if vals.len() < 2 {
                return Ok(Value::Null);
            }
            Ok(Value::Float(var_f64(&vals)))
        })
    }

    /// Compute standard deviation within each group.
    pub fn std(&self) -> Result<DataFrame> {
        self.try_aggregate(std_of)
    }

    /// Compute median within each group.
    pub fn median(&self) -> Result<DataFrame> {
        self.try_aggregate(median_of)
    }

    /// Apply multiple aggregations.
    ///
    /// `aggs` holds pairs of a column name and an aggregation name. The
    /// output columns are the group-by columns, then one column for each pair
    /// in the order of `aggs`.
    ///
    /// An output column has the name of its input column. When the same input
    /// column is in two pairs, or the column is a group-by column, each such
    /// output column is named `<column>_<aggregation>`, for example `v_sum`.
    /// If two output columns still get the same name, the result is
    /// `FrameError::InvalidOperation`.
    pub fn agg(&self, aggs: &[(&str, &str)]) -> Result<DataFrame> {
        // Validate every aggregation name before any work is done.
        const KNOWN: [&str; 9] = [
            "sum", "mean", "count", "min", "max", "first", "last", "std", "median",
        ];
        let mut unknown: Vec<&str> = aggs
            .iter()
            .map(|&(_, name)| name)
            .filter(|a| !KNOWN.contains(a))
            .collect();
        unknown.sort();
        if let Some(name) = unknown.first() {
            return Err(FrameError::InvalidOperation(format!(
                "unknown aggregation: {}",
                name
            )));
        }

        let mut result_columns: Vec<(String, Vec<Value>)> = Vec::new();

        // Materialize groups as a sorted vector to ensure stable, deterministic iteration order
        let mut sorted_groups: Vec<(&Vec<Value>, &Vec<usize>)> = self.groups.iter().collect();
        sorted_groups.sort_by_key(|(k, _)| *k);

        // Add groupby columns
        for by_col in &self.by {
            let values: Vec<Value> = sorted_groups
                .iter()
                .map(|(key, _)| {
                    let idx = self.by.iter().position(|b| b == by_col).unwrap();
                    key[idx].clone()
                })
                .collect();
            result_columns.push((by_col.clone(), values));
        }

        // Add aggregated columns
        for &(col_name, agg_type) in aggs {
            let series = self.df.get(col_name)?;
            let values: Vec<Value> = sorted_groups
                .iter()
                .map(|(_, indices)| match agg_type {
                    "sum" => {
                        let vals = numeric_values(series, indices)?;
                        Ok(Value::Float(crate::frame::value::sum_f64(&vals)))
                    }
                    "mean" => {
                        let vals = numeric_values(series, indices)?;
                        Ok(if vals.is_empty() {
                            Value::Null
                        } else {
                            Value::Float(mean_f64(&vals))
                        })
                    }
                    "count" => {
                        let count = indices
                            .iter()
                            .filter(|&&i| !series.iloc(i).map(|v| v.is_null()).unwrap_or(true))
                            .count();
                        Ok(Value::Int(count as i64))
                    }
                    "min" => Ok(indices
                        .iter()
                        .filter_map(|&i| series.iloc(i).ok())
                        .filter(|v| !v.is_null())
                        .min()
                        .cloned()
                        .unwrap_or(Value::Null)),
                    "max" => Ok(indices
                        .iter()
                        .filter_map(|&i| series.iloc(i).ok())
                        .filter(|v| !v.is_null())
                        .max()
                        .cloned()
                        .unwrap_or(Value::Null)),
                    "first" => Ok(first_non_null(series, indices)),
                    "last" => Ok(last_non_null(series, indices)),
                    "std" => std_of(series, indices),
                    _ => median_of(series, indices), // "median"; every other name was validated at the top
                })
                .collect::<Result<_>>()?;
            let repeated = aggs.iter().filter(|&&(c, _)| c == col_name).count() > 1;
            let name = if repeated || self.by.iter().any(|b| b == col_name) {
                format!("{col_name}_{agg_type}")
            } else {
                col_name.to_string()
            };
            result_columns.push((name, values));
        }

        let (names, series): (Vec<String>, Vec<Series>) = result_columns
            .into_iter()
            .map(|(name, values)| (name, Series::new(values)))
            .unzip();

        DataFrame::from_columns(names.iter().map(String::as_str).zip(series).collect())
    }
}

/// The non-null values of the rows as `f64`. A non-null cell that is not
/// numeric (a String) is `FrameError::TypeMismatch`.
fn numeric_values(series: &Series, indices: &[usize]) -> Result<Vec<f64>> {
    indices
        .iter()
        .filter_map(|&i| series.iloc(i).ok())
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_float()
                .ok_or_else(|| FrameError::TypeMismatch("cannot convert to f64".into()))
        })
        .collect()
}

/// Sample standard deviation (ddof = 1) of the non-null values; `Null` for fewer than 2.
fn std_of(series: &Series, indices: &[usize]) -> Result<Value> {
    let vals = numeric_values(series, indices)?;
    if vals.len() < 2 {
        return Ok(Value::Null);
    }
    Ok(Value::Float(var_f64(&vals).sqrt()))
}

/// First non-null value of the group; `Null` when there is none.
fn first_non_null(series: &Series, indices: &[usize]) -> Value {
    indices
        .iter()
        .filter_map(|&i| series.iloc(i).ok())
        .find(|v| !v.is_null())
        .cloned()
        .unwrap_or(Value::Null)
}

/// Last non-null value of the group; `Null` when there is none.
fn last_non_null(series: &Series, indices: &[usize]) -> Value {
    indices
        .iter()
        .rev()
        .filter_map(|&i| series.iloc(i).ok())
        .find(|v| !v.is_null())
        .cloned()
        .unwrap_or(Value::Null)
}

/// Median of the non-null values; `Null` when there are none.
fn median_of(series: &Series, indices: &[usize]) -> Result<Value> {
    let vals = numeric_values(series, indices)?;
    if vals.is_empty() {
        return Ok(Value::Null);
    }
    Ok(Value::Float(median_f64(vals)))
}

// Extension trait for DataFrame
impl DataFrame {
    /// Group by columns.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::InvalidOperation`] when `by` is empty, as in pandas, and
    /// [`FrameError::ColumnNotFound`] for an unknown column.
    pub fn groupby(&self, by: &[&str]) -> Result<GroupBy<'_>> {
        GroupBy::new(self, by)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_df() -> DataFrame {
        DataFrame::from_columns(vec![
            ("category", Series::new(vec!["A", "B", "A", "B", "A"])),
            ("value", Series::new(vec![10.0, 20.0, 30.0, 40.0, 50.0])),
        ])
        .unwrap()
    }

    /// pandas: `df.groupby([])` gives `ValueError: No group keys passed!`.
    #[test]
    fn groupby_without_a_column_is_an_error() {
        let error = create_test_df().groupby(&[]).err().unwrap();
        assert!(matches!(error, FrameError::InvalidOperation(_)), "{error}");
    }

    #[test]
    fn test_groupby_sum() {
        let df = create_test_df();
        let result = df.groupby(&["category"]).unwrap().sum().unwrap();

        assert_eq!(result.nrows(), 2);
        // A: 10 + 30 + 50 = 90, B: 20 + 40 = 60
    }

    #[test]
    fn test_groupby_mean() {
        let df = create_test_df();
        let result = df.groupby(&["category"]).unwrap().mean().unwrap();

        assert_eq!(result.nrows(), 2);
        // A: (10 + 30 + 50) / 3 = 30, B: (20 + 40) / 2 = 30
    }

    #[test]
    fn test_groupby_count() {
        let df = create_test_df();
        let result = df.groupby(&["category"]).unwrap().count().unwrap();

        assert_eq!(result.nrows(), 2);
    }

    #[test]
    fn test_groupby_ngroups() {
        let df = create_test_df();
        let gb = df.groupby(&["category"]).unwrap();
        assert_eq!(gb.ngroups(), 2);
    }

    // Phase 2 GroupBy tests
    #[test]
    fn test_groupby_var() {
        let df = DataFrame::from_columns(vec![
            ("category", Series::new(vec!["A", "A", "B", "B"])),
            ("value", Series::new(vec![1.0, 3.0, 10.0, 20.0])),
        ])
        .unwrap();
        let result = df.groupby(&["category"]).unwrap().var().unwrap();
        assert_eq!(result.nrows(), 2);
    }

    #[test]
    fn test_groupby_std() {
        let df = DataFrame::from_columns(vec![
            ("category", Series::new(vec!["A", "A", "B", "B"])),
            ("value", Series::new(vec![1.0, 3.0, 10.0, 20.0])),
        ])
        .unwrap();
        let result = df.groupby(&["category"]).unwrap().std().unwrap();
        assert_eq!(result.nrows(), 2);
    }

    #[test]
    fn test_groupby_median() {
        let df = DataFrame::from_columns(vec![
            ("category", Series::new(vec!["A", "A", "A", "B", "B"])),
            ("value", Series::new(vec![1.0, 2.0, 3.0, 10.0, 20.0])),
        ])
        .unwrap();
        let result = df.groupby(&["category"]).unwrap().median().unwrap();
        assert_eq!(result.nrows(), 2);
    }

    #[test]
    fn test_groupby_transform() {
        let df = DataFrame::from_columns(vec![
            ("category", Series::new(vec!["A", "A", "B", "B"])),
            ("value", Series::new(vec![10.0, 20.0, 100.0, 200.0])),
        ])
        .unwrap();

        // Transform: demean within group
        let result = df
            .groupby(&["category"])
            .unwrap()
            .transform(|series, indices| {
                let vals: Vec<f64> = indices
                    .iter()
                    .filter_map(|&i| series.iloc(i).ok()?.as_float())
                    .collect();
                let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                indices
                    .iter()
                    .map(|&i| {
                        series
                            .iloc(i)
                            .ok()?
                            .as_float()
                            .map(|v| Value::Float(v - mean))
                    })
                    .collect()
            })
            .unwrap();

        assert_eq!(result.nrows(), 4);
    }

    #[test]
    fn test_groupby_filter() {
        let df = DataFrame::from_columns(vec![
            ("category", Series::new(vec!["A", "A", "B", "B"])),
            ("value", Series::new(vec![10.0, 20.0, 100.0, 200.0])),
        ])
        .unwrap();

        // Filter: keep groups with mean > 50
        let result = df
            .groupby(&["category"])
            .unwrap()
            .filter_groups(|df, indices| {
                let vals: Vec<f64> = indices
                    .iter()
                    .filter_map(|&i| df.get("value").ok()?.iloc(i).ok()?.as_float())
                    .collect();
                vals.iter().sum::<f64>() / vals.len() as f64 > 50.0
            })
            .unwrap();

        assert_eq!(result.nrows(), 2); // Only group B
    }

    #[test]
    fn test_groupby_min() {
        let df = create_test_df();
        let result = df.groupby(&["category"]).unwrap().min().unwrap();
        assert_eq!(result.nrows(), 2);
        // A: min(10, 30, 50) = 10, B: min(20, 40) = 20
    }

    #[test]
    fn test_groupby_max() {
        let df = create_test_df();
        let result = df.groupby(&["category"]).unwrap().max().unwrap();
        assert_eq!(result.nrows(), 2);
        // A: max(10, 30, 50) = 50, B: max(20, 40) = 40
    }

    #[test]
    fn test_groupby_first() {
        let df = create_test_df();
        let result = df.groupby(&["category"]).unwrap().first().unwrap();
        assert_eq!(result.nrows(), 2);
    }

    #[test]
    fn test_groupby_last() {
        let df = create_test_df();
        let result = df.groupby(&["category"]).unwrap().last().unwrap();
        assert_eq!(result.nrows(), 2);
    }

    #[test]
    fn test_groupby_groups() {
        let df = create_test_df();
        let gb = df.groupby(&["category"]).unwrap();
        let groups = gb.groups();
        assert_eq!(groups.len(), 2);
        // Should have keys for A and B
    }

    #[test]
    fn test_groupby_aggregate() {
        let df = create_test_df();
        let result = df
            .groupby(&["category"])
            .unwrap()
            .aggregate(|series, indices| {
                let sum: f64 = indices
                    .iter()
                    .filter_map(|&i| series.iloc(i).ok()?.as_float())
                    .sum();
                Value::Float(sum * 2.0) // Custom: double the sum
            })
            .unwrap();
        assert_eq!(result.nrows(), 2);
    }

    fn std_median_df() -> DataFrame {
        DataFrame::from_columns(vec![
            ("g", Series::new(vec!["a", "a", "a", "a", "b"])),
            (
                "v",
                Series::new(vec![
                    Value::Int(1),
                    Value::Null,
                    Value::Int(2),
                    Value::Int(3),
                    Value::Int(7),
                ]),
            ),
        ])
        .unwrap()
    }

    #[test]
    fn agg_unknown_name_is_error() {
        let df = create_test_df();
        let err = df
            .groupby(&["category"])
            .unwrap()
            .agg(&[("value", "foo")])
            .unwrap_err();
        assert!(err.to_string().contains("foo"));
    }

    #[test]
    fn agg_std_and_median() {
        let df = std_median_df();
        let std = df.groupby(&["g"]).unwrap().agg(&[("v", "std")]).unwrap();
        assert_eq!(
            std.get("g").unwrap().values(),
            &[Value::String("a".into()), Value::String("b".into())]
        );
        assert_eq!(
            std.get("v").unwrap().values(),
            &[Value::Float(1.0), Value::Null]
        );

        let median = df.groupby(&["g"]).unwrap().agg(&[("v", "median")]).unwrap();
        assert_eq!(
            median.get("v").unwrap().values(),
            &[Value::Float(2.0), Value::Float(7.0)]
        );
    }

    #[test]
    fn agg_mean_skips_nulls() {
        let df = std_median_df();
        let mean = df.groupby(&["g"]).unwrap().agg(&[("v", "mean")]).unwrap();
        assert_eq!(
            mean.get("v").unwrap().values(),
            &[Value::Float(2.0), Value::Float(7.0)]
        );
    }

    #[test]
    fn groupby_drops_null_keys() {
        let df = DataFrame::from_columns(vec![
            (
                "k",
                Series::new(vec![
                    Value::String("a".into()),
                    Value::Null,
                    Value::String("a".into()),
                ]),
            ),
            ("v", Series::new(vec![1.0, 2.0, 3.0])),
        ])
        .unwrap();
        let gb = df.groupby(&["k"]).unwrap();
        assert_eq!(gb.ngroups(), 1);
        let sums = gb.sum().unwrap();
        assert_eq!(sums.nrows(), 1);
        assert_eq!(
            sums.get("k").unwrap().values(),
            &[Value::String("a".into())]
        );
        assert_eq!(sums.get("v").unwrap().values(), &[Value::Float(4.0)]);
    }

    #[test]
    fn test_groupby_agg() {
        let df = create_test_df();
        let result = df
            .groupby(&["category"])
            .unwrap()
            .agg(&[("value", "sum")])
            .unwrap();
        assert_eq!(result.nrows(), 2);
    }

    #[test]
    fn test_groupby_agg_multiple() {
        let df = DataFrame::from_columns(vec![
            ("category", Series::new(vec!["A", "A", "B", "B"])),
            ("x", Series::new(vec![1.0, 2.0, 3.0, 4.0])),
            ("y", Series::new(vec![10.0, 20.0, 30.0, 40.0])),
        ])
        .unwrap();
        let result = df
            .groupby(&["category"])
            .unwrap()
            .agg(&[("x", "mean"), ("y", "sum")])
            .unwrap();
        assert_eq!(result.nrows(), 2);
    }

    #[test]
    fn agg_output_columns_follow_the_input_order() {
        let df = DataFrame::from_columns(vec![
            ("k", Series::new(vec!["A", "A"])),
            ("a", Series::new(vec![1.0, 2.0])),
            ("b", Series::new(vec![3.0, 4.0])),
            ("c", Series::new(vec![5.0, 6.0])),
            ("d", Series::new(vec![7.0, 8.0])),
        ])
        .unwrap();
        let gb = df.groupby(&["k"]).unwrap();
        let out = gb
            .agg(&[("d", "sum"), ("b", "max"), ("c", "min"), ("a", "mean")])
            .unwrap();
        assert_eq!(out.columns(), vec!["k", "d", "b", "c", "a"]);
        let out = gb
            .agg(&[("a", "sum"), ("c", "max"), ("d", "min"), ("b", "mean")])
            .unwrap();
        assert_eq!(out.columns(), vec!["k", "a", "c", "d", "b"]);
    }

    #[test]
    fn agg_sum_of_an_all_null_group_is_positive_zero() {
        let df = DataFrame::from_columns(vec![
            ("k", Series::new(vec!["A", "B"])),
            ("v", Series::new(vec![Value::Null, Value::Float(1.0)])),
        ])
        .unwrap();
        let out = df.groupby(&["k"]).unwrap().agg(&[("v", "sum")]).unwrap();
        let sum = out.get("v").unwrap().values()[0].as_float().unwrap();
        assert!(sum == 0.0 && sum.is_sign_positive(), "{sum:?}");
    }

    #[test]
    fn transform_keeps_the_index_of_the_source_frame() {
        use crate::frame::index::Index;
        let mut df = DataFrame::from_columns(vec![
            ("k", Series::new(vec!["a", "a", "b"])),
            ("v", Series::new(vec![1.0, 2.0, 3.0])),
        ])
        .unwrap();
        df.set_index(Index::string(vec!["x".into(), "y".into(), "z".into()]))
            .unwrap();
        let t = df
            .groupby(&["k"])
            .unwrap()
            .transform(|s, ix| ix.iter().map(|&i| s.iloc(i).ok().cloned()).collect())
            .unwrap();
        assert_eq!(t.index().to_values(), df.index().to_values());
        for name in t.columns() {
            assert_eq!(
                t.get(name).unwrap().index().to_values(),
                df.index().to_values()
            );
        }
        assert_eq!(
            t.get("v").unwrap().loc(&Value::from("z")).unwrap(),
            &Value::Float(3.0)
        );
    }
}
