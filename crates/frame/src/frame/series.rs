//! Series - one-dimensional labeled array.

use std::sync::OnceLock;

use super::column::Column;
use super::error::{FrameError, Result};
use super::index::Index;
use super::value::{
    add_values, between, cmp_nulls_last, mean_f64, median_f64, min_value, sort_f64, sub_values,
    var_f64, Value,
};

mod null_ops;
mod window_ops;

/// A one-dimensional labeled array.
#[derive(Debug, Clone)]
pub struct Series {
    /// Series name.
    name: Option<String>,
    /// Typed data with a null mask.
    column: Column,
    /// Cell values of `column`, built on the first call of `values()`.
    values: OnceLock<Vec<Value>>,
    /// Row index.
    index: Index,
}

/// Mark the copies in `keys`. `keep` is as for [`Series::duplicated`].
pub(crate) fn mark_duplicates<K: Eq + std::hash::Hash>(
    keys: &[K],
    keep: &str,
) -> Result<Vec<bool>> {
    let (mark_earlier, mark_later) = match keep {
        "first" => (false, true),
        "last" => (true, false),
        "none" | "all" => (true, true),
        _ => {
            return Err(FrameError::InvalidOperation(format!(
                "keep must be \"first\", \"last\" or \"none\", not {keep:?}"
            )))
        }
    };
    let mut marks = vec![false; keys.len()];
    let mut seen = std::collections::HashMap::new();
    for (i, key) in keys.iter().enumerate() {
        if let Some(earlier) = seen.insert(key, i) {
            marks[earlier] |= mark_earlier;
            marks[i] = mark_later;
        }
    }
    Ok(marks)
}

impl Series {
    /// Build a Series from its parts. All constructors go through here.
    pub(crate) fn from_parts(name: Option<String>, data: Vec<Value>, index: Index) -> Series {
        Series {
            name,
            column: Column::from_values(&data),
            values: OnceLock::new(),
            index,
        }
    }

    /// A series of `data`, one value for each row of this one, with its name and its labels.
    pub(crate) fn with_same_labels(&self, data: Vec<Value>) -> Series {
        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Create a new Series from values.
    ///
    /// The index is the range `0..len`. The series has no name.
    ///
    /// # Examples
    ///
    /// ```
    /// use frame::Series;
    ///
    /// let s = Series::new(vec![1, 2, 3]);
    /// assert_eq!(s.len(), 3);
    /// assert_eq!(s.sum().unwrap(), 6.0);
    /// assert_eq!(s.name(), None);
    /// ```
    pub fn new<V: Into<Value>>(data: Vec<V>) -> Self {
        let data: Vec<Value> = data.into_iter().map(|v| v.into()).collect();
        let len = data.len();
        Self::from_parts(None, data, Index::Range(len))
    }

    /// Create a Series with a name.
    ///
    /// # Examples
    ///
    /// ```
    /// use frame::Series;
    ///
    /// let s = Series::with_name(vec![1.5, 2.5], "price");
    /// assert_eq!(s.name(), Some("price"));
    /// assert_eq!(s.mean().unwrap(), 2.0);
    /// ```
    pub fn with_name<V: Into<Value>>(data: Vec<V>, name: impl Into<String>) -> Self {
        let mut series = Self::new(data);
        series.name = Some(name.into());
        series
    }

    /// Create a Series with a custom index.
    pub fn with_index<V: Into<Value>>(data: Vec<V>, index: Index) -> Result<Self> {
        let data: Vec<Value> = data.into_iter().map(|v| v.into()).collect();
        if data.len() != index.len() {
            return Err(FrameError::ShapeMismatch {
                expected: index.len(),
                actual: data.len(),
            });
        }
        Ok(Self::from_parts(None, data, index))
    }

    /// Get the typed column that stores the data.
    pub fn column(&self) -> &Column {
        &self.column
    }

    /// Get the series name.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Set the series name.
    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = Some(name.into());
    }

    /// Get the length of the series.
    pub fn len(&self) -> usize {
        self.column.len()
    }

    /// Check if the series is empty.
    pub fn is_empty(&self) -> bool {
        self.column.is_empty()
    }

    /// Replace the index. The caller checks that the length matches.
    pub(crate) fn replace_index(&mut self, index: Index) {
        self.index = index;
    }

    /// Get the index.
    pub fn index(&self) -> &Index {
        &self.index
    }

    /// Get value by positional index (iloc).
    pub fn iloc(&self, pos: usize) -> Result<&Value> {
        self.values().get(pos).ok_or(FrameError::IndexOutOfBounds {
            index: pos,
            length: self.len(),
        })
    }

    /// Get value by label (loc).
    ///
    /// # Errors
    ///
    /// Returns an error if no value or more than one value has the label.
    pub fn loc(&self, label: &Value) -> Result<&Value> {
        let pos = self.index.get_loc(label)?;
        Ok(&self.values()[pos])
    }

    /// Get multiple values by positions (iloc).
    pub fn iloc_many(&self, positions: &[usize]) -> Result<Series> {
        let data: Result<Vec<_>> = positions.iter().map(|&p| self.iloc(p).cloned()).collect();
        let new_index = self.index.slice(positions)?;
        Ok(Series::from_parts(self.name.clone(), data?, new_index))
    }

    /// Get the underlying data as a slice.
    pub fn values(&self) -> &[Value] {
        self.values
            .get_or_init(|| self.column.to_values())
            .as_slice()
    }

    /// Convert to Vec of f64 (for numeric operations).
    pub fn to_f64(&self) -> Result<Vec<f64>> {
        self.values()
            .iter()
            .map(|v| {
                v.as_float()
                    .ok_or_else(|| FrameError::TypeMismatch("cannot convert to f64".into()))
            })
            .collect()
    }

    /// Convert the non-null values to Vec of f64. Nulls are skipped.
    pub(crate) fn non_null_f64(&self) -> Result<Vec<f64>> {
        self.values()
            .iter()
            .filter(|v| !v.is_null())
            .map(|v| {
                v.as_float()
                    .ok_or_else(|| FrameError::TypeMismatch("cannot convert to f64".into()))
            })
            .collect()
    }

    /// Convert to Vec of i64 (for integer operations).
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::TypeMismatch`] for a null, for text, and for a float that is NaN,
    /// infinite or outside the `i64` range.
    pub fn to_i64(&self) -> Result<Vec<i64>> {
        self.values()
            .iter()
            .map(|v| {
                v.as_int()
                    .ok_or_else(|| FrameError::TypeMismatch("cannot convert to i64".into()))
            })
            .collect()
    }

    /// Sum of numeric values.
    ///
    /// # Examples
    ///
    /// ```
    /// use frame::Series;
    ///
    /// assert_eq!(Series::new(vec![1.5, 2.5]).sum().unwrap(), 4.0);
    /// ```
    pub fn sum(&self) -> Result<f64> {
        Ok(crate::frame::value::sum_f64(&self.non_null_f64()?))
    }

    /// Mean of numeric values.
    pub fn mean(&self) -> Result<f64> {
        let vals = self.non_null_f64()?;
        if vals.is_empty() {
            return Err(FrameError::InvalidOperation("mean of empty series".into()));
        }
        Ok(mean_f64(&vals))
    }

    /// Minimum value. A float NaN in the data gives NaN, as for the mean.
    pub fn min(&self) -> Result<Value> {
        min_value(self.values().iter())
            .cloned()
            .ok_or_else(|| FrameError::InvalidOperation("min of empty series".into()))
    }

    /// Maximum value. A float NaN in the data gives NaN, as for the mean.
    pub fn max(&self) -> Result<Value> {
        self.values()
            .iter()
            .filter(|v| !v.is_null())
            .max()
            .cloned()
            .ok_or_else(|| FrameError::InvalidOperation("max of empty series".into()))
    }

    /// Count non-null values.
    pub fn count(&self) -> usize {
        self.values().iter().filter(|v| !v.is_null()).count()
    }

    /// Filter by boolean mask.
    pub fn filter(&self, mask: &[bool]) -> Result<Series> {
        if mask.len() != self.len() {
            return Err(FrameError::ShapeMismatch {
                expected: self.len(),
                actual: mask.len(),
            });
        }

        let positions: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| if b { Some(i) } else { None })
            .collect();

        self.iloc_many(&positions)
    }

    /// Apply a function to each value.
    pub fn map<F>(&self, f: F) -> Series
    where
        F: Fn(&Value) -> Value,
    {
        Series::from_parts(
            self.name.clone(),
            self.values().iter().map(f).collect(),
            self.index.clone(),
        )
    }

    /// Reset index to range.
    pub fn reset_index(&mut self) {
        self.index = Index::Range(self.len());
    }

    /// Sort values. A float NaN is after the other values in both directions, and a Null is last.
    pub fn sort(&self, ascending: bool) -> Series {
        let mut indexed: Vec<(usize, &Value)> = self.values().iter().enumerate().collect();
        indexed.sort_by(|a, b| cmp_nulls_last(a.1, b.1, ascending));

        let positions: Vec<usize> = indexed.iter().map(|(i, _)| *i).collect();
        // This unwrap is safe because positions come from valid indices
        self.iloc_many(&positions).unwrap()
    }

    /// Get unique values.
    pub fn unique(&self) -> Vec<Value> {
        let mut seen = std::collections::HashSet::new();
        self.values()
            .iter()
            .filter(|v| seen.insert((*v).clone()))
            .cloned()
            .collect()
    }

    /// Count occurrences of each value. A Null is a key too; pandas leaves it out.
    pub fn value_counts(&self) -> std::collections::HashMap<Value, usize> {
        let mut counts = std::collections::HashMap::new();
        for v in self.values() {
            *counts.entry(v.clone()).or_insert(0) += 1;
        }
        counts
    }

    // === Selection ===

    /// The rows at `positions`. A position that is not below the length
    /// selects no row, so the call cannot fail.
    pub(crate) fn pick(&self, positions: &[usize]) -> Series {
        let valid: Vec<usize> = positions
            .iter()
            .copied()
            .filter(|&p| p < self.len())
            .collect();
        let values = self.values();
        Series::from_parts(
            self.name.clone(),
            valid.iter().map(|&p| values[p].clone()).collect(),
            self.index.take(&valid),
        )
    }

    /// The rows where `mask` is true. The mask has the length of this series.
    pub(crate) fn pick_mask(&self, mask: &[bool]) -> Series {
        let positions: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| b.then_some(i))
            .collect();
        self.pick(&positions)
    }

    /// Get the n largest values. A Null is never in the result, so it can be shorter than `n`.
    /// A float NaN comes after the other values.
    pub fn nlargest(&self, n: usize) -> Series {
        let sorted = self.dropna().sort(false);
        let positions: Vec<usize> = (0..n.min(sorted.len())).collect();
        sorted.pick(&positions)
    }

    /// Get the n smallest values. A Null is never in the result, so it can be shorter than `n`.
    /// A float NaN comes after the other values.
    pub fn nsmallest(&self, n: usize) -> Series {
        let sorted = self.dropna().sort(true);
        let positions: Vec<usize> = (0..n.min(sorted.len())).collect();
        sorted.pick(&positions)
    }

    /// Clip values to a range. When `lower` is above `upper`, the two change places, as in pandas.
    /// A NaN is no limit. A bool stays as it is.
    pub fn clip(&self, lower: f64, upper: f64) -> Series {
        let (lower, upper) = if lower > upper {
            (upper, lower)
        } else {
            (lower, upper)
        };
        let data: Vec<Value> = self
            .values()
            .iter()
            .map(|v| {
                if let Some(val) = v.as_float().filter(|_| !matches!(v, Value::Bool(_))) {
                    if val < lower {
                        Value::Float(lower)
                    } else if val > upper {
                        Value::Float(upper)
                    } else {
                        Value::Float(val)
                    }
                } else {
                    v.clone()
                }
            })
            .collect();

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Standard deviation.
    pub fn std(&self) -> Result<f64> {
        let vals = self.non_null_f64()?;
        if vals.len() <= 1 {
            return Err(FrameError::InvalidOperation(
                "std requires at least 2 values".into(),
            ));
        }
        Ok(var_f64(&vals).sqrt())
    }

    /// Variance.
    pub fn var(&self) -> Result<f64> {
        let vals = self.non_null_f64()?;
        if vals.len() <= 1 {
            return Err(FrameError::InvalidOperation(
                "var requires at least 2 values".into(),
            ));
        }
        Ok(var_f64(&vals))
    }

    /// Median value. A float NaN in the data gives NaN, as for the mean.
    pub fn median(&self) -> Result<f64> {
        let vals = self.non_null_f64()?;
        if vals.is_empty() {
            return Err(FrameError::InvalidOperation(
                "median of empty series".into(),
            ));
        }
        Ok(median_f64(vals))
    }

    // === Advanced operations ===

    /// Rank values, 1-based, ascending. Tied values get the average of their ranks (pandas `method='average'`).
    /// A null gets no rank (it stays null, as pandas gives NaN), and the other values are ranked among themselves.
    pub fn rank(&self) -> Series {
        let n = self.len();
        let mut indexed: Vec<(usize, &Value)> = self
            .values()
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_null())
            .collect();
        indexed.sort_by(|a, b| a.1.cmp(b.1));

        let m = indexed.len();
        let mut ranks = vec![Value::Null; n];
        let mut start = 0;
        while start < m {
            let mut end = start + 1;
            while end < m && indexed[end].1 == indexed[start].1 {
                end += 1;
            }
            // The 1-based positions start+1 ..= end form one tie group; they share their average.
            let rank = ((start + 1) + end) as f64 / 2.0;
            for (original_idx, _) in &indexed[start..end] {
                ranks[*original_idx] = Value::Float(rank);
            }
            start = end;
        }

        Series::from_parts(self.name.clone(), ranks, self.index.clone())
    }

    /// Check if values are duplicated.
    ///
    /// `keep` is `"first"` (mark each copy after the first one), `"last"` (mark each copy
    /// before the last one) or `"none"` (mark every copy; `"all"` is the same).
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::InvalidOperation`] for another value of `keep`.
    pub fn duplicated(&self, keep: &str) -> Result<Vec<bool>> {
        mark_duplicates(self.values(), keep)
    }

    /// Drop duplicate values. `keep` is as for [`duplicated`](Self::duplicated).
    ///
    /// # Errors
    ///
    /// As [`duplicated`](Self::duplicated).
    pub fn drop_duplicates(&self, keep: &str) -> Result<Series> {
        let mask: Vec<bool> = self.duplicated(keep)?.iter().map(|&d| !d).collect();
        Ok(self.pick_mask(&mask))
    }

    /// Check if values are in a set.
    pub fn isin(&self, values: &[Value]) -> Vec<bool> {
        let set: std::collections::HashSet<_> = values.iter().collect();
        self.values().iter().map(|v| set.contains(v)).collect()
    }

    /// Check if values are between lower and upper (inclusive).
    pub fn between(&self, lower: f64, upper: f64) -> Vec<bool> {
        self.values()
            .iter()
            .map(|v| match v {
                // An `f64` cannot hold each integer above 2^53, so compare the exact value.
                Value::Int(_) if !lower.is_nan() && !upper.is_nan() => {
                    *v >= Value::Float(lower) && *v <= Value::Float(upper)
                }
                _ => v.as_float().is_some_and(|f| f >= lower && f <= upper),
            })
            .collect()
    }

    /// Replace values.
    pub fn replace(&self, to_replace: &Value, value: &Value) -> Series {
        let data: Vec<Value> = self
            .values()
            .iter()
            .map(|v| {
                if v == to_replace {
                    value.clone()
                } else {
                    v.clone()
                }
            })
            .collect();

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Replace multiple values.
    pub fn replace_map(&self, mapping: &std::collections::HashMap<Value, Value>) -> Series {
        let data: Vec<Value> = self
            .values()
            .iter()
            .map(|v| mapping.get(v).cloned().unwrap_or_else(|| v.clone()))
            .collect();

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Convert to dict (index -> value).
    pub fn to_dict(&self) -> std::collections::HashMap<Value, Value> {
        let mut result = std::collections::HashMap::new();
        for (i, v) in self.values().iter().enumerate() {
            let key = self.index.get_label(i).unwrap_or(Value::Int(i as i64));
            result.insert(key, v.clone());
        }
        result
    }

    /// Quantile (q between 0 and 1). A float NaN in the data gives NaN, as for the mean.
    pub fn quantile(&self, q: f64) -> Result<f64> {
        if !(0.0..=1.0).contains(&q) {
            return Err(FrameError::InvalidOperation(
                "q must be between 0 and 1".into(),
            ));
        }

        let mut vals = self.non_null_f64()?;
        if vals.is_empty() {
            return Err(FrameError::InvalidOperation(
                "quantile of empty series".into(),
            ));
        }

        if !sort_f64(&mut vals) {
            return Ok(f64::NAN);
        }
        let idx = q * (vals.len() - 1) as f64;
        let lower = idx.floor() as usize;
        let upper = idx.ceil() as usize;

        if lower == upper {
            Ok(vals[lower])
        } else {
            Ok(between(vals[lower], vals[upper], idx - lower as f64))
        }
    }

    /// Correlation with another series.
    ///
    /// The result is 0 when the values of one series are all equal. pandas gives NaN there.
    /// The rows are paired by position. The row labels have no effect.
    pub fn corr(&self, other: &Series) -> Result<f64> {
        if self.len() != other.len() {
            return Err(FrameError::ShapeMismatch {
                expected: self.len(),
                actual: other.len(),
            });
        }

        // Pairwise complete observations: a row counts when both values are present,
        // as in pandas. A value that is not a number is an error.
        let mut x = Vec::with_capacity(self.len());
        let mut y = Vec::with_capacity(self.len());
        for (a, b) in self.values().iter().zip(other.values()) {
            if a.is_null() || b.is_null() {
                continue;
            }
            x.push(
                a.as_float()
                    .ok_or_else(|| FrameError::TypeMismatch("cannot convert to f64".into()))?,
            );
            y.push(
                b.as_float()
                    .ok_or_else(|| FrameError::TypeMismatch("cannot convert to f64".into()))?,
            );
        }
        let n = x.len() as f64;

        if n < 2.0 {
            return Err(FrameError::InvalidOperation(
                "need at least 2 values".into(),
            ));
        }

        // Equal values have no variance, also when their mean has a rounding error.
        let constant = |v: &[f64]| v.iter().all(|e| *e == v[0]);
        if constant(&x) || constant(&y) {
            return Ok(0.0);
        }

        let mean_x = mean_f64(&x);
        let mean_y = mean_f64(&y);

        // Divide the deviations by the largest one. The squares then neither overflow nor
        // become 0, and the correlation does not change.
        let largest = |v: &[f64], mean: f64| v.iter().fold(0.0_f64, |m, e| m.max((e - mean).abs()));
        let scale_x = largest(&x, mean_x);
        let scale_y = largest(&y, mean_y);

        let mut cov = 0.0;
        let mut var_x = 0.0;
        let mut var_y = 0.0;

        for (&xi, &yi) in x.iter().zip(y.iter()) {
            let dx = (xi - mean_x) / scale_x;
            let dy = (yi - mean_y) / scale_y;
            cov += dx * dy;
            var_x += dx * dx;
            var_y += dy * dy;
        }

        // A rounding error must not give a value outside [-1, 1], as in pandas.
        Ok((cov / (var_x.sqrt() * var_y.sqrt())).clamp(-1.0, 1.0))
    }

    // === Type conversion ===

    /// Convert series to a specific type.
    ///
    /// `dtype` is `"int"` (or `"i64"`, `"int64"`), `"float"` (or `"f64"`, `"float64"`),
    /// `"str"` (or `"string"`) or `"bool"`. A Null stays Null. A value that has no equal in
    /// the type, such as the text `"a"` as an int, becomes Null; [`to_i64`](Self::to_i64)
    /// and [`to_f64`](Self::to_f64) give an error for it.
    ///
    /// The text `true` and `1` is true as a bool, and `false` and `0` is false, in any case. Other
    /// text becomes Null. pandas gives true for each text that is not empty.
    ///
    /// A Float NaN becomes Null in each type except `"float"`. The text `NaN` (any case, any sign)
    /// becomes Null in each type except `"str"`, where it stays text.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::InvalidOperation`] for another type name.
    pub fn astype(&self, dtype: &str) -> Result<Series> {
        let data: Vec<Value> = match dtype {
            "int" | "i64" | "int64" => self
                .values()
                .iter()
                .map(|v| match v {
                    Value::String(s) => s
                        .trim()
                        .parse::<i64>()
                        .map(Value::Int)
                        .unwrap_or(Value::Null),
                    // NaN, inf and a float outside the i64 range are missing, not 0 or i64::MAX.
                    _ => v.as_int().map(Value::Int).unwrap_or(Value::Null),
                })
                .collect(),
            "float" | "f64" | "float64" => self
                .values()
                .iter()
                .map(|v| match v {
                    Value::String(s) => match s.trim().parse::<f64>() {
                        Ok(f) if !f.is_nan() => Value::Float(f),
                        _ => Value::Null,
                    },
                    _ => v.as_float().map(Value::Float).unwrap_or(Value::Null),
                })
                .collect(),
            "str" | "string" => self
                .values()
                .iter()
                .map(|v| match v {
                    Value::Null => Value::Null,
                    Value::Float(f) if f.is_nan() => Value::Null,
                    _ => Value::String(v.to_string()),
                })
                .collect(),
            "bool" => self
                .values()
                .iter()
                .map(|v| match v {
                    Value::Float(f) if f.is_nan() => Value::Null,
                    Value::Float(f) => Value::Bool(*f != 0.0),
                    Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                        "true" | "1" => Value::Bool(true),
                        "false" | "0" => Value::Bool(false),
                        _ => Value::Null,
                    },
                    _ => v.as_bool().map(Value::Bool).unwrap_or(Value::Null),
                })
                .collect(),
            _ => {
                return Err(FrameError::InvalidOperation(format!(
                    "unknown dtype {dtype:?}"
                )))
            }
        };

        Ok(Series::from_parts(
            self.name.clone(),
            data,
            self.index.clone(),
        ))
    }

    /// Conditional replacement: where condition is false, replace with other.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::ShapeMismatch`] when `cond` and the series have a different length.
    pub fn where_cond(&self, cond: &[bool], other: &Value) -> Result<Series> {
        self.select_by(cond, |c| c, other)
    }

    /// Mask: where condition is true, replace with other.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::ShapeMismatch`] when `cond` and the series have a different length.
    pub fn mask(&self, cond: &[bool], other: &Value) -> Result<Series> {
        self.select_by(cond, |c| !c, other)
    }

    /// Keep a value where `keep(cond)` is true. Put `other` in the other places.
    fn select_by(&self, cond: &[bool], keep: fn(bool) -> bool, other: &Value) -> Result<Series> {
        if cond.len() != self.len() {
            return Err(FrameError::ShapeMismatch {
                expected: self.len(),
                actual: cond.len(),
            });
        }
        let data: Vec<Value> = self
            .values()
            .iter()
            .zip(cond.iter())
            .map(|(v, &c)| if keep(c) { v.clone() } else { other.clone() })
            .collect();

        Ok(Series::from_parts(
            self.name.clone(),
            data,
            self.index.clone(),
        ))
    }

    /// Absolute value.
    pub fn abs(&self) -> Series {
        let data: Vec<Value> = self
            .values()
            .iter()
            .map(|v| match v {
                // i64::MIN has no i64 absolute value: the result is a float.
                Value::Int(i) => i
                    .checked_abs()
                    .map(Value::Int)
                    .unwrap_or(Value::Float((*i as f64).abs())),
                Value::Float(f) => Value::Float(f.abs()),
                _ => v.clone(),
            })
            .collect();

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Round values. A bool stays as it is.
    pub fn round(&self, decimals: i32) -> Series {
        // Scale with a positive power of 10, which is exact up to 10^22.
        let factor = 10f64.powi(decimals.saturating_abs());
        let rounded = |f: f64| {
            let r = if decimals < 0 {
                (f / factor).round() * factor
            } else {
                (f * factor).round() / factor
            };
            // The scaled value overflows only when `f` has no digit at that position,
            // or when the unit is larger than each f64.
            if r.is_finite() || !f.is_finite() {
                r
            } else if decimals < 0 {
                0.0
            } else {
                f
            }
        };
        let data: Vec<Value> = self
            .values()
            .iter()
            .map(
                |v| match v.as_float().filter(|_| !matches!(v, Value::Bool(_))) {
                    Some(f) => Value::Float(rounded(f)),
                    None => v.clone(),
                },
            )
            .collect();

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }
}

// Arithmetic operations for numeric Series
/// `a + b` row by row, by position. The row labels of `b` have no effect, and the result
/// has the labels of `a`. A row where one value is not a number is Null.
impl std::ops::Add for &Series {
    type Output = Result<Series>;

    fn add(self, other: &Series) -> Self::Output {
        if self.len() != other.len() {
            return Err(FrameError::ShapeMismatch {
                expected: self.len(),
                actual: other.len(),
            });
        }

        let data: Vec<Value> = self
            .values()
            .iter()
            .zip(other.values().iter())
            .map(|(a, b)| add_values(a, b).map_or(Value::Null, Value::Float))
            .collect();

        Ok(Series::from_parts(
            self.name.clone(),
            data,
            self.index.clone(),
        ))
    }
}

/// `a - b` row by row, by position. The row labels of `b` have no effect, and the result
/// has the labels of `a`. A row where one value is not a number is Null.
impl std::ops::Sub for &Series {
    type Output = Result<Series>;

    fn sub(self, other: &Series) -> Self::Output {
        if self.len() != other.len() {
            return Err(FrameError::ShapeMismatch {
                expected: self.len(),
                actual: other.len(),
            });
        }

        let data: Vec<Value> = self
            .values()
            .iter()
            .zip(other.values().iter())
            .map(|(a, b)| sub_values(a, b).map_or(Value::Null, Value::Float))
            .collect();

        Ok(Series::from_parts(
            self.name.clone(),
            data,
            self.index.clone(),
        ))
    }
}

/// `a * b` row by row, by position. The row labels of `b` have no effect, and the result
/// has the labels of `a`. A row where one value is not a number is Null.
impl std::ops::Mul for &Series {
    type Output = Result<Series>;

    fn mul(self, other: &Series) -> Self::Output {
        if self.len() != other.len() {
            return Err(FrameError::ShapeMismatch {
                expected: self.len(),
                actual: other.len(),
            });
        }

        let data: Vec<Value> = self
            .values()
            .iter()
            .zip(other.values().iter())
            .map(|(a, b)| match (a.as_float(), b.as_float()) {
                (Some(x), Some(y)) => Value::Float(x * y),
                _ => Value::Null,
            })
            .collect();

        Ok(Series::from_parts(
            self.name.clone(),
            data,
            self.index.clone(),
        ))
    }
}

/// `a / b` row by row, by position. The row labels of `b` have no effect, and the result
/// has the labels of `a`. A row where one value is not a number is Null.
/// A division by zero gives Null. pandas gives an infinity or NaN.
impl std::ops::Div for &Series {
    type Output = Result<Series>;

    fn div(self, other: &Series) -> Self::Output {
        if self.len() != other.len() {
            return Err(FrameError::ShapeMismatch {
                expected: self.len(),
                actual: other.len(),
            });
        }

        let data: Vec<Value> = self
            .values()
            .iter()
            .zip(other.values().iter())
            .map(|(a, b)| match (a.as_float(), b.as_float()) {
                (Some(x), Some(y)) if y != 0.0 => Value::Float(x / y),
                _ => Value::Null,
            })
            .collect();

        Ok(Series::from_parts(
            self.name.clone(),
            data,
            self.index.clone(),
        ))
    }
}

#[cfg(test)]
mod tests;
