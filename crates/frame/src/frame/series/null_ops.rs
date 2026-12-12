//! Null handling for Series (pandas-style).

use super::super::error::{FrameError, Result};
use super::super::value::Value;
use super::Series;

impl Series {
    // === Null handling (pandas-style) ===

    /// Return a boolean mask indicating which values are null.
    ///
    /// # Example
    /// ```
    /// use frame::frame::{Series, Value};
    ///
    /// let s = Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]);
    /// assert_eq!(s.isna(), vec![false, true, false]);
    /// ```
    pub fn isna(&self) -> Vec<bool> {
        self.values().iter().map(|v| v.is_null()).collect()
    }

    /// Return a boolean mask indicating which values are not null.
    pub fn notna(&self) -> Vec<bool> {
        self.values().iter().map(|v| !v.is_null()).collect()
    }

    /// Fill null values with the given value.
    ///
    /// # Example
    /// ```
    /// use frame::frame::{Series, Value};
    ///
    /// let s = Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]);
    /// let filled = s.fillna(Value::Int(0));
    /// assert_eq!(filled.iloc(1).unwrap(), &Value::Int(0));
    /// ```
    pub fn fillna(&self, value: Value) -> Series {
        let data: Vec<Value> = self
            .values()
            .iter()
            .map(|v| {
                if v.is_null() {
                    value.clone()
                } else {
                    v.clone()
                }
            })
            .collect();

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Fill null values using forward fill (propagate last valid value).
    pub fn ffill(&self) -> Series {
        let mut data = Vec::with_capacity(self.values().len());
        let mut last_valid: Option<Value> = None;

        for v in self.values() {
            if v.is_null() {
                data.push(last_valid.clone().unwrap_or(Value::Null));
            } else {
                last_valid = Some(v.clone());
                data.push(v.clone());
            }
        }

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Fill null values using backward fill (propagate next valid value).
    pub fn bfill(&self) -> Series {
        let mut data = vec![Value::Null; self.values().len()];
        let mut next_valid: Option<Value> = None;

        for (i, v) in self.values().iter().enumerate().rev() {
            if v.is_null() {
                data[i] = next_valid.clone().unwrap_or(Value::Null);
            } else {
                next_valid = Some(v.clone());
                data[i] = v.clone();
            }
        }

        Series::from_parts(self.name.clone(), data, self.index.clone())
    }

    /// Drop null values, returning a new Series.
    ///
    /// # Example
    /// ```
    /// use frame::frame::{Series, Value};
    ///
    /// let s = Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]);
    /// let clean = s.dropna();
    /// assert_eq!(clean.len(), 2);
    /// ```
    pub fn dropna(&self) -> Series {
        let mask = self.notna();
        self.pick_mask(&mask)
    }

    /// Interpolate missing values using linear interpolation.
    ///
    /// # Example
    /// ```
    /// use frame::frame::{Series, Value};
    ///
    /// let s = Series::new(vec![Value::Float(1.0), Value::Null, Value::Float(3.0)]);
    /// let filled = s.interpolate();
    /// assert_eq!(filled.iloc(1).unwrap(), &Value::Float(2.0));
    /// ```
    pub fn interpolate(&self) -> Series {
        self.interpolate_linear()
    }

    /// Interpolate missing values using the specified method.
    ///
    /// Methods:
    /// - "linear": Linear interpolation between valid values
    /// - "ffill": Forward fill (same as ffill())
    /// - "bfill": Backward fill (same as bfill())
    /// - "nearest": Use nearest valid value
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::InvalidOperation`] for another method name.
    pub fn interpolate_method(&self, method: &str) -> Result<Series> {
        match method {
            "linear" => Ok(self.interpolate_linear()),
            "ffill" => Ok(self.ffill()),
            "bfill" => Ok(self.bfill()),
            "nearest" => Ok(self.interpolate_nearest()),
            _ => Err(FrameError::InvalidOperation(format!(
                "unknown interpolation method {method:?}"
            ))),
        }
    }

    /// Linear interpolation.
    ///
    /// Only interpolates Null values. Non-null values (including non-numeric) are preserved.
    fn interpolate_linear(&self) -> Series {
        let n = self.values().len();
        let mut result = self.values().to_vec();

        // Find valid numeric indices and values (non-null and numeric)
        let valid: Vec<(usize, f64)> = self
            .values()
            .iter()
            .enumerate()
            .filter_map(|(i, v)| {
                if v.is_null() {
                    None
                } else {
                    v.as_float().map(|f| (i, f))
                }
            })
            .collect();

        if valid.is_empty() {
            // No valid point: nothing to interpolate from
            return Series::from_parts(self.name.clone(), result, self.index.clone());
        }

        // Only interpolate Null values, preserve non-null non-numeric values
        for (i, slot) in result.iter_mut().enumerate().take(n) {
            if slot.is_null() {
                // The valid points on both sides. `valid` is in index order and does not hold `i`.
                let after = valid.partition_point(|(idx, _)| *idx < i);
                let prev = valid[..after].last();
                let next = valid.get(after);

                match (prev, next) {
                    (Some(&(i0, v0)), Some(&(i1, v1))) => {
                        // Linear interpolation
                        let t = (i - i0) as f64 / (i1 - i0) as f64;
                        *slot = Value::Float(v0 + t * (v1 - v0));
                    }
                    (Some(&(_, v)), None) => {
                        // Extrapolate forward (use last value)
                        *slot = Value::Float(v);
                    }
                    (None, _) => {
                        // A leading null has no earlier value: it stays null, as in pandas
                        // (linear interpolation, limit_direction "forward").
                    }
                }
            }
            // Non-null values (including non-numeric) are preserved as-is
        }

        Series::from_parts(self.name.clone(), result, self.index.clone())
    }

    /// Nearest value interpolation.
    ///
    /// Only interpolates Null values. Non-null values (including non-numeric) are preserved.
    fn interpolate_nearest(&self) -> Series {
        let n = self.values().len();
        let mut result = self.values().to_vec();

        // Find valid numeric indices and values (non-null and numeric)
        let valid: Vec<(usize, f64)> = self
            .values()
            .iter()
            .enumerate()
            .filter_map(|(i, v)| {
                if v.is_null() {
                    None
                } else {
                    v.as_float().map(|f| (i, f))
                }
            })
            .collect();

        if valid.is_empty() {
            return Series::from_parts(self.name.clone(), result, self.index.clone());
        }

        // Only interpolate Null values between the first and the last valid point.
        // Leading and trailing nulls stay null, as in pandas.
        let first = valid[0].0;
        let last = valid[valid.len() - 1].0;
        for (i, slot) in result.iter_mut().enumerate().take(n) {
            if slot.is_null() && i > first && i < last {
                // `i` is between two valid points. At the same distance the earlier one wins.
                let after = valid.partition_point(|(idx, _)| *idx < i);
                let (before, earlier) = valid[after - 1];
                let (behind, later) = valid[after];
                let nearest = if i - before <= behind - i {
                    earlier
                } else {
                    later
                };
                *slot = Value::Float(nearest);
            }
            // Non-null values are preserved as-is
        }

        Series::from_parts(self.name.clone(), result, self.index.clone())
    }

    /// Count null values.
    pub fn null_count(&self) -> usize {
        self.values().iter().filter(|v| v.is_null()).count()
    }

    /// Check if any values are null.
    pub fn has_nulls(&self) -> bool {
        self.values().iter().any(|v| v.is_null())
    }

    /// Apply a function to each value.
    ///
    /// # Example
    /// ```
    /// use frame::frame::{Series, Value};
    ///
    /// let s = Series::new(vec![Value::Int(1), Value::Int(2), Value::Int(3)]);
    /// let doubled = s.apply(|v| Value::Float(v.as_float().unwrap_or(0.0) * 2.0));
    /// assert_eq!(doubled.iloc(2).unwrap(), &Value::Float(6.0));
    /// ```
    pub fn apply<F>(&self, f: F) -> Series
    where
        F: Fn(&Value) -> Value,
    {
        Series::from_parts(
            self.name.clone(),
            self.values().iter().map(f).collect(),
            self.index.clone(),
        )
    }
}
