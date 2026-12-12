//! Typed column with a null mask.

use super::error::{FrameError, Result};
use super::value::Value;

/// A column of one type with a null mask. The data and the mask always have the
/// same length. The fields are private, so a caller cannot break this rule: build
/// a column with [`Column::from_values`] or with a checked constructor such as
/// [`Column::from_ints`]. A null slot holds a placeholder (`false`, `0`, `0.0`,
/// `""`) that nobody may read as a value.
#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    data: ColumnData,
    mask: Vec<bool>,
}

#[derive(Debug, Clone, PartialEq)]
enum ColumnData {
    Bool(Vec<bool>),
    Int(Vec<i64>),
    Float(Vec<f64>),
    Str(Vec<String>),
}

fn checked(data: ColumnData, mask: Vec<bool>) -> Result<Column> {
    let len = match &data {
        ColumnData::Bool(d) => d.len(),
        ColumnData::Int(d) => d.len(),
        ColumnData::Float(d) => d.len(),
        ColumnData::Str(d) => d.len(),
    };
    if mask.len() != len {
        return Err(FrameError::ShapeMismatch {
            expected: len,
            actual: mask.len(),
        });
    }
    Ok(Column { data, mask })
}

impl Column {
    /// Build a column from cell values. The type follows the non-null values.
    ///
    /// Integers and floats give a float column. Each other mix of types gives a string column,
    /// with the text of each value. A Float NaN is Null there.
    pub fn from_values(values: &[Value]) -> Column {
        let mut mask: Vec<bool> = values.iter().map(Value::is_null).collect();
        if values.iter().all(Value::is_null) {
            return Column {
                data: ColumnData::Float(vec![0.0; values.len()]),
                mask,
            };
        }
        let all = |pred: fn(&Value) -> bool| values.iter().filter(|v| !v.is_null()).all(pred);
        if all(|v| matches!(v, Value::Bool(_))) {
            let data = values
                .iter()
                .map(|v| matches!(v, Value::Bool(true)))
                .collect();
            Column {
                data: ColumnData::Bool(data),
                mask,
            }
        } else if all(|v| matches!(v, Value::Int(_))) {
            let data = values
                .iter()
                .map(|v| if let Value::Int(i) = v { *i } else { 0 })
                .collect();
            Column {
                data: ColumnData::Int(data),
                mask,
            }
        } else if all(|v| matches!(v, Value::Int(_) | Value::Float(_))) {
            let data = values.iter().map(|v| v.as_float().unwrap_or(0.0)).collect();
            Column {
                data: ColumnData::Float(data),
                mask,
            }
        } else {
            let data = values
                .iter()
                .zip(&mut mask)
                .map(|(v, null)| {
                    *null = *null || v.as_float().is_some_and(f64::is_nan);
                    if *null {
                        String::new()
                    } else {
                        v.to_string()
                    }
                })
                .collect();
            Column {
                data: ColumnData::Str(data),
                mask,
            }
        }
    }

    /// Return the cell values of the column. A null slot gives `Value::Null`.
    pub fn to_values(&self) -> Vec<Value> {
        (0..self.len()).map(|i| self.get(i)).collect()
    }

    /// Return the number of slots, null or not.
    pub fn len(&self) -> usize {
        self.mask.len()
    }

    /// Return `true` when the column has no slots.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return the value at `i`, or `Value::Null`. Panics when `i >= len`.
    pub fn get(&self, i: usize) -> Value {
        if self.is_null(i) {
            return Value::Null;
        }
        match &self.data {
            ColumnData::Bool(d) => Value::Bool(d[i]),
            ColumnData::Int(d) => Value::Int(d[i]),
            ColumnData::Float(d) => Value::Float(d[i]),
            ColumnData::Str(d) => Value::String(d[i].clone()),
        }
    }

    /// Return `true` when slot `i` is null. A slot beyond the column is not null.
    pub fn is_null(&self, i: usize) -> bool {
        self.mask.get(i).copied().unwrap_or(false)
    }

    /// Return the null mask: `true` means null. It has the length of the column.
    pub fn nulls(&self) -> &[bool] {
        &self.mask
    }

    /// Build a boolean column. `mask[i]` is `true` for a null slot.
    ///
    /// # Errors
    /// Returns [`FrameError::ShapeMismatch`] when `mask` and `data` differ in length.
    pub fn from_bools(data: Vec<bool>, mask: Vec<bool>) -> Result<Column> {
        checked(ColumnData::Bool(data), mask)
    }

    /// Build a 64-bit integer column. `mask[i]` is `true` for a null slot.
    ///
    /// # Errors
    /// Returns [`FrameError::ShapeMismatch`] when `mask` and `data` differ in length.
    pub fn from_ints(data: Vec<i64>, mask: Vec<bool>) -> Result<Column> {
        checked(ColumnData::Int(data), mask)
    }

    /// Build a 64-bit float column. `mask[i]` is `true` for a null slot.
    ///
    /// # Errors
    /// Returns [`FrameError::ShapeMismatch`] when `mask` and `data` differ in length.
    pub fn from_floats(data: Vec<f64>, mask: Vec<bool>) -> Result<Column> {
        checked(ColumnData::Float(data), mask)
    }

    /// Build a string column. `mask[i]` is `true` for a null slot.
    ///
    /// # Errors
    /// Returns [`FrameError::ShapeMismatch`] when `mask` and `data` differ in length.
    pub fn from_strings(data: Vec<String>, mask: Vec<bool>) -> Result<Column> {
        checked(ColumnData::Str(data), mask)
    }

    /// Return the data when the column is boolean. A null slot holds `false`.
    pub fn as_bools(&self) -> Option<&[bool]> {
        match &self.data {
            ColumnData::Bool(d) => Some(d),
            _ => None,
        }
    }

    /// Return the data when the column is integer. A null slot holds `0`.
    pub fn as_ints(&self) -> Option<&[i64]> {
        match &self.data {
            ColumnData::Int(d) => Some(d),
            _ => None,
        }
    }

    /// Return the data when the column is float. A null slot holds `0.0`.
    pub fn as_floats(&self) -> Option<&[f64]> {
        match &self.data {
            ColumnData::Float(d) => Some(d),
            _ => None,
        }
    }

    /// Return the data when the column is string. A null slot holds `""`.
    pub fn as_strings(&self) -> Option<&[String]> {
        match &self.data {
            ColumnData::Str(d) => Some(d),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_float_nan_in_a_mixed_column_is_null() {
        let input = [1.5.into(), f64::NAN.into(), "a".into(), Value::Null];
        assert_eq!(
            Column::from_values(&input).to_values(),
            ["1.5".into(), Value::Null, "a".into(), Value::Null]
        );
        // In a column of numbers it stays a number.
        let numbers = Column::from_values(&[Value::Int(1), f64::NAN.into()]);
        assert_eq!(numbers.nulls(), [false, false]);
    }

    #[test]
    fn bool_round_trip() {
        let input = vec![Value::Bool(true), Value::Null, Value::Bool(false)];
        let c = Column::from_values(&input);
        assert_eq!(
            c,
            Column::from_bools(vec![true, false, false], vec![false, true, false]).unwrap()
        );
        assert_eq!(c.to_values(), input);
    }

    #[test]
    fn int_round_trip() {
        let input = vec![Value::Int(1), Value::Null, Value::Int(-3)];
        let c = Column::from_values(&input);
        assert!(c.as_ints().is_some());
        assert_eq!(c.to_values(), input);
        assert!(c.is_null(1));
        assert!(!c.is_null(0));
    }

    #[test]
    fn float_round_trip() {
        let input = vec![Value::Float(1.5), Value::Float(f64::NAN), Value::Null];
        let c = Column::from_values(&input);
        assert!(c.as_floats().is_some());
        assert_eq!(c.to_values(), input);
        // NaN is a value, not a null; only the mask decides null.
        assert!(!c.is_null(1));
        assert!(c.is_null(2));
    }

    #[test]
    fn str_round_trip() {
        let input = vec![
            Value::String("a".to_string()),
            Value::Null,
            Value::String(String::new()),
        ];
        let c = Column::from_values(&input);
        assert!(c.as_strings().is_some());
        assert_eq!(c.to_values(), input);
    }

    #[test]
    fn mixed_int_float_becomes_float() {
        let input = vec![Value::Int(1), Value::Float(2.5), Value::Null];
        let c = Column::from_values(&input);
        assert_eq!(
            c,
            Column::from_floats(vec![1.0, 2.5, 0.0], vec![false, false, true]).unwrap()
        );
    }

    #[test]
    fn mixed_with_string_becomes_str() {
        let input = vec![
            Value::Int(1),
            Value::String("x".to_string()),
            Value::Bool(true),
            Value::Float(1.5),
            Value::Null,
        ];
        let c = Column::from_values(&input);
        assert!(c.as_strings().is_some());
        assert_eq!(
            c.to_values(),
            vec![
                Value::String("1".to_string()),
                Value::String("x".to_string()),
                Value::String("true".to_string()),
                Value::String("1.5".to_string()),
                Value::Null,
            ]
        );
    }

    #[test]
    fn bool_with_int_becomes_str() {
        let c = Column::from_values(&[Value::Bool(true), Value::Int(2)]);
        assert!(c.as_strings().is_some());
        assert_eq!(
            c.to_values(),
            vec![
                Value::String("true".to_string()),
                Value::String("2".to_string()),
            ]
        );
    }

    #[test]
    fn empty_and_all_null() {
        let empty = Column::from_values(&[]);
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());

        let nulls = Column::from_values(&[Value::Null, Value::Null]);
        assert_eq!(nulls.len(), 2);
        assert!(nulls.is_null(0));
        assert!(nulls.is_null(1));
        assert_eq!(nulls.get(0), Value::Null);
    }

    #[test]
    fn get_and_len() {
        let c = Column::from_values(&[Value::Int(1), Value::Null, Value::Int(-3)]);
        assert_eq!(c.len(), 3);
        assert_eq!(c.get(0), Value::Int(1));
        assert_eq!(c.get(1), Value::Null);
        assert_eq!(c.get(2), Value::Int(-3));
    }

    #[test]
    fn null_is_not_the_placeholder() {
        let c = Column::from_values(&[Value::Int(0), Value::Null]);
        assert_eq!(c.get(0), Value::Int(0));
        assert_eq!(c.get(1), Value::Null);
    }

    #[test]
    fn a_slot_beyond_the_column_is_not_null() {
        let c = Column::from_ints(vec![1, 2], vec![false, true]).unwrap();
        assert!(!c.is_null(2));
        assert!(!c.is_null(usize::MAX));
    }

    #[test]
    fn constructors_refuse_a_mask_of_another_length() {
        let msg = |e: FrameError| e.to_string();
        let want = "shape mismatch: expected 1, got 2";
        assert_eq!(
            msg(Column::from_bools(vec![true], vec![false, false]).unwrap_err()),
            want
        );
        assert_eq!(
            msg(Column::from_ints(vec![1], vec![false, false]).unwrap_err()),
            want
        );
        assert_eq!(
            msg(Column::from_floats(vec![1.0], vec![false, false]).unwrap_err()),
            want
        );
        assert_eq!(
            msg(Column::from_strings(vec!["a".to_string()], vec![false, false]).unwrap_err()),
            want
        );
        assert!(Column::from_ints(vec![1, 2], vec![false]).is_err());
    }

    #[test]
    fn constructors_and_accessors_agree() {
        let b = Column::from_bools(vec![true, false], vec![false, true]).unwrap();
        assert_eq!(b.as_bools(), Some(&[true, false][..]));
        assert_eq!(b.nulls(), &[false, true]);
        assert_eq!(b.as_ints(), None);
        assert_eq!(b.get(1), Value::Null);
        let i = Column::from_ints(vec![7], vec![false]).unwrap();
        assert_eq!(i.as_ints(), Some(&[7][..]));
        assert_eq!(i.as_floats(), None);
        let f = Column::from_floats(vec![1.5], vec![false]).unwrap();
        assert_eq!(f.as_floats(), Some(&[1.5][..]));
        assert_eq!(f.as_strings(), None);
        let s = Column::from_strings(vec!["x".to_string()], vec![false]).unwrap();
        assert_eq!(s.as_strings(), Some(&["x".to_string()][..]));
        assert_eq!(s.as_bools(), None);
        assert_eq!(s.to_values(), vec![Value::String("x".to_string())]);
    }

    #[test]
    fn exported_from_crate_root() {
        let _ = crate::Column::from_values(&[]);
    }
}
