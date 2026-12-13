//! Join operations for DataFrame.

use crate::frame::dataframe::DataFrame;
use crate::frame::error::{FrameError, Result};
use crate::frame::series::Series;
use crate::frame::value::{cmp_nulls_last, Value};
use std::cmp::Ordering;
use std::collections::HashMap;

/// Type of join operation.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum JoinType {
    /// Inner join - only matching keys.
    Inner,
    /// Left join - all left rows, matching right rows.
    Left,
    /// Right join - all right rows, matching left rows.
    Right,
    /// Outer join - all rows from both.
    Outer,
}

/// Join two DataFrames on specified columns.
///
/// # Errors
///
/// - [`FrameError::InvalidOperation`] when `on` is empty, as in pandas. Without a key, each
///   left row would match each right row.
/// - [`FrameError::ColumnNotFound`] when a frame does not have a column of `on`.
/// - [`FrameError::InvalidOperation`] when a new `<name>_right` column has the name of a left
///   column.
/// - [`FrameError::TypeMismatch`] when a key column holds only text and the same column of the
///   other frame holds only numbers or booleans, as pandas raises `ValueError`. Null and NaN
///   do not count.
pub fn join(left: &DataFrame, right: &DataFrame, on: &[&str], how: JoinType) -> Result<DataFrame> {
    if on.is_empty() {
        return Err(FrameError::InvalidOperation(
            "join: `on` needs at least one column".into(),
        ));
    }
    // Validate join columns exist in both DataFrames
    for &col in on {
        let kinds = (is_text_key(left.get(col)?), is_text_key(right.get(col)?));
        if let (Some(left_text), Some(right_text)) = kinds {
            if left_text != right_text {
                return Err(FrameError::TypeMismatch(format!(
                    "join: the key column {col:?} holds text in one frame and numbers in the other"
                )));
            }
        }
    }

    // Build index for right DataFrame
    let mut right_index: HashMap<Vec<Value>, Vec<usize>> = HashMap::new();
    for i in 0..right.nrows() {
        let key: Vec<Value> = on
            .iter()
            .map(|&col| right.get(col).unwrap().iloc(i).unwrap().clone())
            .collect();
        right_index.entry(key).or_default().push(i);
    }

    // Determine output columns (avoid duplicating join keys)
    let left_cols: Vec<&str> = left.columns().iter().map(|s| s.as_str()).collect();
    let right_cols: Vec<&str> = right
        .columns()
        .iter()
        .filter(|c| !on.contains(&c.as_str()))
        .map(|s| s.as_str())
        .collect();

    // A new `<col>_right` name must not be a left column name.
    if let Some(col) = right_cols
        .iter()
        .find(|c| left_cols.contains(&format!("{}_right", c).as_str()))
    {
        return Err(FrameError::InvalidOperation(format!(
            "join: right column '{col}' becomes '{col}_right', but the left frame already has a column '{col}_right'"
        )));
    }

    // Build result data
    let mut result_data: HashMap<String, Vec<Value>> = HashMap::new();

    // Initialize columns
    for &col in &left_cols {
        result_data.insert(col.to_string(), Vec::new());
    }
    for &col in &right_cols {
        result_data.insert(format!("{}_right", col), Vec::new());
    }

    // The row pairs of the result, as (left row, right row), in pandas order:
    // inner and left keep the left row order, right keeps the right row order,
    // and outer sorts by the key with Null last.
    let key_of = |frame: &DataFrame, i: usize| -> Vec<Value> {
        on.iter()
            .map(|&col| frame.get(col).unwrap().iloc(i).unwrap().clone())
            .collect()
    };
    let mut pairs: Vec<(Option<usize>, Option<usize>)> = Vec::new();
    if how == JoinType::Right {
        let mut left_index: HashMap<Vec<Value>, Vec<usize>> = HashMap::new();
        for i in 0..left.nrows() {
            left_index.entry(key_of(left, i)).or_default().push(i);
        }
        for right_i in 0..right.nrows() {
            match left_index.get(&key_of(right, right_i)) {
                Some(matches) => pairs.extend(matches.iter().map(|&l| (Some(l), Some(right_i)))),
                None => pairs.push((None, Some(right_i))),
            }
        }
    } else {
        // Track which right rows have been matched (for outer join)
        let mut right_matched: Vec<bool> = vec![false; right.nrows()];
        for left_i in 0..left.nrows() {
            match right_index.get(&key_of(left, left_i)) {
                Some(matches) => {
                    for &right_i in matches {
                        right_matched[right_i] = true;
                        pairs.push((Some(left_i), Some(right_i)));
                    }
                }
                None if how != JoinType::Inner => pairs.push((Some(left_i), None)),
                None => {}
            }
        }
        if how == JoinType::Outer {
            for (right_i, &matched) in right_matched.iter().enumerate() {
                if !matched {
                    pairs.push((None, Some(right_i)));
                }
            }
            // A stable sort by key keeps the left-major order inside one key.
            let mut keyed: Vec<_> = pairs
                .into_iter()
                .map(|(l, r)| {
                    let key = match l {
                        Some(l) => key_of(left, l),
                        None => key_of(right, r.unwrap()),
                    };
                    (key, (l, r))
                })
                .collect();
            keyed.sort_by(|(a, _), (b, _)| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| cmp_nulls_last(x, y, true))
                    .find(|o| *o != Ordering::Equal)
                    .unwrap_or(Ordering::Equal)
            });
            pairs = keyed.into_iter().map(|(_, pair)| pair).collect();
        }
    }
    for (left_i, right_i) in pairs {
        add_row(
            &mut result_data,
            left,
            left_i,
            right,
            right_i,
            &left_cols,
            &right_cols,
            on,
        );
    }

    // Build DataFrame
    let right_names: Vec<String> = right_cols.iter().map(|c| format!("{}_right", c)).collect();
    let mut columns: Vec<(&str, Series)> = Vec::new();

    for &col in &left_cols {
        let values = result_data.remove(col).unwrap();
        columns.push((col, Series::new(values)));
    }

    for name in &right_names {
        let values = result_data.remove(name).unwrap();
        columns.push((name.as_str(), Series::new(values)));
    }

    DataFrame::from_columns(columns)
}

/// `Some(true)` for a key column of text only, `Some(false)` for one without text, and `None`
/// for one without a value or with both kinds.
fn is_text_key(key: &Series) -> Option<bool> {
    let mut kinds = key
        .values()
        .iter()
        .filter(|v| !v.is_null() && !v.is_nan())
        .map(|v| matches!(v, Value::String(_)));
    let first = kinds.next()?;
    kinds.all(|kind| kind == first).then_some(first)
}

fn add_row(
    result: &mut HashMap<String, Vec<Value>>,
    left: &DataFrame,
    left_i: Option<usize>,
    right: &DataFrame,
    right_i: Option<usize>,
    left_cols: &[&str],
    right_cols: &[&str],
    on: &[&str],
) {
    // Add left columns. A key column of a right-only row takes its value
    // from the right row, so no key cell is Null.
    for &col in left_cols {
        let value = left_i
            .and_then(|i| left.get(col).ok()?.iloc(i).ok().cloned())
            .or_else(|| {
                if on.contains(&col) {
                    right_i.and_then(|i| right.get(col).ok()?.iloc(i).ok().cloned())
                } else {
                    None
                }
            })
            .unwrap_or(Value::Null);
        result.get_mut(col).unwrap().push(value);
    }

    // Add right columns
    for &col in right_cols {
        let key = format!("{}_right", col);
        let value = right_i
            .and_then(|i| right.get(col).ok()?.iloc(i).ok().cloned())
            .unwrap_or(Value::Null);
        result.get_mut(&key).unwrap().push(value);
    }
}

// Extension trait for DataFrame
impl DataFrame {
    /// Join with another DataFrame.
    pub fn join(&self, other: &DataFrame, on: &[&str], how: JoinType) -> Result<DataFrame> {
        join(self, other, on, how)
    }

    /// Merge (alias for join with inner).
    pub fn merge(&self, other: &DataFrame, on: &[&str]) -> Result<DataFrame> {
        self.join(other, on, JoinType::Inner)
    }

    /// Left join.
    pub fn left_join(&self, other: &DataFrame, on: &[&str]) -> Result<DataFrame> {
        self.join(other, on, JoinType::Left)
    }

    /// Right join.
    pub fn right_join(&self, other: &DataFrame, on: &[&str]) -> Result<DataFrame> {
        self.join(other, on, JoinType::Right)
    }

    /// Outer join.
    pub fn outer_join(&self, other: &DataFrame, on: &[&str]) -> Result<DataFrame> {
        self.join(other, on, JoinType::Outer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_left_df() -> DataFrame {
        DataFrame::from_columns(vec![
            ("key", Series::new(vec!["a", "b", "c"])),
            ("left_val", Series::new(vec![1, 2, 3])),
        ])
        .unwrap()
    }

    fn create_right_df() -> DataFrame {
        DataFrame::from_columns(vec![
            ("key", Series::new(vec!["b", "c", "d"])),
            ("right_val", Series::new(vec![20, 30, 40])),
        ])
        .unwrap()
    }

    /// pandas also gives an error for `left.merge(right, on=[])`.
    #[test]
    fn a_join_without_a_key_is_an_error() {
        let (left, right) = (create_left_df(), create_right_df());
        for how in [
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Outer,
        ] {
            let error = left.join(&right, &[], how).unwrap_err();
            assert!(matches!(error, FrameError::InvalidOperation(_)), "{error}");
        }
    }

    #[test]
    fn a_text_key_and_a_number_key_do_not_join() {
        let numbers = DataFrame::from_columns(vec![("key", Series::new(vec![1, 2]))]).unwrap();
        let error = create_left_df()
            .join(&numbers, &["key"], JoinType::Inner)
            .unwrap_err();
        assert!(matches!(error, FrameError::TypeMismatch(_)), "{error}");
        // A key column without a value has no kind, so it joins with both.
        let nulls = DataFrame::from_columns(vec![("key", Series::new(vec![Value::Null]))]).unwrap();
        let result = create_left_df().left_join(&nulls, &["key"]).unwrap();
        assert_eq!(result.nrows(), 3);
    }

    #[test]
    fn test_inner_join() {
        let left = create_left_df();
        let right = create_right_df();
        let result = left.join(&right, &["key"], JoinType::Inner).unwrap();

        assert_eq!(result.nrows(), 2); // b, c
        assert_eq!(result.ncols(), 3); // key, left_val, right_val_right
    }

    #[test]
    fn test_left_join() {
        let left = create_left_df();
        let right = create_right_df();
        let result = left.left_join(&right, &["key"]).unwrap();

        assert_eq!(result.nrows(), 3); // a, b, c
    }

    #[test]
    fn test_right_join() {
        let left = create_left_df();
        let right = create_right_df();
        let result = left.right_join(&right, &["key"]).unwrap();

        assert_eq!(result.nrows(), 3); // b, c, d
    }

    #[test]
    fn test_outer_join() {
        let left = create_left_df();
        let right = create_right_df();
        let result = left.outer_join(&right, &["key"]).unwrap();

        assert_eq!(result.nrows(), 4); // a, b, c, d
    }

    fn key_left() -> DataFrame {
        DataFrame::from_columns(vec![
            ("id", Series::new(vec![1, 2, 3])),
            ("l", Series::new(vec![10, 20, 30])),
        ])
        .unwrap()
    }

    fn key_right() -> DataFrame {
        DataFrame::from_columns(vec![
            ("id", Series::new(vec![2, 3, 3, 4])),
            ("r", Series::new(vec![200, 300, 301, 400])),
        ])
        .unwrap()
    }

    #[test]
    fn right_join_keeps_key() {
        let result = key_left()
            .join(&key_right(), &["id"], JoinType::Right)
            .unwrap();

        assert_eq!(
            result.get("id").unwrap().values(),
            &[Value::Int(2), Value::Int(3), Value::Int(3), Value::Int(4)]
        );
        assert_eq!(
            result.get("l").unwrap().values(),
            &[Value::Int(20), Value::Int(30), Value::Int(30), Value::Null]
        );
        assert_eq!(
            result.get("r_right").unwrap().values(),
            &[
                Value::Int(200),
                Value::Int(300),
                Value::Int(301),
                Value::Int(400)
            ]
        );
    }

    #[test]
    fn outer_join_keeps_key() {
        let result = key_left()
            .join(&key_right(), &["id"], JoinType::Outer)
            .unwrap();

        assert_eq!(
            result.get("id").unwrap().values(),
            &[
                Value::Int(1),
                Value::Int(2),
                Value::Int(3),
                Value::Int(3),
                Value::Int(4)
            ]
        );
        assert_eq!(
            result.get("l").unwrap().values(),
            &[
                Value::Int(10),
                Value::Int(20),
                Value::Int(30),
                Value::Int(30),
                Value::Null
            ]
        );
        assert_eq!(
            result.get("r_right").unwrap().values(),
            &[
                Value::Null,
                Value::Int(200),
                Value::Int(300),
                Value::Int(301),
                Value::Int(400)
            ]
        );
    }

    #[test]
    fn inner_join_int_with_float_key() {
        let left = key_left();
        let right = DataFrame::from_columns(vec![
            ("id", Series::new(vec![2.0, 3.0, 5.0])),
            ("r", Series::new(vec![20, 30, 50])),
        ])
        .unwrap();
        let result = left.join(&right, &["id"], JoinType::Inner).unwrap();

        assert_eq!(result.nrows(), 2);
        assert_eq!(
            result.get("id").unwrap().values(),
            &[Value::Int(2), Value::Int(3)]
        );
        assert_eq!(
            result.get("r_right").unwrap().values(),
            &[Value::Int(20), Value::Int(30)]
        );
    }

    #[test]
    fn join_column_names_are_owned() {
        let result = key_left()
            .join(&key_right(), &["id"], JoinType::Right)
            .unwrap();
        let names: Vec<String> = result.columns().to_vec();

        assert_eq!(names, vec!["id", "l", "r_right"]);
    }

    #[test]
    fn suffix_name_clash_is_an_error() {
        let left = DataFrame::from_columns(vec![
            ("id", Series::new(vec![1, 2])),
            ("r_right", Series::new(vec![10, 20])),
        ])
        .unwrap();
        for how in [
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Outer,
        ] {
            let err = left.join(&key_right(), &["id"], how).unwrap_err();
            assert!(
                matches!(&err, FrameError::InvalidOperation(m) if m.contains("r_right")),
                "{how:?}: {err:?}"
            );
        }
    }

    fn int_frame(cols: Vec<(&str, Vec<i64>)>) -> DataFrame {
        let cols = cols
            .into_iter()
            .map(|(n, v)| (n, Series::new(v)))
            .collect::<Vec<_>>();
        DataFrame::from_columns(cols).unwrap()
    }

    fn ints(df: &DataFrame, col: &str) -> Vec<Value> {
        df.get(col).unwrap().values().to_vec()
    }

    // pandas 3.0.3, l = {id: [1, 2], lv: [10, 20]}, r = {id: [2, 3, 1], rv: [200, 300, 100]}:
    //   how='right': id [2, 3, 1], lv [20, NaN, 10], rv [200, 300, 100]
    //   how='outer': id [1, 2, 3],  lv [10, 20, NaN], rv [100, 200, 300]
    #[test]
    fn right_join_keeps_the_right_row_order_and_outer_sorts_the_keys() {
        let l = int_frame(vec![("id", vec![1, 2]), ("lv", vec![10, 20])]);
        let r = int_frame(vec![("id", vec![2, 3, 1]), ("rv", vec![200, 300, 100])]);
        let right = l.join(&r, &["id"], JoinType::Right).unwrap();
        let i = Value::Int;
        assert_eq!(ints(&right, "id"), vec![i(2), i(3), i(1)]);
        assert_eq!(ints(&right, "lv"), vec![i(20), Value::Null, i(10)]);
        assert_eq!(ints(&right, "rv_right"), vec![i(200), i(300), i(100)]);
        let outer = l.join(&r, &["id"], JoinType::Outer).unwrap();
        assert_eq!(ints(&outer, "id"), vec![i(1), i(2), i(3)]);
        assert_eq!(ints(&outer, "lv"), vec![i(10), i(20), Value::Null]);
        assert_eq!(ints(&outer, "rv_right"), vec![i(100), i(200), i(300)]);
    }

    // pandas 3.0.3, l = {id: [3, 1, 2, 1], lv: [1, 2, 3, 4]}, r = {id: [2, 1, 1, 5, 0], rv: [1, 2, 3, 4, 5]}:
    //   how='right': (id, lv, rv) = (2,3,1) (1,2,2) (1,4,2) (1,2,3) (1,4,3) (5,NaN,4) (0,NaN,5)
    //   how='outer': (0,NaN,5) (1,2,2) (1,2,3) (1,4,2) (1,4,3) (2,3,1) (3,1,NaN) (5,NaN,4)
    #[test]
    fn join_order_with_duplicate_keys_matches_pandas() {
        let l = int_frame(vec![("id", vec![3, 1, 2, 1]), ("lv", vec![1, 2, 3, 4])]);
        let r = int_frame(vec![
            ("id", vec![2, 1, 1, 5, 0]),
            ("rv", vec![1, 2, 3, 4, 5]),
        ]);
        let rows = |df: &DataFrame| -> Vec<(Value, Value, Value)> {
            let (a, b, c) = (ints(df, "id"), ints(df, "lv"), ints(df, "rv_right"));
            (0..a.len())
                .map(|k| (a[k].clone(), b[k].clone(), c[k].clone()))
                .collect()
        };
        let t = |a: i64, b: Option<i64>, c: Option<i64>| {
            (
                Value::Int(a),
                b.map_or(Value::Null, Value::Int),
                c.map_or(Value::Null, Value::Int),
            )
        };
        let right = l.join(&r, &["id"], JoinType::Right).unwrap();
        assert_eq!(
            rows(&right),
            vec![
                t(2, Some(3), Some(1)),
                t(1, Some(2), Some(2)),
                t(1, Some(4), Some(2)),
                t(1, Some(2), Some(3)),
                t(1, Some(4), Some(3)),
                t(5, None, Some(4)),
                t(0, None, Some(5)),
            ]
        );
        let outer = l.join(&r, &["id"], JoinType::Outer).unwrap();
        assert_eq!(
            rows(&outer),
            vec![
                t(0, None, Some(5)),
                t(1, Some(2), Some(2)),
                t(1, Some(2), Some(3)),
                t(1, Some(4), Some(2)),
                t(1, Some(4), Some(3)),
                t(2, Some(3), Some(1)),
                t(3, Some(1), None),
                t(5, None, Some(4)),
            ]
        );
    }
}
