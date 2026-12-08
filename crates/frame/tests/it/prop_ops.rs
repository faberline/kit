//! Property tests for group-by, join, sort, filter and concat (issue #522).
//!
//! Each property compares the result with a direct definition (a loop over
//! the rows), on random keys with nulls and duplicate keys.

use frame::frame::ops::JoinType;
use frame::frame::Value;
use frame::{DataFrame, Series};
use proptest::prelude::*;

/// A key from a small set, so that keys repeat; `None` is a null.
fn key() -> impl Strategy<Value = Option<i64>> {
    prop::option::weighted(0.85, 0i64..5)
}

/// An integer-valued float, so that sums are exact; `None` is a null.
fn cell() -> impl Strategy<Value = Option<f64>> {
    prop::option::weighted(0.85, (-100i32..100).prop_map(f64::from))
}

fn rows() -> impl Strategy<Value = Vec<(Option<i64>, Option<f64>)>> {
    prop::collection::vec((key(), cell()), 0..40)
}

fn frame(rows: &[(Option<i64>, Option<f64>)], value_name: &str) -> DataFrame {
    let keys: Vec<Value> = rows.iter().map(|r| Value::from(r.0)).collect();
    let vals: Vec<Value> = rows.iter().map(|r| Value::from(r.1)).collect();
    DataFrame::from_columns(vec![
        ("k", Series::new(keys)),
        (value_name, Series::new(vals)),
    ])
    .unwrap()
}

fn column(df: &DataFrame, name: &str) -> Vec<Value> {
    df.get(name).unwrap().values().to_vec()
}

fn row_tuples(df: &DataFrame) -> Vec<Vec<Value>> {
    let cols: Vec<Vec<Value>> = df.columns().iter().map(|c| column(df, c)).collect();
    (0..df.nrows())
        .map(|i| cols.iter().map(|c| c[i].clone()).collect())
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn groupby_sums_and_counts_add_up(rows in rows()) {
        prop_assume!(rows.iter().any(|r| r.0.is_some()));
        let df = frame(&rows, "v");
        let gb = df.groupby(&["k"]).unwrap();

        // Pandas drops a row whose key is null (`dropna=True`).
        let kept: Vec<&(Option<i64>, Option<f64>)> = rows.iter().filter(|r| r.0.is_some()).collect();
        let mut keys: Vec<i64> = kept.iter().map(|r| r.0.unwrap()).collect();
        keys.sort_unstable();
        keys.dedup();
        prop_assert_eq!(gb.ngroups(), keys.len());

        let sums = gb.sum().unwrap();
        let counts = gb.count().unwrap();
        // Groups come out in key order.
        let want_keys: Vec<Value> = keys.iter().map(|&k| Value::Int(k)).collect();
        prop_assert_eq!(column(&sums, "k"), want_keys.clone());
        prop_assert_eq!(column(&counts, "k"), want_keys);

        for (g, &k) in keys.iter().enumerate() {
            let in_group = kept.iter().filter(|r| r.0 == Some(k));
            let (sum, count) = in_group.fold((0.0, 0i64), |(s, c), r| match r.1 {
                Some(v) => (s + v, c + 1),
                None => (s, c),
            });
            prop_assert_eq!(column(&sums, "v")[g].clone(), Value::Float(sum));
            prop_assert_eq!(column(&counts, "v")[g].clone(), Value::Int(count));
        }

        let total: f64 = kept.iter().filter_map(|r| r.1).sum();
        let group_total: f64 = column(&sums, "v").iter().map(|v| v.as_float().unwrap()).sum();
        prop_assert_eq!(group_total, total);
        let rows_with_value = kept.iter().filter(|r| r.1.is_some()).count() as i64;
        let group_rows: i64 = column(&counts, "v").iter().map(|v| v.as_int().unwrap()).sum();
        prop_assert_eq!(group_rows, rows_with_value);
    }

    #[test]
    fn inner_and_left_join_equal_a_nested_loop(left in rows(), right in rows()) {
        let l = frame(&left, "a");
        let r = frame(&right, "b");

        // Nested-loop definition. A null key matches a null key, as in
        // `pandas.merge`. Rows come in left order, then right order.
        let mut inner = Vec::new();
        let mut left_join = Vec::new();
        for lrow in &left {
            let mut matched = false;
            for rrow in &right {
                if lrow.0 == rrow.0 {
                    matched = true;
                    let row = vec![Value::from(lrow.0), Value::from(lrow.1), Value::from(rrow.1)];
                    inner.push(row.clone());
                    left_join.push(row);
                }
            }
            if !matched {
                left_join.push(vec![Value::from(lrow.0), Value::from(lrow.1), Value::Null]);
            }
        }

        let got_inner = l.join(&r, &["k"], JoinType::Inner).unwrap();
        prop_assert_eq!(got_inner.columns().to_vec(), vec!["k".to_string(), "a".into(), "b_right".into()]);
        prop_assert_eq!(row_tuples(&got_inner), inner);
        let got_left = l.join(&r, &["k"], JoinType::Left).unwrap();
        prop_assert_eq!(row_tuples(&got_left), left_join);
    }

    #[test]
    fn sort_is_sorted_and_stable(rows in rows(), ascending in any::<bool>()) {
        // Tag each row with its position, to check stability.
        let tagged: Vec<(Option<i64>, Option<f64>)> =
            rows.iter().enumerate().map(|(i, r)| (r.0, Some(i as f64))).collect();
        let df = frame(&tagged, "pos");
        let sorted = df.sort_values("k", ascending).unwrap();
        prop_assert_eq!(sorted.nrows(), rows.len());

        // Definition: a stable sort on the key, nulls last in both
        // directions (pandas `na_position="last"`).
        let mut want: Vec<(Option<i64>, usize)> = rows.iter().enumerate().map(|(i, r)| (r.0, i)).collect();
        want.sort_by(|a, b| match (a.0, b.0) {
            (None, None) => std::cmp::Ordering::Equal,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (Some(_), None) => std::cmp::Ordering::Less,
            (Some(x), Some(y)) if ascending => x.cmp(&y),
            (Some(x), Some(y)) => y.cmp(&x),
        });
        let got: Vec<(Value, Value)> = column(&sorted, "k").into_iter().zip(column(&sorted, "pos")).collect();
        let want: Vec<(Value, Value)> =
            want.iter().map(|&(k, i)| (Value::from(k), Value::Float(i as f64))).collect();
        prop_assert_eq!(got, want);
    }

    #[test]
    fn filter_then_concat_keeps_every_row_once(
        rows in rows(), mask in prop::collection::vec(any::<bool>(), 40),
    ) {
        let df = frame(&rows, "v");
        let mask = &mask[..rows.len()];
        let inverse: Vec<bool> = mask.iter().map(|b| !b).collect();
        let kept = df.filter(mask).unwrap();
        let dropped = df.filter(&inverse).unwrap();
        prop_assert_eq!(kept.nrows() + dropped.nrows(), rows.len());

        // Each part keeps the original order.
        let all = row_tuples(&df);
        let want_kept: Vec<Vec<Value>> = all.iter().zip(mask).filter(|(_, &m)| m).map(|(r, _)| r.clone()).collect();
        let want_dropped: Vec<Vec<Value>> = all.iter().zip(mask).filter(|(_, &m)| !m).map(|(r, _)| r.clone()).collect();
        prop_assert_eq!(row_tuples(&kept), want_kept.clone());
        prop_assert_eq!(row_tuples(&dropped), want_dropped.clone());

        let both = DataFrame::concat(&[&kept, &dropped]).unwrap();
        let mut want = want_kept;
        want.extend(want_dropped);
        prop_assert_eq!(row_tuples(&both), want);
    }
}

/// The sum of no values is `0.0`, not `-0.0` (issue #522).
#[test]
fn sum_of_no_values_is_positive_zero() {
    let nulls = Series::new(vec![Value::Null, Value::Null]);
    let sum = nulls.sum().unwrap();
    assert_eq!(sum.to_bits(), 0.0f64.to_bits());

    let sums = nulls.expanding().min_periods(0).sum();
    for v in sums.values() {
        assert_eq!(v, &Value::Float(0.0));
    }

    let df = DataFrame::from_columns(vec![
        ("k", Series::new(vec![1i64, 1])),
        ("v", Series::new(vec![Value::Null, Value::Null])),
    ])
    .unwrap();
    let by_key = df.groupby(&["k"]).unwrap().sum().unwrap();
    assert_eq!(column(&by_key, "v"), vec![Value::Float(0.0)]);
}
