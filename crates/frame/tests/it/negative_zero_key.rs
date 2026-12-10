//! `-0.0` and `0.0` are one key in group-by, join and unique, as in pandas.

use frame::frame::ops::JoinType;
use frame::frame::{DataFrame, Series, Value};
use std::cmp::Ordering;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

fn hash_of(v: &Value) -> u64 {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

#[test]
fn value_equality_and_hash_ignore_the_sign_of_zero() {
    assert_eq!(Value::Float(-0.0), Value::Float(0.0));
    assert_eq!(hash_of(&Value::Float(-0.0)), hash_of(&Value::Float(0.0)));
    assert_eq!(Value::Float(-0.0), Value::Int(0));
    assert_eq!(Value::Float(-0.0).cmp(&Value::Float(0.0)), Ordering::Equal);
    assert_eq!(Value::Int(0).cmp(&Value::Float(-0.0)), Ordering::Equal);
    assert_eq!(Value::Float(-0.0).cmp(&Value::Int(0)), Ordering::Equal);
}

#[test]
fn groupby_puts_both_zeros_in_one_group() {
    let df = DataFrame::from_columns(vec![
        ("k", Series::new(vec![0.0, -0.0])),
        ("v", Series::new(vec![1.0, 2.0])),
    ])
    .unwrap();
    assert_eq!(df.groupby(&["k"]).unwrap().ngroups(), 1);
}

#[test]
fn inner_join_matches_both_zeros() {
    let l = DataFrame::from_columns(vec![
        ("k", Series::new(vec![0.0])),
        ("a", Series::new(vec![1])),
    ])
    .unwrap();
    let r = DataFrame::from_columns(vec![
        ("k", Series::new(vec![-0.0])),
        ("b", Series::new(vec![2])),
    ])
    .unwrap();
    assert_eq!(l.join(&r, &["k"], JoinType::Inner).unwrap().nrows(), 1);
}
