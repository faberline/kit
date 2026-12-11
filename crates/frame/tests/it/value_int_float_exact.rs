//! `Value::Int` and `Value::Float` compare by exact value, also above 2^53.

use frame::frame::ops::JoinType;
use frame::frame::{DataFrame, Series, Value};
use std::cmp::Ordering;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};

fn hash_of(v: &Value) -> u64 {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

const TWO_53: i64 = 1 << 53;

#[test]
fn int_above_2_pow_53_is_not_equal_to_the_rounded_float() {
    let a = Value::Int(TWO_53 + 1);
    let b = Value::Float(TWO_53 as f64);
    let c = Value::Int(TWO_53);
    assert_ne!(a, b);
    assert_ne!(b, a);
    assert_eq!(b, c);
    assert_eq!(c, b);
    assert_ne!(a, c);
    assert_eq!(a.cmp(&b), Ordering::Greater);
    assert_eq!(b.cmp(&a), Ordering::Less);
    assert_eq!(c.cmp(&b), Ordering::Equal);
}

#[test]
fn equal_int_and_float_hash_equal() {
    for (i, f) in [
        (0, -0.0),
        (2, 2.0),
        (-7, -7.0),
        (TWO_53, TWO_53 as f64),
        (i64::MIN, -9223372036854775808.0),
        (i64::MAX - 1023, 9223372036854774784.0),
    ] {
        assert_eq!(Value::Int(i).cmp(&Value::Float(f)), Ordering::Equal);
        assert_eq!(Value::Float(f).cmp(&Value::Int(i)), Ordering::Equal);
        assert_eq!(Value::Int(i), Value::Float(f));
        assert_eq!(hash_of(&Value::Int(i)), hash_of(&Value::Float(f)));
    }
}

#[test]
fn int_max_is_not_equal_to_2_pow_63() {
    let big = Value::Float(9223372036854775808.0);
    assert_ne!(Value::Int(i64::MAX), big);
    assert_eq!(Value::Int(i64::MAX).cmp(&big), Ordering::Less);
    assert_eq!(big.cmp(&Value::Int(i64::MAX)), Ordering::Greater);
}

#[test]
fn order_of_int_and_float_is_exact_and_total() {
    let values = [
        Value::Float(f64::NEG_INFINITY),
        Value::Float(-9223372036854775808.0),
        Value::Int(i64::MIN + 1),
        Value::Float(-1.5),
        Value::Int(-1),
        Value::Float(-0.5),
        Value::Int(0),
        Value::Float(0.5),
        Value::Int(1),
        Value::Float(1.5),
        Value::Float(TWO_53 as f64),
        Value::Int(TWO_53 + 1),
        Value::Int(i64::MAX),
        Value::Float(9223372036854775808.0),
        Value::Float(f64::INFINITY),
        Value::Float(f64::NAN),
    ];
    for (i, a) in values.iter().enumerate() {
        for (j, b) in values.iter().enumerate() {
            assert_eq!(a.cmp(b), i.cmp(&j), "{a:?} against {b:?}");
            assert_eq!(a == b, i == j, "{a:?} against {b:?}");
        }
    }
}

#[test]
fn negative_nan_sorts_below_every_int() {
    let nan = Value::Float(-f64::NAN);
    assert_eq!(Value::Int(i64::MIN).cmp(&nan), Ordering::Greater);
    assert_eq!(nan.cmp(&Value::Int(i64::MIN)), Ordering::Less);
}

#[test]
fn hash_set_does_not_depend_on_insertion_order() {
    let items = [
        Value::Int(TWO_53 + 1),
        Value::Float(TWO_53 as f64),
        Value::Int(TWO_53),
    ];
    let forward: HashSet<Value> = items.iter().cloned().collect();
    let backward: HashSet<Value> = items.iter().rev().cloned().collect();
    assert_eq!(forward.len(), 2);
    assert_eq!(backward.len(), 2);
}

#[test]
fn join_does_not_match_int_and_float_keys_that_differ() {
    let l = DataFrame::from_columns(vec![
        ("k", Series::new(vec![TWO_53 + 1])),
        ("a", Series::new(vec![1])),
    ])
    .unwrap();
    let r = DataFrame::from_columns(vec![
        ("k", Series::new(vec![TWO_53 as f64])),
        ("b", Series::new(vec![2])),
    ])
    .unwrap();
    assert_eq!(l.join(&r, &["k"], JoinType::Inner).unwrap().nrows(), 0);
}
