//! A numeric GroupBy aggregation of a string column is a TypeMismatch, not 0.0 or Null.

use frame::frame::{DataFrame, FrameError, Series, Value};

fn df() -> DataFrame {
    DataFrame::from_columns(vec![
        ("k", Series::new(vec!["a", "a"])),
        ("name", Series::new(vec!["x", "y"])),
        ("v", Series::new(vec![1.0, 2.0])),
    ])
    .unwrap()
}

fn is_type_mismatch<T>(r: Result<T, FrameError>) -> bool {
    matches!(r, Err(FrameError::TypeMismatch(_)))
}

#[test]
fn numeric_aggregations_of_a_string_column_are_type_mismatch() {
    let df = df();
    let g = df.groupby(&["k"]).unwrap();
    assert!(is_type_mismatch(g.sum()));
    assert!(is_type_mismatch(g.mean()));
    assert!(is_type_mismatch(g.var()));
    assert!(is_type_mismatch(g.std()));
    assert!(is_type_mismatch(g.median()));
    for name in ["sum", "mean", "std", "median"] {
        assert!(is_type_mismatch(g.agg(&[("name", name)])), "{name}");
    }
}

#[test]
fn numeric_aggregations_still_work_for_bool_int_and_float() {
    let df = DataFrame::from_columns(vec![
        ("k", Series::new(vec!["a", "a"])),
        ("b", Series::new(vec![true, false])),
        ("i", Series::new(vec![1, 2])),
        ("f", Series::new(vec![1.0, 2.0])),
    ])
    .unwrap();
    let g = df.groupby(&["k"]).unwrap();
    let sum = g.sum().unwrap();
    for col in ["b", "i", "f"] {
        let want = if col == "b" { 1.0 } else { 3.0 };
        assert_eq!(*sum.get(col).unwrap().iloc(0).unwrap(), Value::Float(want));
    }
    let agg = g.agg(&[("i", "mean"), ("f", "median")]).unwrap();
    assert_eq!(agg.nrows(), 1);
}
