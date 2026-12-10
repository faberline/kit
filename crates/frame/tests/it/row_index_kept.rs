//! A row selection keeps the row labels of the rows it keeps.

use frame::frame::{DataFrame, Index, Series, Value};

#[test]
fn filter_keeps_the_labels_so_loc_row_finds_the_right_row() {
    let df = DataFrame::from_columns(vec![("v", Series::new(vec![10, 20, 30]))]).unwrap();
    let f = df.filter(&[false, true, true]).unwrap();
    assert_eq!(f.index().to_values(), vec![Value::Int(1), Value::Int(2)]);
    assert_eq!(f.loc_row(&Value::Int(1)).unwrap()["v"], Value::Int(20));
}

#[test]
fn sort_values_keeps_the_string_labels_in_sorted_order() {
    let mut df = DataFrame::from_columns(vec![("v", Series::new(vec![3, 1, 2]))]).unwrap();
    df.set_index(Index::string(vec!["a".into(), "b".into(), "c".into()]))
        .unwrap();
    let sorted = df.sort_values("v", true).unwrap();
    assert_eq!(
        sorted.index().to_values(),
        vec![Value::from("b"), Value::from("c"), Value::from("a")]
    );
}

#[test]
fn loc_returns_the_asked_labels() {
    let mut df = DataFrame::from_columns(vec![("v", Series::new(vec![1, 2, 3]))]).unwrap();
    df.set_index(Index::string(vec!["a".into(), "b".into(), "c".into()]))
        .unwrap();
    let r = df.loc(&[Value::from("c")]).unwrap();
    assert_eq!(r.index().to_values(), vec![Value::from("c")]);
}
