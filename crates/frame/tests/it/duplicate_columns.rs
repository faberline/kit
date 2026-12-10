//! A frame refuses two columns with the same name, so `join` has no duplicate name to panic on.

use frame::frame::io::read_csv;
use frame::frame::{DataFrame, FrameError, Series};

#[test]
fn from_columns_refuses_a_duplicate_name() {
    let err = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1])),
        ("a", Series::new(vec![2])),
    ])
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        FrameError::InvalidOperation("duplicate column name: a".into()).to_string()
    );
}

#[test]
fn read_csv_refuses_a_duplicate_header() {
    let path =
        std::env::temp_dir().join(format!("kit_duplicate_header_{}.tmp", std::process::id()));
    std::fs::write(&path, "id,x,x\n1,2,3\n").unwrap();
    let result = read_csv(&path);
    std::fs::remove_file(&path).unwrap();
    let err = result.unwrap_err();
    assert_eq!(
        err.to_string(),
        FrameError::InvalidOperation("duplicate column name: x".into()).to_string()
    );
}
