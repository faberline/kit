//! A workbook that is saved to text and loaded again has the same sheets, names and rows.

use frame::frame::io::workbook::Workbook;
use frame::frame::{DataFrame, FrameError, Series, Value};

#[test]
fn null_cell_of_a_one_column_sheet_survives() {
    let df = DataFrame::from_columns(vec![(
        "a",
        Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]),
    )])
    .unwrap();
    let mut wb = Workbook::new();
    wb.add_sheet("s", df);
    let back = Workbook::from_string(&wb.to_string().unwrap()).unwrap();
    let sheet = back.get_sheet("s").unwrap();
    assert_eq!(sheet.nrows(), 3);
    let col = sheet.get("a").unwrap();
    assert_eq!(*col.iloc(0).unwrap(), Value::Int(1));
    assert_eq!(*col.iloc(1).unwrap(), Value::Null);
    assert_eq!(*col.iloc(2).unwrap(), Value::Int(3));
}

#[test]
fn sheet_name_with_a_comma_or_a_line_break_is_an_error() {
    for name in ["Q1,Q2", "a\nb", "a\rb"] {
        let df = DataFrame::from_columns(vec![("a", Series::new(vec![1]))]).unwrap();
        let mut wb = Workbook::new();
        wb.add_sheet(name, df);
        let err = wb.to_string().unwrap_err();
        assert!(matches!(err, FrameError::InvalidOperation(_)), "{name:?}");
    }
}
