//! CSV rows whose field count differs from the header: a short row and a long row are errors.

use frame::frame::io::{read_csv, read_csv_with_options, CsvOptions};
use frame::frame::{FrameError, Value};

/// A unique path in the temporary directory, one per test name.
fn temp_file(test: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "kit_csv_short_row_{}_{}.tmp",
        test,
        std::process::id()
    ))
}

#[test]
fn short_row_is_shape_mismatch() {
    let path = temp_file("short_row_is_shape_mismatch");
    std::fs::write(&path, "a,b,c\n1,2\n").unwrap();
    let result = read_csv(&path);
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(
        result,
        Err(FrameError::ShapeMismatch {
            expected: 1,
            actual: 0
        })
    ));
}

#[test]
fn short_row_after_a_full_row_is_shape_mismatch() {
    let path = temp_file("short_row_after_a_full_row_is_shape_mismatch");
    std::fs::write(&path, "a,b,c\n1,2,3\n4,5\n").unwrap();
    let result = read_csv(&path);
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(
        result,
        Err(FrameError::ShapeMismatch {
            expected: 2,
            actual: 1
        })
    ));
}

#[test]
fn short_row_without_header_is_not_padded() {
    let path = temp_file("short_row_without_header_is_not_padded");
    std::fs::write(&path, "1,2,3\n4,5\n").unwrap();
    let options = CsvOptions::new().with_has_header(false);
    let result = read_csv_with_options(&path, options);
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(
        result,
        Err(FrameError::ShapeMismatch {
            expected: 2,
            actual: 1
        })
    ));
}

/// pandas: `ParserError: Expected 2 fields in line 3, saw 3`.
#[test]
fn long_row_is_shape_mismatch() {
    let path = temp_file("long_row_is_shape_mismatch");
    for text in ["a,b\n1,2\n1,2,3\n", "a,b\n1,2,\"\"\n", "a,b\n1,2,,x\n"] {
        std::fs::write(&path, text).unwrap();
        let error = read_csv(&path).unwrap_err();
        assert!(
            matches!(error, FrameError::ShapeMismatch { expected: 2, actual } if actual > 2),
            "{text:?}: {error}"
        );
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn empty_fields_after_the_last_column_are_dropped() {
    let path = temp_file("empty_fields_after_the_last_column");
    std::fs::write(&path, "a,b\n1,2,\n3,4, ,\n5,6\n").unwrap();
    let df = read_csv(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(df.shape(), (3, 2));
    assert_eq!(df.get("b").unwrap().to_i64().unwrap(), [2, 4, 6]);
}

/// pandas keeps the spaces of a text and reads a number with spaces around it.
#[test]
fn spaces_around_a_text_stay_and_spaces_around_a_number_do_not() {
    let path = temp_file("spaces_around_a_text");
    std::fs::write(
        &path,
        "t, n ,b\n lead, 4 , true\ntrail ,5, false\n 7 , , \n",
    )
    .unwrap();
    let df = read_csv(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(df.columns(), ["t", "n", "b"]);
    let text = |s: &str| Value::String(s.into());
    let t = df.get("t").unwrap();
    assert_eq!(t.values(), [text(" lead"), text("trail "), text(" 7 ")]);
    let n = df.get("n").unwrap();
    assert_eq!(n.values(), [Value::Int(4), Value::Int(5), Value::Null]);
    let b = df.get("b").unwrap();
    let expected = [Value::Bool(true), Value::Bool(false), Value::Null];
    assert_eq!(b.values(), expected);
}

#[test]
fn blank_line_is_shape_mismatch_when_blank_lines_are_not_skipped() {
    let path = temp_file("blank_line_is_shape_mismatch");
    std::fs::write(&path, "a,b\n1,2\n\n3,4\n").unwrap();
    let options = CsvOptions::new().with_skip_blank_lines(false);
    let result = read_csv_with_options(&path, options);
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(result, Err(FrameError::ShapeMismatch { .. })));
}

#[test]
fn leading_blank_line_without_header_is_shape_mismatch_when_blank_lines_are_not_skipped() {
    let path = temp_file("leading_blank_no_header");
    std::fs::write(&path, "\n1,2\n3,4\n").unwrap();
    let options = CsvOptions::new()
        .with_has_header(false)
        .with_skip_blank_lines(false);
    let result = read_csv_with_options(&path, options);
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(result, Err(FrameError::ShapeMismatch { .. })));
}

#[test]
fn leading_blank_line_in_a_one_column_file_without_header_is_a_null_row() {
    let path = temp_file("leading_blank_one_column");
    std::fs::write(&path, "\n1\n3\n").unwrap();
    let options = CsvOptions::new()
        .with_has_header(false)
        .with_skip_blank_lines(false);
    let result = read_csv_with_options(&path, options);
    std::fs::remove_file(&path).unwrap();
    let df = result.unwrap();
    assert_eq!(df.shape(), (3, 1));
    assert!(matches!(
        df.get("col_0").unwrap().values(),
        [Value::Null, Value::Int(1), Value::Int(3)]
    ));
}
