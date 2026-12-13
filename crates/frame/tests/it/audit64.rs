//! Findings of audit round 64 (#1709).

use frame::frame::io::{read_csv, read_csv_with_options, write_csv_with_options, CsvOptions};
use frame::frame::{DataFrame, FrameError, Index, JoinType, Series, Value, Workbook};

fn read(text: &str, options: CsvOptions) -> DataFrame {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.csv");
    std::fs::write(&path, text).unwrap();
    read_csv_with_options(path, options).unwrap()
}

/// The text that `write_csv_with_options` writes and the frame that reads back.
fn round_trip(df: &DataFrame, options: CsvOptions) -> (String, DataFrame) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.csv");
    write_csv_with_options(df, &path, options.clone()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    (text, read_csv_with_options(path, options).unwrap())
}

fn frame(columns: Vec<(&str, Vec<Value>)>) -> DataFrame {
    let columns = columns
        .into_iter()
        .map(|(name, values)| (name, Series::new(values)))
        .collect();
    DataFrame::from_columns(columns).unwrap()
}

fn values(df: &DataFrame, column: &str) -> Vec<Value> {
    df.get(column).unwrap().values().to_vec()
}

fn int(v: i64) -> Value {
    Value::Int(v)
}

fn text(v: &str) -> Value {
    Value::String(v.to_string())
}

#[test]
fn a_lone_cr_ends_a_csv_record() {
    for input in [
        "a,b\r1,2\r3,4\r",
        "a,b\r1,2\r3,4",
        "a,b\r\n1,2\r3,4\n",
        "\ra,b\r\r1,2\r3,4\r\r",
    ] {
        let df = read(input, CsvOptions::default());
        assert_eq!(df.shape(), (2, 2), "{input:?}");
        assert_eq!(values(&df, "a"), [int(1), int(3)], "{input:?}");
        assert_eq!(values(&df, "b"), [int(2), int(4)], "{input:?}");
    }
    // A CR inside quotes is text.
    let df = read("a,b\r\"x\ry\",2\r", CsvOptions::default());
    assert_eq!(values(&df, "a"), [text("x\ry")]);
    // A CR that is the delimiter does not end a record.
    let df = read("a\rb\r\n1\r2\n", CsvOptions::new().with_delimiter('\r'));
    assert_eq!(df.columns(), ["a", "b"]);
    assert_eq!(df.shape(), (1, 2));
}

#[test]
fn a_lone_cr_ends_a_workbook_record() {
    let wb = Workbook::from_string("---SHEET:s---\ra,b\r1,\"x\ry\"\r").unwrap();
    let df = wb.get_sheet("s").unwrap();
    assert_eq!(df.shape(), (1, 2));
    assert_eq!(values(df, "a"), [int(1)]);
    assert_eq!(values(df, "b"), [text("x\ry")]);
}

#[test]
fn a_column_without_a_value_reads_back_as_nulls() {
    let df = frame(vec![("n", vec![Value::Null, Value::Null])]);
    for has_header in [true, false] {
        let (_, back) = round_trip(&df, CsvOptions::new().with_has_header(has_header));
        let name = if has_header { "n" } else { "col_0" };
        assert_eq!(values(&back, name), [Value::Null, Value::Null]);
    }
    let nan = frame(vec![(
        "n",
        vec![Value::Null, Value::Float(f64::NAN), Value::Null],
    )]);
    let (_, back) = round_trip(&nan, CsvOptions::default());
    assert_eq!(values(&back, "n"), [Value::Null, Value::Null, Value::Null]);
}

#[test]
fn a_delimiter_inside_nan_keeps_the_quoted_empty_field() {
    let df = frame(vec![("n", vec![Value::Null])]);
    for options in [
        CsvOptions::new().with_delimiter('a'),
        CsvOptions::new().with_quote('N'),
    ] {
        let (written, back) = round_trip(&df, options.clone());
        let quote = options.quote;
        assert!(
            written.ends_with(&format!("\n{quote}{quote}\n")),
            "{written}"
        );
        assert_eq!(back.shape(), (1, 1));
    }
}

#[test]
fn the_workbook_reads_quotes_as_read_csv_does() {
    for input in [
        "a,b\n1, \"x,y\"\n",
        "a,b\n\"1\" ,x\n",
        "a,b\n  \"x\ny\"  ,2\n",
        "a,b\n\"p\"q\"r\",2\n",
    ] {
        let wb = Workbook::from_string(&format!("---SHEET:s---\n{input}")).unwrap();
        let sheet = wb.get_sheet("s").unwrap();
        let csv = read(input, CsvOptions::default());
        for name in ["a", "b"] {
            assert_eq!(values(sheet, name), values(&csv, name), "{input:?}");
        }
    }
    let wb = Workbook::from_string("---SHEET:s---\na,b\n1, \"x,y\"\n").unwrap();
    assert_eq!(values(wb.get_sheet("s").unwrap(), "b"), [text("x,y")]);
}

#[test]
fn insert_after_the_drop_of_the_only_column_keeps_the_row_labels() {
    let index = Index::String(vec!["x".into(), "y".into(), "z".into()]);
    let labelled = Series::with_index(vec![1, 2, 3], index).unwrap();
    let mut df = DataFrame::from_columns(vec![("a", Series::new(vec![1, 2, 3]))]).unwrap();
    df = df.iloc(&[2, 0, 1]).unwrap();
    df.drop("a").unwrap();
    assert!(matches!(
        df.insert("b", Series::new(vec![1, 2])),
        Err(FrameError::ShapeMismatch {
            expected: 3,
            actual: 2
        })
    ));
    df.insert("b", labelled).unwrap();
    assert_eq!(
        df.get("b").unwrap().index().to_values(),
        [int(2), int(0), int(1)]
    );
}

#[test]
fn concat_with_a_frame_without_rows_keeps_the_labels() {
    let mut words = DataFrame::from_columns(vec![("v", Series::new(vec![1, 2]))]).unwrap();
    words
        .set_index(Index::String(vec!["x".into(), "y".into()]))
        .unwrap();
    let mut numbers = words.clone();
    numbers.set_index(Index::Int(vec![7, 5])).unwrap();
    for (full, other) in [(&words, &numbers), (&numbers, &words)] {
        let want = full.get("v").unwrap().index().to_values();
        let empty = other.head(0).unwrap();
        for inputs in [[full, &empty], [&empty, full]] {
            let out = DataFrame::concat(&inputs).unwrap();
            assert_eq!(out.get("v").unwrap().index().to_values(), want);
        }
    }
    let empty = words.head(0).unwrap();
    let out = DataFrame::concat(&[&empty, &empty]).unwrap();
    assert_eq!(out.shape(), (0, 1));
}

#[test]
fn a_join_of_a_text_key_with_a_number_key_is_an_error() {
    let numbers = [
        vec![int(1), int(2)],
        vec![Value::Float(1.0), Value::Null],
        vec![Value::Bool(true), Value::Bool(false)],
    ];
    let words = frame(vec![
        ("k", vec![text("1"), Value::Null]),
        ("j", vec![int(0), int(0)]),
    ]);
    for key in numbers {
        let other = frame(vec![("k", key), ("j", vec![int(0), int(0)])]);
        for how in [
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Outer,
        ] {
            for on in [&["k"][..], &["j", "k"][..]] {
                for (l, r) in [(&words, &other), (&other, &words)] {
                    let result = l.join(r, on, how);
                    assert!(
                        matches!(&result, Err(FrameError::TypeMismatch(m)) if m.contains("\"k\"")),
                        "{result:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_join_of_a_key_without_values_or_with_mixed_values_is_no_error() {
    let words = frame(vec![("k", vec![text("a")])]);
    for key in [
        vec![],
        vec![Value::Null],
        vec![Value::Float(f64::NAN)],
        vec![int(1), text("a")],
    ] {
        let other = frame(vec![("k", key)]);
        words.join(&other, &["k"], JoinType::Outer).unwrap();
        other.join(&words, &["k"], JoinType::Outer).unwrap();
    }
}

#[test]
fn empty_header_names_are_unnamed_by_position() {
    let df = read("a,b,,\n1,2,3,4\n", CsvOptions::default());
    assert_eq!(df.columns(), ["a", "b", "Unnamed: 2", "Unnamed: 3"]);
    let df = read(",a, \n1,2,3\n", CsvOptions::default());
    assert_eq!(df.columns(), ["Unnamed: 0", "a", "Unnamed: 2"]);
    // A quoted empty name is the name "", as `write_csv` writes it.
    let df = read("\"\",a\n1,2\n", CsvOptions::default());
    assert_eq!(df.columns(), ["", "a"]);
    // A name that the header already has gets a number.
    let df = read(",Unnamed: 0,Unnamed: 0.1\n1,2,3\n", CsvOptions::default());
    assert_eq!(df.columns(), ["Unnamed: 0.2", "Unnamed: 0", "Unnamed: 0.1"]);
}

#[test]
fn round_and_clip_keep_a_bool() {
    let column = vec![Value::Bool(true), Value::Bool(false), Value::Null];
    let s = Series::new(column.clone());
    assert_eq!(s.round(2).values(), column);
    assert_eq!(s.clip(0.0, 1.0).values(), column);
}

#[test]
fn a_number_that_holds_the_delimiter_is_quoted() {
    let df = frame(vec![
        ("f", vec![Value::Float(1.5), Value::Float(-2.5)]),
        ("b", vec![Value::Bool(true), Value::Bool(false)]),
        ("i", vec![int(12), int(-3)]),
    ]);
    for delimiter in ['.', '1', '-', 'r', '5'] {
        let options = CsvOptions::new().with_delimiter(delimiter);
        let (written, back) = round_trip(&df, options);
        assert_eq!(back.shape(), (2, 3), "{delimiter:?}: {written}");
        for name in df.columns() {
            for (got, want) in values(&back, name).iter().zip(values(&df, name)) {
                // A field that holds the delimiter is quoted, so it reads back as text.
                let as_written = match &want {
                    Value::Float(f) => format!("{f:?}"),
                    other => other.to_string(),
                };
                assert!(
                    *got == want || *got == text(&as_written),
                    "{delimiter:?}: {got:?} for {want:?} in {written}"
                );
            }
        }
    }
    let (written, _) = round_trip(&df, CsvOptions::new().with_delimiter('.'));
    assert_eq!(written, "f.b.i\n\"1.5\".true.12\n\"-2.5\".false.-3\n");
}

#[test]
fn read_csv_reads_a_cr_only_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cr.csv");
    std::fs::write(&path, "a\r1\r\r3\r").unwrap();
    let df = read_csv(path).unwrap();
    assert_eq!(values(&df, "a"), [int(1), Value::Null, int(3)]);
}
