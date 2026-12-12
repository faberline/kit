//! `read_csv` reads the text `NaN` as `Null`, as pandas does, so every statistic skips it.

use frame::frame::io::read_csv;
use frame::frame::Value;

#[test]
fn nan_text_is_null() {
    let path = std::env::temp_dir().join(format!("kit_csv_nan_is_null_{}.tmp", std::process::id()));
    std::fs::write(&path, "a,g\n1,x\nNaN,x\n3,x\nnan,x\n").unwrap();
    let df = read_csv(&path).unwrap();
    std::fs::remove_file(&path).unwrap();

    let a = df.get("a").unwrap();
    assert_eq!(
        a.values(),
        &[Value::Int(1), Value::Null, Value::Int(3), Value::Null]
    );
    assert_eq!(a.mean().unwrap(), 2.0);
    let missing = a.isna();
    let count = missing.iter().filter(|m| **m).count();
    assert_eq!(count, 2);
    assert_eq!(df.dropna().unwrap().shape().0, 2);
}

#[test]
fn unquoted_nan_in_a_text_column_is_null() {
    let path = std::env::temp_dir().join(format!("kit_csv_nan_text_{}.tmp", std::process::id()));
    std::fs::write(&path, "c\na\nNaN\n\"NaN\"\n-nan\n").unwrap();
    let df = read_csv(&path).unwrap();
    std::fs::remove_file(&path).unwrap();

    let c = df.get("c").unwrap();
    assert_eq!(
        c.values(),
        &[
            Value::String("a".into()),
            Value::Null,
            Value::String("NaN".into()),
            Value::Null
        ]
    );
    assert_eq!(c.isna(), vec![false, true, false, true]);
}

/// `Nan` is a name, for example of a province. pandas 2.2 gives
/// `['Nan', 'NAN', nan]` and `['1', 'Nan']` for these columns (#1688).
#[test]
fn another_case_of_nan_is_text() {
    let path = std::env::temp_dir().join(format!("kit_csv_nan_case_{}.tmp", std::process::id()));
    std::fs::write(&path, "c,n\nNan,1\nNAN,Nan\nnan,2\n").unwrap();
    let df = read_csv(&path).unwrap();
    df.to_csv(&path).unwrap();
    let again = read_csv(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let text = |s: &str| Value::String(s.into());
    for df in [df, again] {
        assert_eq!(
            df.get("c").unwrap().values(),
            [text("Nan"), text("NAN"), Value::Null]
        );
        assert_eq!(
            df.get("n").unwrap().values(),
            [text("1"), text("Nan"), text("2")]
        );
    }
}
