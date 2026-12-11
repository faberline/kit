//! A one-column frame with leading nulls keeps its rows through a CSV round trip with no header.

use frame::frame::io::{read_csv_with_options, write_csv_with_options, CsvOptions};
use frame::frame::{DataFrame, Series, Value};

#[test]
fn leading_nulls_survive_a_round_trip_without_header() {
    for values in [
        vec![Value::Null, Value::Int(1)],
        vec![Value::Null, Value::Null, Value::Int(1)],
    ] {
        let path = std::env::temp_dir().join(format!(
            "kit_csv_null_no_header_{}_{}.tmp",
            values.len(),
            std::process::id()
        ));
        let df = DataFrame::from_columns(vec![("a", Series::new(values.clone()))]).unwrap();
        let options = CsvOptions::new().with_has_header(false);
        write_csv_with_options(&df, &path, options.clone()).unwrap();
        let back = read_csv_with_options(&path, options).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(back.nrows(), values.len());
        let col = back.get("col_0").unwrap();
        assert_eq!(col.values(), values);
    }
}
