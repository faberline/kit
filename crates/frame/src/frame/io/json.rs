//! JSON reader and writer for DataFrame.
//!
//! Uses workspace `serde_json` for parsing/serialization, converting between
//! `serde_json::Value` and the frame `Value` type.

use crate::frame::dataframe::DataFrame;
use crate::frame::error::{FrameError, Result};
use crate::frame::series::Series;
use crate::frame::value::Value;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// JSON orientation for serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum JsonOrient {
    /// `[{"col1": val1, "col2": val2}, ...]`. The column names of a table without rows are lost.
    #[default]
    Records,
    /// `{"col1": [val1, ...], "col2": [val2, ...]}`
    Columns,
    /// `[[val1, val2], [val3, val4]]`. The column names are lost: [`read_json_str`] names the
    /// columns `0`, `1` and so on.
    Values,
}

/// Options for JSON serialization.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct JsonOptions {
    /// Layout of the JSON output.
    pub orient: JsonOrient,
    /// If true, the output has line breaks and indents.
    pub pretty: bool,
}

impl JsonOptions {
    /// Return the default value. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::orient`].
    pub fn with_orient(mut self, orient: JsonOrient) -> Self {
        self.orient = orient;
        self
    }

    /// Set [`Self::pretty`].
    pub fn with_pretty(mut self, pretty: bool) -> Self {
        self.pretty = pretty;
        self
    }
}

impl Default for JsonOptions {
    fn default() -> Self {
        Self {
            orient: JsonOrient::Records,
            pretty: false,
        }
    }
}

// ============================================================================
// serde_json::Value <-> frame Value
// ============================================================================

fn from_json_value(jv: &serde_json::Value) -> Value {
    match jv {
        serde_json::Value::Null => Value::Null,
        serde_json::Value::Bool(b) => Value::Bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::Int(i)
            } else {
                // Without the `arbitrary_precision` feature, `as_f64` is always `Some`.
                Value::Float(n.as_f64().unwrap_or(f64::NAN))
            }
        }
        serde_json::Value::String(s) => Value::String(s.clone()),
        // Nested arrays/objects → stringify (no nested Value variants in frame)
        other => Value::String(serde_json::to_string(other).unwrap_or_default()),
    }
}

fn to_json_value(v: &Value) -> serde_json::Value {
    match v {
        Value::Null => serde_json::Value::Null,
        Value::Bool(b) => serde_json::Value::Bool(*b),
        Value::Int(i) => serde_json::Value::Number((*i).into()),
        Value::Float(f) => serde_json::Number::from_f64(*f)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        Value::String(s) => serde_json::Value::String(s.clone()),
    }
}

// ============================================================================
// Flatten nested objects with dot-notation
// ============================================================================

fn flatten_object(
    prefix: &str,
    obj: &serde_json::Map<String, serde_json::Value>,
    out: &mut Vec<(String, Value)>,
) {
    for (key, val) in obj {
        let full_key = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{}.{}", prefix, key)
        };
        match val {
            // An empty object has no name to make a column of, so it stays as the text `{}`.
            serde_json::Value::Object(nested) if !nested.is_empty() => {
                flatten_object(&full_key, nested, out)
            }
            _ => out.push((full_key, from_json_value(val))),
        }
    }
}

// ============================================================================
// Read
// ============================================================================

/// Read a JSON file into a DataFrame.
pub fn read_json<P: AsRef<Path>>(path: P) -> Result<DataFrame> {
    let content = fs::read_to_string(path).map_err(|e| FrameError::IoError(e.to_string()))?;
    read_json_str(&content)
}

/// Read a JSON string into a DataFrame.
///
/// A nested object gives one column for each value, with a dot between the names. A list and
/// an empty object give their JSON text, for example `[1,2]` and `{}`. When one object has the
/// same name twice, the last value counts, as in pandas.
///
/// A list of lists, as [`JsonOrient::Values`] writes it, gives the columns `0`, `1` and so on. A
/// short row gets Null at its end.
///
/// # Errors
///
/// Returns [`FrameError::InvalidOperation`] for text that is not JSON, for JSON that is not
/// a list of records, a list of lists or an object of columns, and for a record in which a nested name and
/// a name with a dot are the same, as in `{"a.b": 1, "a": {"b": 2}}`.
pub fn read_json_str(json: &str) -> Result<DataFrame> {
    // Editors on Windows write a byte order mark at the start of a file.
    let json = json.strip_prefix('\u{FEFF}').unwrap_or(json);
    let parsed: serde_json::Value =
        serde_json::from_str(json).map_err(|e| FrameError::InvalidOperation(e.to_string()))?;

    match &parsed {
        serde_json::Value::Array(arr) if arr.first().is_some_and(|row| row.is_array()) => {
            parse_rows(arr)
        }
        serde_json::Value::Array(arr) => parse_records_array(arr),
        serde_json::Value::Object(obj) => parse_columns_object(obj),
        _ => Err(FrameError::InvalidOperation(
            "JSON must be an array or object".into(),
        )),
    }
}

fn parse_records_array(arr: &[serde_json::Value]) -> Result<DataFrame> {
    if arr.is_empty() {
        return Ok(DataFrame::new());
    }

    let mut col_names: Vec<String> = Vec::new();
    let mut col_set = std::collections::HashSet::new();
    let mut flat_records: Vec<HashMap<String, Value>> = Vec::with_capacity(arr.len());

    for item in arr {
        let obj = item
            .as_object()
            .ok_or_else(|| FrameError::InvalidOperation("expected object in array".into()))?;

        let mut pairs = Vec::new();
        flatten_object("", obj, &mut pairs);

        let mut record = HashMap::new();
        for (key, val) in pairs {
            if col_set.insert(key.clone()) {
                col_names.push(key.clone());
            }
            if record.contains_key(&key) {
                return Err(FrameError::InvalidOperation(format!(
                    "a record has two values for the column {key:?}"
                )));
            }
            record.insert(key, val);
        }
        flat_records.push(record);
    }

    let columns: Vec<(&str, Series)> = col_names
        .iter()
        .map(|name| {
            let data: Vec<Value> = flat_records
                .iter()
                .map(|r| r.get(name).cloned().unwrap_or(Value::Null))
                .collect();
            (name.as_str(), Series::new(data))
        })
        .collect();

    DataFrame::from_columns(columns)
}

/// A table from a list of rows without column names.
fn parse_rows(arr: &[serde_json::Value]) -> Result<DataFrame> {
    let rows: Option<Vec<&Vec<serde_json::Value>>> = arr.iter().map(|row| row.as_array()).collect();
    let rows =
        rows.ok_or_else(|| FrameError::InvalidOperation("expected a list in each row".into()))?;
    let width = rows.iter().map(|row| row.len()).max().unwrap_or(0);
    let names: Vec<String> = (0..width).map(|i| i.to_string()).collect();
    let columns = names.iter().enumerate().map(|(i, name)| {
        let cells = rows.iter().map(|row| row.get(i));
        let data: Vec<Value> = cells
            .map(|cell| cell.map_or(Value::Null, from_json_value))
            .collect();
        (name.as_str(), Series::new(data))
    });
    DataFrame::from_columns(columns.collect())
}

fn parse_columns_object(obj: &serde_json::Map<String, serde_json::Value>) -> Result<DataFrame> {
    if obj.is_empty() {
        return Ok(DataFrame::new());
    }

    let mut columns = Vec::new();
    for (key, val) in obj {
        let arr = val
            .as_array()
            .ok_or_else(|| FrameError::InvalidOperation("expected array for column".into()))?;
        let data: Vec<Value> = arr.iter().map(from_json_value).collect();
        columns.push((key.as_str(), Series::new(data)));
    }

    DataFrame::from_columns(columns)
}

// ============================================================================
// Write
// ============================================================================

/// Write a DataFrame to a JSON string.
///
/// The row labels are not written. JSON has no NaN and no infinity. Both are written as
/// `null`, as in pandas, and read back as Null.
pub fn write_json_str(df: &DataFrame, options: &JsonOptions) -> Result<String> {
    let jv = match options.orient {
        JsonOrient::Records => build_records(df)?,
        JsonOrient::Columns => build_columns(df)?,
        JsonOrient::Values => build_values(df)?,
    };

    // `Display` of a `serde_json::Value` does not fail. `{:#}` is the pretty form.
    Ok(if options.pretty {
        format!("{jv:#}")
    } else {
        jv.to_string()
    })
}

/// Save a DataFrame as JSON to a file.
pub fn save_json<P: AsRef<Path>>(df: &DataFrame, path: P, options: &JsonOptions) -> Result<()> {
    let json = write_json_str(df, options)?;
    fs::write(path, json).map_err(|e| FrameError::IoError(e.to_string()))
}

fn build_records(df: &DataFrame) -> Result<serde_json::Value> {
    let mut records = Vec::with_capacity(df.nrows());
    for i in 0..df.nrows() {
        let mut obj = serde_json::Map::new();
        for col_name in df.columns() {
            let val = df
                .get(col_name)
                .and_then(|s| s.iloc(i).cloned())
                .unwrap_or(Value::Null);
            obj.insert(col_name.clone(), to_json_value(&val));
        }
        records.push(serde_json::Value::Object(obj));
    }
    Ok(serde_json::Value::Array(records))
}

fn build_columns(df: &DataFrame) -> Result<serde_json::Value> {
    let mut obj = serde_json::Map::new();
    for col_name in df.columns() {
        let col = df.get(col_name)?;
        let arr: Vec<serde_json::Value> = (0..col.len())
            .map(|i| to_json_value(&col.iloc(i).cloned().unwrap_or(Value::Null)))
            .collect();
        obj.insert(col_name.clone(), serde_json::Value::Array(arr));
    }
    Ok(serde_json::Value::Object(obj))
}

fn build_values(df: &DataFrame) -> Result<serde_json::Value> {
    let mut rows = Vec::with_capacity(df.nrows());
    for i in 0..df.nrows() {
        let row: Vec<serde_json::Value> = df
            .columns()
            .iter()
            .map(|name| {
                let val = df
                    .get(name)
                    .and_then(|s| s.iloc(i).cloned())
                    .unwrap_or(Value::Null);
                to_json_value(&val)
            })
            .collect();
        rows.push(serde_json::Value::Array(row));
    }
    Ok(serde_json::Value::Array(rows))
}

// ============================================================================
// DataFrame extension
// ============================================================================

impl DataFrame {
    /// Read from JSON file.
    pub fn read_json<P: AsRef<Path>>(path: P) -> Result<DataFrame> {
        read_json(path)
    }

    /// Read from JSON string.
    pub fn from_json(json: &str) -> Result<DataFrame> {
        read_json_str(json)
    }

    /// Write to JSON string.
    pub fn to_json(&self, options: &JsonOptions) -> Result<String> {
        write_json_str(self, options)
    }

    /// Save to JSON file.
    pub fn save_json<P: AsRef<Path>>(&self, path: P, options: &JsonOptions) -> Result<()> {
        save_json(self, path, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_values_layout_reads_back_without_the_names() {
        let df = DataFrame::from_columns(vec![
            ("a", Series::new(vec![1i64, 2])),
            ("b", Series::new(vec!["x", "y"])),
        ])
        .unwrap();
        let mut options = JsonOptions::new();
        options.orient = JsonOrient::Values;
        let back = read_json_str(&df.to_json(&options).unwrap()).unwrap();
        assert_eq!(back.columns(), ["0", "1"]);
        assert_eq!(
            back.get("0").unwrap().values(),
            &[Value::Int(1), Value::Int(2)]
        );
        assert_eq!(
            back.get("1").unwrap().values(),
            df.get("b").unwrap().values()
        );

        let short = read_json_str("[[1, 2], [3]]").unwrap();
        let want = [Value::Int(2), Value::Null];
        assert_eq!(short.get("1").unwrap().values(), &want);
        assert!(read_json_str("[[1], {\"a\": 1}]").is_err());
    }

    #[test]
    fn a_byte_order_mark_is_not_a_part_of_the_json() {
        let df = read_json_str("\u{FEFF}[{\"a\": 1}]").unwrap();
        assert_eq!(df.get("a").unwrap().values(), &[Value::Int(1)]);
    }

    /// The text of a float reads back as the same float (#1655).
    #[test]
    fn each_bit_of_a_float_survives_a_round_trip() {
        let mut seed = 3u64;
        let mut values = vec![4.285016202876846e91, 3.3401845055777433e226, 5e-324, 0.1];
        while values.len() < 5000 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let f = f64::from_bits(seed ^ (seed >> 29));
            if f.is_finite() {
                values.push(f);
            }
        }
        let df = DataFrame::from_columns(vec![("x", Series::new(values.clone()))]).unwrap();
        let json = df.to_json(&JsonOptions::new()).unwrap();
        let back = DataFrame::from_json(&json).unwrap();
        let back = back.get("x").unwrap().to_f64().unwrap();
        assert!(back
            .iter()
            .zip(&values)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn test_read_records() {
        let json = r#"[{"id": 1, "val": 10}, {"id": 2, "val": 20}]"#;
        let df = read_json_str(json).unwrap();
        assert_eq!(df.nrows(), 2);
        assert_eq!(df.ncols(), 2);
    }

    #[test]
    fn test_read_columns() {
        let json = r#"{"id": [1, 2, 3], "val": [10, 20, 30]}"#;
        let df = read_json_str(json).unwrap();
        assert_eq!(df.nrows(), 3);
        assert_eq!(df.ncols(), 2);
    }

    #[test]
    fn records_array_with_a_non_object_is_invalid_operation() {
        let result = read_json_str(r#"[{"id": 1}, 2]"#);
        assert!(
            matches!(&result, Err(FrameError::InvalidOperation(msg)) if msg == "expected object in array"),
            "{result:?}"
        );
    }

    #[test]
    fn columns_object_with_a_non_array_is_invalid_operation() {
        let result = read_json_str(r#"{"id": [1], "val": 2}"#);
        assert!(
            matches!(&result, Err(FrameError::InvalidOperation(msg)) if msg == "expected array for column"),
            "{result:?}"
        );
    }

    #[test]
    fn test_roundtrip_records() {
        let df = DataFrame::from_columns(vec![
            ("name", Series::new(vec!["Alice", "Bob"])),
            ("age", Series::new(vec![25, 30])),
        ])
        .unwrap();
        let json = write_json_str(&df, &JsonOptions::default()).unwrap();
        let df2 = read_json_str(&json).unwrap();
        assert_eq!(df2.nrows(), 2);
        assert_eq!(df2.ncols(), 2);
    }

    #[test]
    fn test_roundtrip_columns() {
        let df = DataFrame::from_columns(vec![("x", Series::new(vec![1.0, 2.0, 3.0]))]).unwrap();
        let opts = JsonOptions {
            orient: JsonOrient::Columns,
            pretty: false,
        };
        let json = write_json_str(&df, &opts).unwrap();
        let df2 = read_json_str(&json).unwrap();
        assert_eq!(df2.nrows(), 3);
    }

    #[test]
    fn test_empty() {
        assert!(read_json_str("[]").unwrap().is_empty());
        assert!(read_json_str("{}").unwrap().is_empty());
    }

    #[test]
    fn test_nulls() {
        let json = r#"[{"a": 1, "b": null}, {"a": null, "b": 2}]"#;
        let df = read_json_str(json).unwrap();
        assert!(df.get("b").unwrap().iloc(0).unwrap().is_null());
    }

    #[test]
    fn test_values_orient() {
        let df = DataFrame::from_columns(vec![
            ("a", Series::new(vec![1, 2])),
            ("b", Series::new(vec![3, 4])),
        ])
        .unwrap();
        let opts = JsonOptions {
            orient: JsonOrient::Values,
            pretty: false,
        };
        let json = write_json_str(&df, &opts).unwrap();
        assert!(json.starts_with("[["));
    }

    #[test]
    fn test_nested_flatten() {
        let json = r#"[{"meta": {"id": 1, "tag": "x"}, "val": 10}]"#;
        let df = read_json_str(json).unwrap();
        assert!(df.get("meta.id").is_ok());
        assert_eq!(df.get("meta.id").unwrap().iloc(0).unwrap(), &Value::Int(1));
    }

    #[test]
    fn two_values_for_one_column_of_a_record_are_an_error() {
        for json in [
            r#"[{"a.b": 1, "a": {"b": 2}}]"#,
            r#"[{"a": {"b": 2}, "a.b": 1}]"#,
            r#"[{"a": 1, "": {"a": 2}}]"#,
        ] {
            let error = read_json_str(json).unwrap_err().to_string();
            assert!(error.contains("two values for the column"), "{error}");
        }
    }

    #[test]
    fn test_deeply_nested() {
        let json = r#"[{"a": {"b": {"c": 42}}, "x": 1}]"#;
        let df = read_json_str(json).unwrap();
        assert_eq!(df.get("a.b.c").unwrap().iloc(0).unwrap(), &Value::Int(42));
    }

    #[test]
    fn test_read_bool_values() {
        let df = read_json_str(r#"[{"flag": true}, {"flag": false}]"#).unwrap();
        let col = df.get("flag").unwrap();
        assert_eq!(col.iloc(0).unwrap(), &Value::Bool(true));
        assert_eq!(col.iloc(1).unwrap(), &Value::Bool(false));
    }

    #[test]
    fn an_empty_nested_object_is_kept_as_text() {
        let df = read_json_str(r#"[{"a": {}}, {"a": {"b": 1}}]"#).unwrap();
        assert_eq!(df.columns(), ["a", "a.b"]);
        assert_eq!(df.get("a").unwrap().values(), ["{}".into(), Value::Null]);
        assert_eq!(df.get("a.b").unwrap().values(), [Value::Null, 1.into()]);
    }

    #[test]
    fn the_last_of_two_values_with_one_name_counts() {
        let df = read_json_str(r#"[{"a": 1, "a": 2}]"#).unwrap();
        assert_eq!(df.get("a").unwrap().values(), [Value::Int(2)]);
    }

    #[test]
    fn test_read_nested_array_is_stringified() {
        let df = read_json_str(r#"[{"tags": [1, 2]}]"#).unwrap();
        assert_eq!(
            df.get("tags").unwrap().iloc(0).unwrap(),
            &Value::String("[1,2]".to_string())
        );
    }

    #[test]
    fn test_read_scalar_json_is_error() {
        let err = read_json_str("42").unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid operation: JSON must be an array or object"
        );
    }

    #[test]
    fn test_write_null_and_bool_records() {
        let df = read_json_str(r#"[{"a": true, "b": null}, {"a": false, "b": 1}]"#).unwrap();
        let json = write_json_str(&df, &JsonOptions::default()).unwrap();
        assert_eq!(json, r#"[{"a":true,"b":null},{"a":false,"b":1}]"#);
    }

    #[test]
    fn test_write_pretty_records() {
        let df = DataFrame::from_columns(vec![("a", Series::new(vec![1]))]).unwrap();
        let opts = JsonOptions {
            orient: JsonOrient::Records,
            pretty: true,
        };
        let json = write_json_str(&df, &opts).unwrap();
        assert_eq!(json, "[\n  {\n    \"a\": 1\n  }\n]");
    }

    #[test]
    fn test_save_and_read_json_file_roundtrip() {
        let df = DataFrame::from_columns(vec![
            ("a", Series::new(vec![1, 2])),
            ("b", Series::new(vec!["x", "y"])),
        ])
        .unwrap();
        let file = tempfile::NamedTempFile::new().unwrap();
        df.save_json(file.path(), &JsonOptions::default()).unwrap();
        let text = std::fs::read_to_string(file.path()).unwrap();
        assert_eq!(text, r#"[{"a":1,"b":"x"},{"a":2,"b":"y"}]"#);
        let back = DataFrame::read_json(file.path()).unwrap();
        assert_eq!(back.nrows(), 2);
        assert_eq!(back.get("a").unwrap().iloc(1).unwrap(), &Value::Int(2));
        assert_eq!(
            back.get("b").unwrap().iloc(0).unwrap(),
            &Value::String("x".to_string())
        );
    }

    #[test]
    fn test_read_json_missing_file_is_io_error() {
        let dir = tempfile::tempdir().unwrap();
        let err = read_json(dir.path().join("missing.json")).unwrap_err();
        assert!(matches!(err, FrameError::IoError(_)));
    }

    #[test]
    fn test_save_json_unwritable_path_is_io_error() {
        let dir = tempfile::tempdir().unwrap();
        let df = DataFrame::from_columns(vec![("a", Series::new(vec![1]))]).unwrap();
        let err = save_json(&df, dir.path(), &JsonOptions::default()).unwrap_err();
        assert!(matches!(err, FrameError::IoError(_)));
    }

    #[test]
    fn test_from_json_and_to_json_wrappers() {
        let df = DataFrame::from_json(r#"{"a": [1, 2]}"#).unwrap();
        let opts = JsonOptions {
            orient: JsonOrient::Columns,
            pretty: false,
        };
        assert_eq!(df.to_json(&opts).unwrap(), r#"{"a":[1,2]}"#);
    }

    /// `docs/limits.md` states this limit.
    #[test]
    fn a_table_without_rows_keeps_its_names_only_as_columns() {
        let df = DataFrame::from_columns(vec![("a", Series::new(Vec::<f64>::new()))]).unwrap();
        for (orient, names) in [
            (JsonOrient::Records, 0),
            (JsonOrient::Values, 0),
            (JsonOrient::Columns, 1),
        ] {
            let json = df.to_json(&JsonOptions::new().with_orient(orient)).unwrap();
            assert_eq!(read_json_str(&json).unwrap().columns().len(), names);
        }
    }

    /// `docs/limits.md` states this limit.
    #[test]
    fn an_integer_outside_i64_reads_as_a_float() {
        let json = r#"{"a": [9223372036854775807, -9223372036854775808]}"#;
        let df = read_json_str(json).unwrap();
        assert_eq!(
            df.get("a").unwrap().values(),
            [Value::Int(i64::MAX), Value::Int(i64::MIN)]
        );
        let df =
            read_json_str(r#"{"a": [9223372036854775809], "b": ["9223372036854775809"]}"#).unwrap();
        assert_eq!(
            df.get("a").unwrap().values(),
            [Value::Float(9223372036854775808.0)]
        );
        assert_eq!(
            df.get("b").unwrap().values(),
            [Value::String("9223372036854775809".to_string())]
        );
    }
}
