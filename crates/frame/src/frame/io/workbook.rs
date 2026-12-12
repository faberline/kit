//! Workbook file: several named CSV sheets in one text file (kit format, not xlsx).
//!
//! Stores multiple DataFrames in a single file with sheet separators.
//!
//! File format:
//!   ---SHEET:name---
//!   `<CSV data>`
//!
//! A null cell is written as `null`. A sheet name must not hold a comma or a
//! line break; `to_string` and `save` return `FrameError::InvalidOperation` for it.
//!   ---SHEET:other_name---
//!   `<CSV data>`

use crate::frame::dataframe::DataFrame;
use crate::frame::error::{FrameError, Result};
use std::fs;
use std::path::Path;

const SHEET_PREFIX: &str = "---SHEET:";
const SHEET_SUFFIX: &str = "---";

/// A workbook containing multiple named sheets (DataFrames).
#[derive(Debug, Clone)]
pub struct Workbook {
    sheets: Vec<(String, DataFrame)>,
}

impl Workbook {
    /// Create an empty workbook.
    pub fn new() -> Self {
        Self { sheets: Vec::new() }
    }

    /// Add a sheet to the workbook.
    pub fn add_sheet(&mut self, name: &str, df: DataFrame) {
        // Replace if exists
        if let Some(pos) = self.sheets.iter().position(|(n, _)| n == name) {
            self.sheets[pos] = (name.to_string(), df);
        } else {
            self.sheets.push((name.to_string(), df));
        }
    }

    /// Get a sheet by name.
    pub fn get_sheet(&self, name: &str) -> Option<&DataFrame> {
        self.sheets
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, df)| df)
    }

    /// Get number of sheets.
    pub fn nsheets(&self) -> usize {
        self.sheets.len()
    }

    /// Get all sheet names.
    pub fn sheet_names(&self) -> Vec<&str> {
        self.sheets.iter().map(|(n, _)| n.as_str()).collect()
    }

    /// Iterate over sheets.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &DataFrame)> {
        self.sheets.iter().map(|(n, df)| (n.as_str(), df))
    }

    /// Write workbook to a multi-sheet CSV file.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        save_workbook(self, path)
    }

    /// Read workbook from a multi-sheet CSV file.
    ///
    /// # Errors
    ///
    /// Returns `FrameError::ShapeMismatch` for a row with more fields than the header, when an
    /// extra field is not empty.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        load_workbook(path)
    }

    /// Write to a string.
    pub fn to_string(&self) -> Result<String> {
        write_workbook_string(self)
    }

    /// Read from a string.
    ///
    /// # Errors
    ///
    /// Returns `FrameError::ShapeMismatch` for a row with more fields than the header, when an
    /// extra field is not empty.
    pub fn from_string(s: &str) -> Result<Self> {
        read_workbook_string(s)
    }
}

impl Default for Workbook {
    fn default() -> Self {
        Self::new()
    }
}

/// Write a workbook to a file.
pub fn save_workbook<P: AsRef<Path>>(wb: &Workbook, path: P) -> Result<()> {
    let content = write_workbook_string(wb)?;
    fs::write(path, content).map_err(|e| FrameError::IoError(e.to_string()))
}

/// Read a workbook from a file.
pub fn load_workbook<P: AsRef<Path>>(path: P) -> Result<Workbook> {
    let content = fs::read_to_string(path).map_err(|e| FrameError::IoError(e.to_string()))?;
    read_workbook_string(&content)
}

/// Write workbook to string.
fn write_workbook_string(wb: &Workbook) -> Result<String> {
    let mut output = String::new();

    for (name, df) in &wb.sheets {
        // The marker line is one unquoted field, so these characters would cut it.
        if name.contains([',', '\n', '\r']) {
            return Err(FrameError::InvalidOperation(format!(
                "sheet name {name:?} has a comma or a line break"
            )));
        }
        output.push_str(&format!("{}{}{}\n", SHEET_PREFIX, name, SHEET_SUFFIX));

        // Write header
        let header: Vec<String> = df.columns().iter().map(|c| quote_text(c)).collect();
        output.push_str(&header.join(","));
        output.push('\n');

        // Write data rows
        for i in 0..df.nrows() {
            let row: Vec<String> = df
                .columns()
                .iter()
                .map(|col| {
                    df.get(col)
                        .ok()
                        .and_then(|s| s.iloc(i).ok())
                        .map(format_value)
                        .unwrap_or_default()
                })
                .collect();
            output.push_str(&row.join(","));
            output.push('\n');
        }
    }

    Ok(output)
}

/// One field of a record. `quoted` is true when the text was inside quotes.
struct Field {
    text: String,
    quoted: bool,
}

/// Split text into records of fields. Quoted fields may hold the delimiter,
/// doubled quotes and line breaks.
/// A quoted field that is still open at the end of the text is an error, because it
/// would hold the rest of the sheets.
fn split_records(s: &str) -> Result<Vec<Vec<Field>>> {
    let mut records: Vec<Vec<Field>> = Vec::new();
    let mut fields: Vec<Field> = Vec::new();
    let mut text = String::new();
    let mut quoted = false;
    let mut in_quotes = false;
    let mut chars = s.chars().peekable();
    let mut pending = false;

    while let Some(c) = chars.next() {
        pending = true;
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    text.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                text.push(c);
            }
            continue;
        }
        match c {
            '"' if text.is_empty() && !quoted => {
                in_quotes = true;
                quoted = true;
            }
            ',' => {
                fields.push(Field {
                    text: std::mem::take(&mut text),
                    quoted,
                });
                quoted = false;
            }
            '\n' => {
                fields.push(Field {
                    text: std::mem::take(&mut text),
                    quoted,
                });
                quoted = false;
                records.push(std::mem::take(&mut fields));
                pending = false;
            }
            '\r' if chars.peek() == Some(&'\n') => {}
            _ => text.push(c),
        }
    }
    if in_quotes {
        return Err(FrameError::IoError(
            "unterminated quoted field: end of file inside a quoted field".to_string(),
        ));
    }
    if pending {
        fields.push(Field { text, quoted });
        records.push(fields);
    }
    Ok(records)
}

/// Read workbook from string.
fn read_workbook_string(s: &str) -> Result<Workbook> {
    // A byte order mark before the first marker would hide the first sheet.
    let s = s.strip_prefix('\u{FEFF}').unwrap_or(s);
    let mut wb = Workbook::new();
    let mut current_sheet: Option<String> = None;
    let mut current_records: Vec<Vec<Field>> = Vec::new();

    for record in split_records(s)? {
        let marker = match record.as_slice() {
            [f] if !f.quoted
                && f.text.starts_with(SHEET_PREFIX)
                && f.text.ends_with(SHEET_SUFFIX) =>
            {
                Some(f.text[SHEET_PREFIX.len()..f.text.len() - SHEET_SUFFIX.len()].to_string())
            }
            _ => None,
        };
        if let Some(name) = marker {
            // Save previous sheet
            if let Some(prev) = current_sheet.take() {
                let df = parse_records(&current_records)?;
                wb.add_sheet(&prev, df);
                current_records.clear();
            }
            current_sheet = Some(name);
        } else if current_sheet.is_some() {
            current_records.push(record);
        }
    }

    // Save last sheet
    if let Some(name) = current_sheet {
        let df = parse_records(&current_records)?;
        wb.add_sheet(&name, df);
    }

    Ok(wb)
}

/// Parse records into a DataFrame.
fn parse_records(records: &[Vec<Field>]) -> Result<DataFrame> {
    use crate::frame::series::Series;
    use crate::frame::value::Value;

    if records.is_empty() {
        return Ok(DataFrame::new());
    }

    // A header of one unquoted empty field is the line of a sheet with no columns.
    // A column named "" is written quoted, so the two differ.
    if records[0].len() == 1 && !records[0][0].quoted && records[0][0].text.is_empty() {
        return Ok(DataFrame::new());
    }

    // First record is the header
    let header: Vec<String> = records[0].iter().map(|f| f.text.clone()).collect();
    let mut columns: Vec<Vec<Value>> = vec![Vec::new(); header.len()];

    // Data rows
    for fields in &records[1..] {
        // A blank line is not a row.
        if fields.len() == 1 && !fields[0].quoted && fields[0].text.is_empty() {
            continue;
        }
        let has_text = |f: &Field| f.quoted || !f.text.trim().is_empty();
        if fields.iter().skip(header.len()).any(has_text) {
            return Err(FrameError::ShapeMismatch {
                expected: header.len(),
                actual: fields.len(),
            });
        }
        for (column, field) in columns.iter_mut().zip(fields) {
            column.push(parse_field(field));
        }
        // Pad missing columns
        for col in columns.iter_mut().skip(fields.len()) {
            col.push(Value::Null);
        }
    }

    let series_cols: Vec<(&str, Series)> = header
        .iter()
        .zip(columns)
        .map(|(name, data)| (name.as_str(), Series::new(data)))
        .collect();

    DataFrame::from_columns(series_cols)
}

/// Parse a single field value. A quoted field is always a string.
fn parse_field(field: &Field) -> crate::frame::value::Value {
    use crate::frame::value::Value;

    if field.quoted {
        return Value::String(field.text.clone());
    }
    let s = field.text.trim();
    if s.is_empty() || s == "null" {
        return Value::Null;
    }
    if let Ok(i) = s.parse::<i64>() {
        return Value::Int(i);
    }
    if let Ok(f) = s.parse::<f64>() {
        return Value::Float(f);
    }
    match s {
        "true" => Value::Bool(true),
        "false" => Value::Bool(false),
        // The spaces are a part of the text, as in `read_csv`.
        _ => Value::String(field.text.clone()),
    }
}

/// Quote text when a plain write would not read back as the same string.
fn quote_text(s: &str) -> String {
    let plain_reads_back = !s.is_empty()
        && s == s.trim()
        && !s.contains([',', '\n', '\r', '"'])
        && !s.starts_with(SHEET_PREFIX)
        && s != "null"
        && s != "true"
        && s != "false"
        && s.parse::<i64>().is_err()
        && s.parse::<f64>().is_err();
    if plain_reads_back {
        s.to_string()
    } else {
        format!("\"{}\"", s.replace('"', "\"\""))
    }
}

/// Format a value for CSV output.
fn format_value(v: &crate::frame::value::Value) -> String {
    use crate::frame::value::Value;
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) => format!("{f:?}"),
        Value::String(s) => quote_text(s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No sheet is lost in silence (#1651).
    #[test]
    fn an_open_quote_is_an_error_and_a_byte_order_mark_is_removed() {
        let text = "---SHEET:a---\nx\n1\n---SHEET:b---\ny\n2\n";
        let wb = Workbook::from_string(&format!("\u{FEFF}{text}")).unwrap();
        assert_eq!(wb.sheet_names(), ["a", "b"]);
        let open = text.replace("\n1\n", "\n\"1\n");
        assert!(matches!(
            Workbook::from_string(&open),
            Err(FrameError::IoError(_))
        ));
    }
    use crate::frame::series::Series;

    #[test]
    fn test_workbook_basic() {
        let mut wb = Workbook::new();
        let df1 = DataFrame::from_columns(vec![
            ("a", Series::new(vec![1, 2, 3])),
            ("b", Series::new(vec![4, 5, 6])),
        ])
        .unwrap();
        let df2 = DataFrame::from_columns(vec![("x", Series::new(vec![10.0, 20.0]))]).unwrap();

        wb.add_sheet("sheet1", df1);
        wb.add_sheet("sheet2", df2);

        assert_eq!(wb.nsheets(), 2);
        assert_eq!(wb.sheet_names(), vec!["sheet1", "sheet2"]);
        assert_eq!(wb.get_sheet("sheet1").unwrap().nrows(), 3);
        assert_eq!(wb.get_sheet("sheet2").unwrap().nrows(), 2);
    }

    #[test]
    fn test_workbook_roundtrip_string() {
        let mut wb = Workbook::new();
        wb.add_sheet(
            "data",
            DataFrame::from_columns(vec![
                ("name", Series::new(vec!["Alice", "Bob"])),
                ("age", Series::new(vec![25, 30])),
            ])
            .unwrap(),
        );
        wb.add_sheet(
            "scores",
            DataFrame::from_columns(vec![("score", Series::new(vec![95.5, 87.0, 92.3]))]).unwrap(),
        );

        let s = wb.to_string().unwrap();
        let wb2 = Workbook::from_string(&s).unwrap();

        assert_eq!(wb2.nsheets(), 2);
        assert_eq!(wb2.get_sheet("data").unwrap().nrows(), 2);
        assert_eq!(wb2.get_sheet("scores").unwrap().nrows(), 3);
    }

    #[test]
    fn test_workbook_file_roundtrip() {
        let mut wb = Workbook::new();
        wb.add_sheet(
            "test",
            DataFrame::from_columns(vec![("x", Series::new(vec![1, 2]))]).unwrap(),
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("workbook.csv");

        wb.save(&path).unwrap();
        let wb2 = Workbook::load(&path).unwrap();

        assert_eq!(wb2.nsheets(), 1);
        assert_eq!(wb2.get_sheet("test").unwrap().nrows(), 2);
    }

    #[test]
    fn test_workbook_replace_sheet() {
        let mut wb = Workbook::new();
        wb.add_sheet(
            "data",
            DataFrame::from_columns(vec![("a", Series::new(vec![1]))]).unwrap(),
        );
        wb.add_sheet(
            "data",
            DataFrame::from_columns(vec![("b", Series::new(vec![2, 3]))]).unwrap(),
        );

        assert_eq!(wb.nsheets(), 1);
        assert_eq!(wb.get_sheet("data").unwrap().nrows(), 2);
    }

    #[test]
    fn test_workbook_empty() {
        let wb = Workbook::new();
        assert_eq!(wb.nsheets(), 0);
        let s = wb.to_string().unwrap();
        assert!(s.is_empty());
    }

    #[test]
    fn format_and_parse_cover_each_value_kind() {
        use crate::frame::value::Value;

        let mut wb = Workbook::new();
        wb.add_sheet(
            "s",
            DataFrame::from_columns(vec![
                ("n", Series::new(vec![Value::Int(1), Value::Null])),
                (
                    "b",
                    Series::new(vec![Value::Bool(true), Value::Bool(false)]),
                ),
                ("f", Series::new(vec![Value::Float(1.5), Value::Float(2.5)])),
                (
                    "t",
                    Series::new(vec![
                        Value::String("x".into()),
                        Value::String("a\"b".into()),
                    ]),
                ),
            ])
            .unwrap(),
        );
        let text = wb.to_string().unwrap();
        assert_eq!(
            text,
            "---SHEET:s---\nn,b,f,t\n1,true,1.5,x\nnull,false,2.5,\"a\"\"b\"\n"
        );

        let back = Workbook::from_string("---SHEET:s---\nn,b\nnull,true\n").unwrap();
        let df = back.get_sheet("s").unwrap();
        assert_eq!(df.get("n").unwrap().values(), &[Value::Null]);
        assert_eq!(df.get("b").unwrap().values(), &[Value::Bool(true)]);
    }

    #[test]
    fn text_without_sheet_marker_has_no_sheets() {
        let wb = Workbook::from_string("a,b\n1,2\n").unwrap();
        assert_eq!(wb.nsheets(), 0);
    }

    #[test]
    fn save_into_missing_directory_and_load_missing_file_are_io_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("no_dir").join("wb.csv");
        let saved = Workbook::new().save(&path);
        assert!(matches!(saved, Err(FrameError::IoError(_))), "{saved:?}");
        let loaded = Workbook::load(&path);
        assert!(matches!(loaded, Err(FrameError::IoError(_))), "{loaded:?}");
    }

    #[test]
    fn test_workbook_iter() {
        let mut wb = Workbook::new();
        wb.add_sheet(
            "a",
            DataFrame::from_columns(vec![("x", Series::new(vec![1]))]).unwrap(),
        );
        wb.add_sheet(
            "b",
            DataFrame::from_columns(vec![("y", Series::new(vec![2]))]).unwrap(),
        );

        let names: Vec<&str> = wb.iter().map(|(n, _)| n).collect();
        assert_eq!(names, vec!["a", "b"]);
    }

    #[test]
    fn round_trip_keeps_delimiter_quote_newline_and_look_alike_text() {
        use crate::frame::value::Value;

        let strings = [
            "a,b",
            "say \"hi\"",
            "line1\nline2",
            "crlf\r\nend",
            "007",
            "true",
            "null",
            "1.5",
            "",
            "  padded  ",
            "---SHEET:fake---",
            "plain",
        ];
        let col: Vec<Value> = strings.iter().map(|s| Value::String((*s).into())).collect();
        let mut wb = Workbook::new();
        wb.add_sheet(
            "s",
            DataFrame::from_columns(vec![
                ("na,me", Series::new(col.clone())),
                ("f", Series::new(vec![Value::Float(1.0); strings.len()])),
            ])
            .unwrap(),
        );
        let back = Workbook::from_string(&wb.to_string().unwrap()).unwrap();
        let df = back.get_sheet("s").unwrap();
        assert_eq!(df.get("na,me").unwrap().values(), col.as_slice());
        assert_eq!(df.get("f").unwrap().values()[0], Value::Float(1.0));
    }

    #[test]
    fn crlf_input_and_blank_lines_read_back() {
        use crate::frame::value::Value;

        let crlf = Workbook::from_string("---SHEET:s---\r\na,b\r\n1,2\r\n\r\n3\r\n").unwrap();
        let df = crlf.get_sheet("s").unwrap();
        assert_eq!(
            df.get("a").unwrap().values(),
            &[Value::Int(1), Value::Int(3)]
        );
        assert_eq!(df.get("b").unwrap().values(), &[Value::Int(2), Value::Null]);
    }

    #[test]
    fn last_record_without_line_break_is_read() {
        use crate::frame::value::Value;

        let wb = Workbook::from_string("---SHEET:s---\na\n\"x\"").unwrap();
        let df = wb.get_sheet("s").unwrap();
        assert_eq!(df.get("a").unwrap().values(), &[Value::String("x".into())]);
    }

    #[test]
    fn a_sheet_with_no_columns_round_trips_and_differs_from_a_column_named_empty() {
        use crate::frame::value::Value;

        let mut wb = Workbook::new();
        wb.add_sheet("none", DataFrame::new());
        wb.add_sheet(
            "blank",
            DataFrame::from_columns(vec![("", Series::new(vec![Value::Int(1)]))]).unwrap(),
        );
        let back = Workbook::from_string(&wb.to_string().unwrap()).unwrap();
        let none = back.get_sheet("none").unwrap();
        assert_eq!(none.ncols(), 0);
        assert_eq!(none.nrows(), 0);
        let blank = back.get_sheet("blank").unwrap();
        assert_eq!(blank.ncols(), 1);
        assert_eq!(blank.get("").unwrap().values(), &[Value::Int(1)]);
    }

    #[test]
    fn a_row_longer_than_the_header_is_an_error() {
        let error = Workbook::from_string("---SHEET:s---\na\n1,2\n").unwrap_err();
        assert!(matches!(
            error,
            FrameError::ShapeMismatch {
                expected: 1,
                actual: 2
            }
        ));
        // A delimiter at the end of a line adds no value.
        let wb = Workbook::from_string("---SHEET:s---\na\n1,\n").unwrap();
        assert_eq!(wb.get_sheet("s").unwrap().shape(), (1, 1));
    }

    #[test]
    fn spaces_around_a_text_stay() {
        use crate::frame::value::Value;
        let wb = Workbook::from_string("---SHEET:s---\na,b\n x , 1 \n").unwrap();
        let df = wb.get_sheet("s").unwrap();
        let cell = |name: &str| df.get(name).unwrap().iloc(0).unwrap().clone();
        assert_eq!(cell("a"), Value::String(" x ".into()));
        assert_eq!(cell("b"), Value::Int(1));
    }

    #[test]
    fn an_unquoted_false_reads_back_as_a_bool() {
        use crate::frame::value::Value;

        let wb = Workbook::from_string("---SHEET:s---\nb\nfalse\n").unwrap();
        let df = wb.get_sheet("s").unwrap();
        assert_eq!(df.get("b").unwrap().values(), &[Value::Bool(false)]);
    }

    #[test]
    fn a_sheet_marker_with_no_lines_after_it_is_a_sheet_with_no_columns() {
        let wb = Workbook::from_string("---SHEET:s---\n").unwrap();
        let df = wb.get_sheet("s").unwrap();
        assert_eq!(df.ncols(), 0);
        assert_eq!(df.nrows(), 0);
    }
}
