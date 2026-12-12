//! Workbook file: several named CSV sheets in one text file (kit format, not xlsx).
//!
//! Stores multiple DataFrames in a single file with sheet separators.
//!
//! File format:
//!   ---SHEET:name---
//!   `<CSV data>`
//!   ---SHEET:other_name---
//!   `<CSV data>`
//!
//! A null cell is written as `null`. A sheet name must not hold a comma or a
//! line break; `to_string` and `save` return `FrameError::InvalidOperation` for it.
//! The reader refuses two sheets with one name, and data before the first sheet.
//! It gives a column its type with the rules of `read_csv`. A row with fewer fields than
//! the header gets null cells.

use super::csv::{infer_column, parse_value, Cell};
use crate::frame::dataframe::DataFrame;
use crate::frame::error::{FrameError, Result};
use crate::frame::series::Series;
use crate::frame::value::Value;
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
    /// Returns `FrameError::InvalidOperation` for two sheets with one name, and for data before
    /// the first sheet.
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
    /// Returns `FrameError::InvalidOperation` for two sheets with one name, and for data before
    /// the first sheet.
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

/// Split text into records of fields. Quoted fields may hold the delimiter,
/// doubled quotes and line breaks.
/// A quoted field that is still open at the end of the text is an error, because it
/// would hold the rest of the sheets.
fn split_records(s: &str) -> Result<Vec<Vec<Cell>>> {
    let mut records: Vec<Vec<Cell>> = Vec::new();
    let mut fields: Vec<Cell> = Vec::new();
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
                fields.push(Cell {
                    text: std::mem::take(&mut text),
                    quoted,
                });
                quoted = false;
            }
            '\n' => {
                fields.push(Cell {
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
        fields.push(Cell { text, quoted });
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
    let mut current_records: Vec<Vec<Cell>> = Vec::new();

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
            if current_sheet.as_ref() == Some(&name) || wb.get_sheet(&name).is_some() {
                return Err(FrameError::InvalidOperation(format!(
                    "more than one sheet has the name {name:?}"
                )));
            }
            // Save previous sheet
            if let Some(prev) = current_sheet.take() {
                let df = parse_records(std::mem::take(&mut current_records))?;
                wb.add_sheet(&prev, df);
            }
            current_sheet = Some(name);
        } else if current_sheet.is_some() {
            current_records.push(record);
        } else if !is_blank(&record) {
            return Err(FrameError::InvalidOperation(format!(
                "the file has data before the first {SHEET_PREFIX}name{SHEET_SUFFIX} line"
            )));
        }
    }

    // Save last sheet
    if let Some(name) = current_sheet {
        let df = parse_records(current_records)?;
        wb.add_sheet(&name, df);
    }

    Ok(wb)
}

/// True for a blank line: one unquoted field without text.
fn is_blank(record: &[Cell]) -> bool {
    matches!(record, [cell] if !cell.quoted && cell.value().is_empty())
}

/// Parse records into a DataFrame. The types of the columns and the spaces around a field
/// follow the rules of `read_csv`.
fn parse_records(records: Vec<Vec<Cell>>) -> Result<DataFrame> {
    // A blank line is not a row. A sheet with no columns has only a blank line. A column
    // named "" is written quoted, so the two differ.
    let mut records = records.into_iter().filter(|record| !is_blank(record));
    let header: Vec<String> = records
        .next()
        .unwrap_or_default()
        .iter()
        .map(|cell| cell.value().to_string())
        .collect();
    let mut columns: Vec<Vec<Cell>> = vec![Vec::new(); header.len()];

    for mut fields in records {
        let has_text = |cell: &Cell| cell.quoted || !cell.value().is_empty();
        if fields.iter().skip(header.len()).any(has_text) {
            return Err(FrameError::ShapeMismatch {
                expected: header.len(),
                actual: fields.len(),
            });
        }
        // A short row gets null cells.
        let empty = Cell {
            text: String::new(),
            quoted: false,
        };
        fields.resize(header.len(), empty);
        for (column, field) in columns.iter_mut().zip(fields) {
            column.push(field);
        }
    }

    let series: Vec<(&str, Series)> = header
        .iter()
        .zip(columns)
        .map(|(name, cells)| (name.as_str(), Series::new(parse_column(cells))))
        .collect();
    DataFrame::from_columns(series)
}

/// Give one column its values with the rules of `read_csv`, and two more: an unquoted `null`
/// is null, and an unquoted `NaN` in a column of numbers is a NaN, because the writer keeps
/// the two apart.
fn parse_column(mut cells: Vec<Cell>) -> Vec<Value> {
    let mut nan = Vec::new();
    for (row, cell) in cells.iter_mut().enumerate() {
        if cell.quoted {
            continue;
        }
        if cell.value() == "null" {
            cell.text.clear();
        } else if cell.value().parse::<f64>().is_ok_and(f64::is_nan) {
            nan.push(row);
        }
    }
    let mut values = infer_column(cells);
    let number = |v: &Value| matches!(v, Value::Null | Value::Int(_) | Value::Float(_));
    if values.iter().all(number) {
        for row in nan {
            values[row] = Value::Float(f64::NAN);
        }
    }
    values
}

/// Quote text when a plain write would not read back as the same string.
fn quote_text(s: &str) -> String {
    let plain_reads_back = !s.is_empty()
        && s == s.trim()
        && !s.contains([',', '\n', '\r', '"'])
        && !s.starts_with(SHEET_PREFIX)
        && s != "null"
        && matches!(parse_value(s), Value::String(_));
    if plain_reads_back {
        s.to_string()
    } else {
        format!("\"{}\"", s.replace('"', "\"\""))
    }
}

/// Format a value for CSV output.
fn format_value(v: &Value) -> String {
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
    fn an_empty_text_has_no_sheets() {
        assert_eq!(Workbook::from_string("").unwrap().nsheets(), 0);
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
            "TRUE",
            "False",
            "nan",
            "-inf",
            "99999999999999999999",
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
    fn a_repeated_sheet_name_is_an_error() {
        for text in [
            "---SHEET:s---\na\n1\n---SHEET:s---\na\n2\n",
            "---SHEET:s---\na\n1\n---SHEET:t---\na\n2\n---SHEET:s---\n",
        ] {
            let error = Workbook::from_string(text).unwrap_err().to_string();
            assert!(
                error.contains("more than one sheet has the name \"s\""),
                "{error}"
            );
        }
    }

    #[test]
    fn data_before_the_first_sheet_is_an_error() {
        for text in ["a,b\n1,2\n", "x\n---SHEET:s---\na\n1\n", "\"\"\n"] {
            let error = Workbook::from_string(text).unwrap_err().to_string();
            assert!(error.contains("data before the first"), "{error}");
        }
        let wb = Workbook::from_string("\n  \n---SHEET:s---\na\n1\n").unwrap();
        assert_eq!(wb.sheet_names(), ["s"]);
        assert_eq!(Workbook::from_string("\n").unwrap().nsheets(), 0);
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

    /// The column has one type, so a number keeps its spaces when the column is text.
    #[test]
    fn a_column_has_the_same_values_as_in_read_csv() {
        let dir = std::env::temp_dir().join(format!("kit_workbook_csv_{}", std::process::id()));
        for text in [
            " a , b\n 1, x\n x,2\n",
            "a,b\n1,99999999999999999999\n2,3\n",
            "a,b\n TRUE,yes\nfalse,no\n",
            "a,b\n true,007\nx,8 \n",
            "a,b\n\"\",1\n 2,\"\"\n",
            "\n  \na,b\n1,2\n   \n3,4\n",
            "a,b\n1, \n,x\n",
        ] {
            std::fs::write(&dir, text).unwrap();
            let csv = crate::frame::io::csv::read_csv(&dir).unwrap();
            let wb = Workbook::from_string(&format!("---SHEET:s---\n{text}")).unwrap();
            let sheet = wb.get_sheet("s").unwrap();
            assert_eq!(sheet.columns(), csv.columns(), "{text}");
            for name in csv.columns() {
                let (got, want) = (sheet.get(name).unwrap(), csv.get(name).unwrap());
                assert_eq!(got.values(), want.values(), "{text}");
            }
        }
        std::fs::remove_file(&dir).unwrap();
    }

    #[test]
    fn null_and_nan_stay_apart() {
        let column = vec![Value::Float(1.5), Value::Null, Value::Float(f64::NAN)];
        let df = DataFrame::from_columns(vec![("a", Series::new(column))]).unwrap();
        let mut wb = Workbook::new();
        wb.add_sheet("s", df);
        let back = Workbook::from_string(&wb.to_string().unwrap()).unwrap();
        let values = back
            .get_sheet("s")
            .unwrap()
            .get("a")
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(values[..2], [Value::Float(1.5), Value::Null]);
        assert!(matches!(values[2], Value::Float(f) if f.is_nan()));
        // In a column of text, `NaN` is null, as in `read_csv`.
        let text = Workbook::from_string("---SHEET:s---\na\nx\nNaN\n").unwrap();
        let values = text
            .get_sheet("s")
            .unwrap()
            .get("a")
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(values, [Value::String("x".into()), Value::Null]);
    }
}
