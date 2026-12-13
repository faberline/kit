//! CSV reader and writer for DataFrame.

use crate::frame::dataframe::DataFrame;
use crate::frame::error::{FrameError, Result};
use crate::frame::series::Series;
use crate::frame::value::Value;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// CSV parsing options.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CsvOptions {
    /// Delimiter character.
    pub delimiter: char,
    /// Whether the first row is a header.
    pub has_header: bool,
    /// Quote character.
    pub quote: char,
    /// Skip blank lines.
    pub skip_blank_lines: bool,
}

impl CsvOptions {
    /// Return the default value. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::delimiter`].
    pub fn with_delimiter(mut self, delimiter: char) -> Self {
        self.delimiter = delimiter;
        self
    }

    /// Set [`Self::has_header`].
    pub fn with_has_header(mut self, has_header: bool) -> Self {
        self.has_header = has_header;
        self
    }

    /// Set [`Self::quote`].
    pub fn with_quote(mut self, quote: char) -> Self {
        self.quote = quote;
        self
    }

    /// Set [`Self::skip_blank_lines`].
    pub fn with_skip_blank_lines(mut self, skip_blank_lines: bool) -> Self {
        self.skip_blank_lines = skip_blank_lines;
        self
    }
}

impl Default for CsvOptions {
    fn default() -> Self {
        Self {
            delimiter: ',',
            has_header: true,
            quote: '"',
            skip_blank_lines: true,
        }
    }
}

/// Read a CSV file into a DataFrame.
///
/// A line ends with `\n`, `\r\n` or `\r`. A quoted field may contain a line end.
/// A leading UTF-8 byte order mark is removed. Blank lines are skipped (a line of delimiters is data, not blank), except in a file with exactly one column,
/// where a blank line inside the data is a null row. Blank lines at the end of
/// the file are always dropped.
///
/// A data row with fewer fields than the header is an error:
/// `FrameError::ShapeMismatch`. The reader does not pad it with null. A data
/// row with more fields than the header is the same error, except when each extra
/// field is empty and not quoted, as after a delimiter at the end of the line. An
/// extra `""` is an error.
///
/// A name in the header that is empty and not quoted is `Unnamed: <position>`, as
/// in pandas, so `a,b,` has the columns `a`, `b` and `Unnamed: 2`. When the header
/// already has that name, the new name gets `.1`, `.2` and so on. A quoted empty
/// name (`""`) is the name "".
///
/// Each column has one type. A column is integer, float or boolean only if
/// every non-null cell parses as such. Only `true` and `false` (any case) are
/// boolean; `yes` and `no` stay text, as in pandas. Otherwise each cell stays
/// text, as written: `007` stays `007`, and spaces around the text stay too. Spaces
/// around a number, a boolean or a column name are dropped, and an unquoted field of
/// spaces only is null. A quoted field is always text, but a quoted empty field in a column of numbers or booleans is null, as in
/// pandas. An empty unquoted field is null. A column of integers with a value outside
/// the `i64` range stays text, so no digit is lost.
pub fn read_csv<P: AsRef<Path>>(path: P) -> Result<DataFrame> {
    read_csv_with_options(path, CsvOptions::default())
}

/// Read a CSV file with custom options.
///
/// A line ends with `\n`, `\r\n` or `\r`. A quoted field may contain a line end.
/// A leading UTF-8 byte order mark is removed. Blank lines are skipped, except in a file with exactly one column,
/// where a blank line inside the data is a null row. Blank lines at the end of
/// the file are always dropped. Blank lines before the header are skipped when
/// `skip_blank_lines` is set.
///
/// A data row with fewer fields than the header is an error:
/// `FrameError::ShapeMismatch`. The reader does not pad it with null. A data
/// row with more fields than the header is the same error, except when each extra
/// field is empty and not quoted, as after a delimiter at the end of the line. An
/// extra `""` is an error.
pub fn read_csv_with_options<P: AsRef<Path>>(path: P, options: CsvOptions) -> Result<DataFrame> {
    let text = std::fs::read_to_string(path).map_err(|e| FrameError::IoError(e.to_string()))?;
    parse_csv(&text, &options)
}

/// Parse CSV text. This is not generic, so each line has one copy in the binary.
fn parse_csv(text: &str, options: &CsvOptions) -> Result<DataFrame> {
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);

    let mut records = split_records(text, options.delimiter, options.quote)?;
    while records
        .last()
        .is_some_and(|r| is_blank(r, options.delimiter))
    {
        records.pop();
    }
    let mut records = records.into_iter().peekable();
    // A blank line before the header is not the header, as in pandas.
    if options.has_header && options.skip_blank_lines {
        while records
            .next_if(|r| is_blank(r, options.delimiter))
            .is_some()
        {}
    }

    let mut columns: Vec<Vec<Cell>> = Vec::new();
    let mut column_names: Vec<String> = Vec::new();

    // Read header
    if options.has_header {
        if let Some(line) = records.next() {
            column_names = parse_csv_line(&line, options.delimiter, options.quote);
            columns = vec![Vec::new(); column_names.len()];
        }
    }

    // Read data rows
    // Blank lines before the first row of a file with no header: the column
    // count is not known yet, so they are null rows only if the file has one column.
    let mut leading_blank = 0usize;
    for line in records {
        let blank = is_blank(&line, options.delimiter);
        // A blank line before the first row does not set the column count.
        if blank && column_names.is_empty() {
            leading_blank += 1;
            continue;
        }
        // A blank line is skipped, except in a one-column file (a null row).
        if options.skip_blank_lines && blank && columns.len() != 1 {
            continue;
        }

        let fields = parse_cells(&line, options.delimiter, options.quote);

        // If no header, create column names on first data row
        if column_names.is_empty() {
            column_names = (0..fields.len()).map(|i| format!("col_{}", i)).collect();
            columns = vec![Vec::new(); fields.len()];
            // A blank line is a row of one field, so it does not fit more columns.
            if leading_blank > 0 && fields.len() > 1 && !options.skip_blank_lines {
                return Err(FrameError::ShapeMismatch {
                    expected: fields.len(),
                    actual: 1,
                });
            }
            if fields.len() == 1 {
                let null = Cell {
                    text: String::new(),
                    quoted: false,
                };
                columns[0] = vec![null; leading_blank];
            }
        }

        // Add values to columns
        let has_text = |cell: &Cell| cell.quoted || !cell.value().is_empty();
        if fields.iter().skip(columns.len()).any(has_text) {
            return Err(FrameError::ShapeMismatch {
                expected: columns.len(),
                actual: fields.len(),
            });
        }
        for (column, field) in columns.iter_mut().zip(fields) {
            column.push(field);
        }
    }

    // Build DataFrame
    let series: Vec<_> = column_names
        .iter()
        .zip(columns)
        .map(|(name, cells)| (name.as_str(), Series::new(infer_column(cells))))
        .collect();

    DataFrame::from_columns(series)
}

/// Write a DataFrame to a CSV file.
///
/// A null is an empty field. In a frame with one column, a null at the end of
/// the column is a quoted empty field (`""`), because the reader drops blank
/// records at the end of a file. `read_csv` reads that field as null in a column
/// of numbers or booleans, and as empty text in a column of text. A column
/// without a value (each cell is null or a NaN) has no type, so its nulls are
/// written as `NaN`, which reads back as null.
///
/// A field that holds the delimiter is quoted, also a number or a boolean.
/// `read_csv` reads a quoted field as text.
pub fn write_csv<P: AsRef<Path>>(df: &DataFrame, path: P) -> Result<()> {
    write_csv_with_options(df, path, CsvOptions::default())
}

/// Write a DataFrame to a CSV file with custom options.
pub fn write_csv_with_options<P: AsRef<Path>>(
    df: &DataFrame,
    path: P,
    options: CsvOptions,
) -> Result<()> {
    let file = File::create(path).map_err(|e| FrameError::IoError(e.to_string()))?;
    let mut writer = BufWriter::new(file);

    let delim = options.delimiter;

    // Write header
    if options.has_header {
        let header: Vec<String> = df
            .columns()
            .iter()
            .map(|name| quote_field(name, delim, options.quote))
            .collect();
        let header = header.join(&delim.to_string());
        writeln!(writer, "{}", header).map_err(|e| FrameError::IoError(e.to_string()))?;
    }

    // The reader drops blank records at the end of the file. A null row of a
    // one-column frame is a blank record, so a null at the end is written as a
    // quoted empty field, as pandas does. Then the row count survives a round trip.
    let quoted_empty_from = quoted_empty_from(df);
    // `""` reads back as empty text in a column without a value, and `NaN` as null.
    // `NaN` does not work when it holds the delimiter or the quote.
    let null_field = if has_no_value(df) && !"NaN".contains([delim, options.quote]) {
        "NaN".to_string()
    } else {
        format!("{0}{0}", options.quote)
    };

    // Write data rows
    for i in 0..df.nrows() {
        let row: Vec<String> = df
            .columns()
            .iter()
            .map(|col| {
                df.get(col)
                    .ok()
                    .and_then(|s| s.iloc(i).ok())
                    .map(|v| format_csv_value(v, delim, options.quote))
                    .unwrap_or_default()
            })
            .collect();
        let row = fill_empty_null(row, i >= quoted_empty_from, &null_field);

        writeln!(writer, "{}", row.join(&delim.to_string()))
            .map_err(|e| FrameError::IoError(e.to_string()))?;
    }

    // Drop of a BufWriter ignores a write error, so flush explicitly.
    writer
        .flush()
        .map_err(|e| FrameError::IoError(e.to_string()))
}

/// Write `null_field` as the first field of a row when `fill` is true and the
/// field is empty (a null).
fn fill_empty_null(mut row: Vec<String>, fill: bool, null_field: &str) -> Vec<String> {
    if fill && row[0].is_empty() {
        row[0] = null_field.to_string();
    }
    row
}

/// True when no cell of the frame has a value: each cell is null or a NaN.
fn has_no_value(df: &DataFrame) -> bool {
    df.columns()
        .iter()
        .flat_map(|name| df.get(name))
        .all(|series| series.values().iter().all(|v| v.is_null() || v.is_nan()))
}

/// The first row from which `write_csv` writes a null as a field that is not empty:
/// the row after the last non-null value of a frame with one column. A frame
/// with another number of columns has no such row.
fn quoted_empty_from(df: &DataFrame) -> usize {
    let [name] = df.columns() else {
        return usize::MAX;
    };
    let mut from = 0;
    // `Result::iter` has one item for a column that exists.
    for series in df.get(name).iter() {
        for (i, value) in series.values().iter().enumerate() {
            if !value.is_null() {
                from = i + 1;
            }
        }
    }
    from
}

/// True if a record has only white space that is not the delimiter. A record
/// of delimiters (for example a tab-separated all-null row) is data.
fn is_blank(record: &str, delimiter: char) -> bool {
    record.chars().all(|c| c.is_whitespace() && c != delimiter)
}

/// Split CSV text into records. A record ends with `\n`, `\r\n` or `\r`. A line
/// end inside a quoted field stays in the record. A quoted field that is still
/// open at the end of the text is an error, as in pandas.
pub(super) fn split_records(text: &str, delimiter: char, quote: char) -> Result<Vec<String>> {
    let mut records = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    // A quote opens a quoted field only before any other text of the field.
    let mut field_quoted = false;
    let mut field_has_text = false;

    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == quote {
            if in_quotes {
                in_quotes = false;
            } else if field_quoted || !field_has_text {
                field_quoted = true;
                in_quotes = true;
            }
            current.push(c);
        } else if (c == '\n' || (c == '\r' && delimiter != '\r')) && !in_quotes {
            if c == '\r' {
                chars.next_if_eq(&'\n');
            } else if current.ends_with('\r') {
                // The delimiter is `\r`: the one before the line end is not a field.
                current.pop();
            }
            records.push(std::mem::take(&mut current));
            field_quoted = false;
            field_has_text = false;
        } else {
            if !in_quotes {
                if c == delimiter {
                    field_quoted = false;
                    field_has_text = false;
                } else if !field_quoted && !c.is_whitespace() {
                    field_has_text = true;
                }
            }
            current.push(c);
        }
    }

    if in_quotes {
        return Err(FrameError::IoError(
            "unterminated quoted field: end of file inside a quoted field".to_string(),
        ));
    }
    if !current.is_empty() {
        records.push(current);
    }
    Ok(records)
}

/// One field of a row: its text and whether it was quoted.
#[derive(Clone)]
pub(super) struct Cell {
    pub(super) text: String,
    pub(super) quoted: bool,
}

impl Cell {
    /// The text without the spaces around an unquoted field.
    pub(super) fn value(&self) -> &str {
        if self.quoted {
            &self.text
        } else {
            self.text.trim()
        }
    }
}

/// Parse a header line into column names. Each unquoted name is trimmed, and an
/// unquoted empty name is `Unnamed: <position>`, as in pandas.
fn parse_csv_line(line: &str, delimiter: char, quote: char) -> Vec<String> {
    let cells = parse_cells(line, delimiter, quote);
    let given: HashSet<&str> = cells.iter().map(Cell::value).collect();
    let name = |(position, cell): (usize, &Cell)| {
        if cell.quoted || !cell.value().is_empty() {
            return cell.value().to_string();
        }
        let mut name = format!("Unnamed: {position}");
        let mut number = 0;
        while given.contains(name.as_str()) {
            number += 1;
            name = format!("Unnamed: {position}.{number}");
        }
        name
    };
    cells.iter().enumerate().map(name).collect()
}

/// Parse a single CSV line into fields. Each field keeps its text as written.
pub(super) fn parse_cells(line: &str, delimiter: char, quote: char) -> Vec<Cell> {
    let mut cells = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();

    let finish = |current: &mut String, quoted: &mut bool| Cell {
        text: std::mem::take(current),
        quoted: std::mem::take(quoted),
    };

    while let Some(c) = chars.next() {
        if c == quote {
            if in_quotes {
                // Check for escaped quote
                if chars.peek() == Some(&quote) {
                    current.push(quote);
                    chars.next();
                } else {
                    in_quotes = false;
                }
            } else if quoted || current.trim().is_empty() {
                if !quoted {
                    current.clear();
                    quoted = true;
                }
                in_quotes = true;
            } else {
                // A quote inside an unquoted field is text.
                current.push(c);
            }
        } else if c == delimiter && !in_quotes {
            cells.push(finish(&mut current, &mut quoted));
        } else if quoted && !in_quotes && c.is_whitespace() {
            // Space outside the quotes of a quoted field is not part of it.
        } else {
            current.push(c);
        }
    }

    cells.push(finish(&mut current, &mut quoted));
    cells
}

/// Give one column its values. The column has one type: it is numeric or
/// boolean only if every non-null cell parses as such. Otherwise each cell
/// keeps its text. A quoted cell is always text. An empty unquoted cell and an
/// unquoted `NaN`, `nan`, `-NaN` or `-nan` cell are null.
pub(super) fn infer_column(cells: Vec<Cell>) -> Vec<Value> {
    let parsed: Vec<Value> = cells
        .iter()
        .map(|c| {
            if c.quoted {
                Value::String(c.text.clone())
            } else {
                parse_value(c.value())
            }
        })
        .collect();
    // A quoted empty cell does not make a column of numbers or booleans text.
    let empty_text = |v: &Value| matches!(v, Value::String(s) if s.is_empty());
    let typed = || parsed.iter().filter(|v| !v.is_null() && !empty_text(v));
    let numeric = typed().all(|v| matches!(v, Value::Int(_) | Value::Float(_)));
    let boolean = typed().all(|v| matches!(v, Value::Bool(_)));
    // An integer that does not fit i64 would lose digits as a float. A column
    // of integers only, such as long identifiers, stays text.
    let integer = |c: &&Cell| !c.quoted && is_integer_text(c.value());
    let long_integers = numeric
        && cells.iter().filter(integer).count() == typed().count()
        && typed().any(|v| matches!(v, Value::Float(_)));
    if typed().next().is_some() && (numeric || boolean) && !long_integers {
        return parsed
            .into_iter()
            .map(|v| if empty_text(&v) { Value::Null } else { v })
            .collect();
    }
    cells
        .into_iter()
        .map(|c| {
            if !c.quoted && parse_value(c.value()).is_null() {
                Value::Null
            } else {
                Value::String(c.text)
            }
        })
        .collect()
}

/// Parse a string value into a Value.
pub(super) fn parse_value(s: &str) -> Value {
    // The texts that pandas reads as missing. Another case, such as the name `Nan`, is text.
    if matches!(s, "" | "NaN" | "nan" | "-NaN" | "-nan") {
        return Value::Null;
    }

    // Try to parse as integer
    if let Ok(i) = s.parse::<i64>() {
        return Value::Int(i);
    }

    // Try to parse as float
    if let Some(f) = s.parse::<f64>().ok().filter(|f| !f.is_nan()) {
        return Value::Float(f);
    }

    // Try to parse as boolean
    match s.to_lowercase().as_str() {
        "true" => return Value::Bool(true),
        "false" => return Value::Bool(false),
        _ => {}
    }

    // Default to string
    Value::String(s.to_string())
}

/// Format a value for CSV output.
fn format_csv_value(value: &Value, delimiter: char, quote: char) -> String {
    let plain = match value {
        Value::Null => return String::new(),
        Value::Bool(b) => b.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) => format!("{f:?}"),
        Value::String(s) => return quote_text_field(s, delimiter, quote),
    };
    // A delimiter such as `.` can be part of a number.
    quote_field(&plain, delimiter, quote)
}

/// Quote a field that contains the delimiter, the quote character, `\n` or
/// `\r`. A quote character in the field becomes two quote characters.
fn quote_field(s: &str, delimiter: char, quote: char) -> String {
    // The reader removes a byte order mark at the start of the file.
    if s.is_empty()
        || s.contains([delimiter, quote, '\n', '\r'])
        || s != s.trim()
        || s.starts_with('\u{FEFF}')
    {
        format!(
            "{}{}{}",
            quote,
            s.replace(quote, &format!("{}{}", quote, quote)),
            quote
        )
    } else {
        s.to_string()
    }
}

/// True for an optional sign and decimal digits only.
fn is_integer_text(s: &str) -> bool {
    let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Quote a text value. A text that would not read back as the same text
/// is quoted too: an empty text, a padded text, and a text that looks like a
/// number or a boolean. So is each spelling of NaN, such as `NAN`: this reader takes it for text,
/// but other readers do not.
fn quote_text_field(s: &str, delimiter: char, quote: char) -> String {
    let is_nan = s.trim_start_matches(['+', '-']).eq_ignore_ascii_case("nan");
    if s.is_empty() || s != s.trim() || is_nan || !matches!(parse_value(s), Value::String(_)) {
        return format!(
            "{}{}{}",
            quote,
            s.replace(quote, &format!("{}{}", quote, quote)),
            quote
        );
    }
    quote_field(s, delimiter, quote)
}

// Extension trait for DataFrame
impl DataFrame {
    /// Read from CSV file.
    pub fn read_csv<P: AsRef<Path>>(path: P) -> Result<DataFrame> {
        read_csv(path)
    }

    /// Write to CSV file.
    pub fn to_csv<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        write_csv(self, path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn test_parse_csv_line() {
        let line = "a,b,c";
        let fields = parse_csv_line(line, ',', '"');
        assert_eq!(fields, vec!["a", "b", "c"]);
    }

    #[test]
    fn test_parse_csv_line_quoted() {
        let line = r#""hello, world",b,c"#;
        let fields = parse_csv_line(line, ',', '"');
        assert_eq!(fields, vec!["hello, world", "b", "c"]);
    }

    #[test]
    fn test_parse_value() {
        assert_eq!(parse_value("42"), Value::Int(42));
        assert_eq!(parse_value("2.5"), Value::Float(2.5));
        assert_eq!(parse_value("true"), Value::Bool(true));
        assert_eq!(parse_value("false"), Value::Bool(false));
        assert_eq!(parse_value("hello"), Value::String("hello".to_string()));
        assert_eq!(parse_value(""), Value::Null);
    }

    #[test]
    fn test_read_write_csv() {
        // Create test CSV
        let mut temp = NamedTempFile::new().unwrap();
        writeln!(temp, "name,age,score").unwrap();
        writeln!(temp, "Alice,25,95.5").unwrap();
        writeln!(temp, "Bob,30,87.0").unwrap();
        temp.flush().unwrap();

        // Read it back
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(df.shape(), (2, 3));
        assert_eq!(df.columns(), &["name", "age", "score"]);

        // Write to new file
        let output = NamedTempFile::new().unwrap();
        write_csv(&df, output.path()).unwrap();

        // Read again and verify
        let df2 = read_csv(output.path()).unwrap();
        assert_eq!(df2.shape(), (2, 3));
    }

    fn temp_csv(text: &str) -> NamedTempFile {
        let mut temp = NamedTempFile::new().unwrap();
        write!(temp, "{}", text).unwrap();
        temp.flush().unwrap();
        temp
    }

    #[test]
    fn round_trip_semicolon_delimiter() {
        let df = DataFrame::from_columns(vec![
            (
                "a;b",
                Series::new(vec!["x;y".to_string(), "plain".to_string()]),
            ),
            ("c", Series::new(vec![1i64, 2])),
        ])
        .unwrap();
        let options = CsvOptions {
            delimiter: ';',
            ..CsvOptions::default()
        };
        let output = NamedTempFile::new().unwrap();
        write_csv_with_options(&df, output.path(), options.clone()).unwrap();

        let df2 = read_csv_with_options(output.path(), options).unwrap();
        assert_eq!(df2.columns().to_vec(), vec!["a;b", "c"]);
        assert_eq!(
            df2.get("a;b").unwrap().values(),
            &[
                Value::String("x;y".to_string()),
                Value::String("plain".to_string()),
            ]
        );
        assert_eq!(
            df2.get("c").unwrap().values(),
            &[Value::Int(1), Value::Int(2)]
        );
    }

    #[test]
    fn a_row_longer_than_the_header_is_an_error() {
        let read = |text: &str| parse_csv(text, &CsvOptions::default());
        let error = read("a,b\n1,2,3\n").unwrap_err();
        assert!(matches!(
            error,
            FrameError::ShapeMismatch {
                expected: 2,
                actual: 3
            }
        ));
        assert_eq!(read("a,b\n1,2, ,\n").unwrap().shape(), (1, 2));
    }

    #[test]
    fn quoted_newline_is_one_row() {
        let temp = temp_csv("a,b\n\"l1\nl2\",1\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(df.shape(), (1, 2));
        assert_eq!(
            df.get("a").unwrap().values(),
            &[Value::String("l1\nl2".to_string())]
        );
        assert_eq!(df.get("b").unwrap().values(), &[Value::Int(1)]);
    }

    #[test]
    fn round_trip_newline_quote_comma() {
        let df = DataFrame::from_columns(vec![
            (
                "a",
                Series::new(vec!["x\"y,z\nw".to_string(), "plain".to_string()]),
            ),
            ("b", Series::new(vec![1i64, 2])),
        ])
        .unwrap();
        let output = NamedTempFile::new().unwrap();
        write_csv(&df, output.path()).unwrap();

        let df2 = read_csv(output.path()).unwrap();
        assert_eq!(df2.shape(), (2, 2));
        assert_eq!(
            df2.get("a").unwrap().values(),
            &[
                Value::String("x\"y,z\nw".to_string()),
                Value::String("plain".to_string()),
            ]
        );
        assert_eq!(
            df2.get("b").unwrap().values(),
            &[Value::Int(1), Value::Int(2)]
        );
    }

    #[test]
    fn all_null_rows_survive_a_round_trip_with_a_white_space_delimiter() {
        for delim in ['\t', ' ', ','] {
            for last_null in [false, true] {
                let a = vec![Value::Int(1), Value::Null, Value::Int(3), Value::Null];
                let b = vec![Value::Int(2), Value::Null, Value::Int(4), Value::Null];
                let (a, b) = if last_null {
                    (a, b)
                } else {
                    (a[..3].to_vec(), b[..3].to_vec())
                };
                let n = a.len();
                let df =
                    DataFrame::from_columns(vec![("a", Series::new(a)), ("b", Series::new(b))])
                        .unwrap();
                let file = NamedTempFile::new().unwrap();
                let options = CsvOptions::new().with_delimiter(delim);
                write_csv_with_options(&df, file.path(), options.clone()).unwrap();
                let back = read_csv_with_options(file.path(), options).unwrap();
                assert_eq!(back.shape(), (n, 2), "delimiter {:?}", delim);
                for col in ["a", "b"] {
                    assert!(back.get(col).unwrap().iloc(1).unwrap().is_null());
                }
            }
        }
    }

    #[test]
    fn one_column_blank_line_is_null() {
        let temp = temp_csv("n\n1\n\n3\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(df.shape(), (3, 1));
        assert_eq!(
            df.get("n").unwrap().values(),
            &[Value::Int(1), Value::Null, Value::Int(3)]
        );
    }

    #[test]
    fn two_columns_blank_line_is_skipped() {
        let temp = temp_csv("a,b\n1,2\n\n3,4\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(df.shape(), (2, 2));
        assert_eq!(
            df.get("a").unwrap().values(),
            &[Value::Int(1), Value::Int(3)]
        );
    }

    #[test]
    fn trailing_blank_lines_are_dropped_in_one_column_file() {
        let temp = temp_csv("n\n1\n\n\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(df.shape(), (1, 1));
        assert_eq!(df.get("n").unwrap().values(), &[Value::Int(1)]);
    }

    #[test]
    fn one_column_trailing_nulls_keep_their_rows_on_round_trip() {
        // pandas writes a quoted empty field for a null row of a one-column frame.
        let df = DataFrame::from_columns(vec![(
            "n",
            Series::new(vec![Value::Int(1), Value::Null, Value::Int(3), Value::Null]),
        )])
        .unwrap();
        let output = NamedTempFile::new().unwrap();
        write_csv(&df, output.path()).unwrap();
        assert_eq!(
            std::fs::read_to_string(output.path()).unwrap(),
            "n\n1\n\n3\n\"\"\n"
        );
        assert_eq!(
            read_csv(output.path()).unwrap().get("n").unwrap().values(),
            df.get("n").unwrap().values()
        );

        let all_null =
            DataFrame::from_columns(vec![("n", Series::new(vec![Value::Null, Value::Null]))])
                .unwrap();
        write_csv(&all_null, output.path()).unwrap();
        assert_eq!(read_csv(output.path()).unwrap().shape(), (2, 1));
    }

    #[test]
    fn a_quoted_empty_field_in_a_typed_column_is_null() {
        let temp = temp_csv("a,b,c\n\"\",true,\"\"\n5,\"\",\n");
        let df = read_csv(temp.path()).unwrap();
        let column = |name: &str| df.get(name).unwrap().values().to_vec();
        assert_eq!(column("a"), [Value::Null, Value::Int(5)]);
        assert_eq!(column("b"), [Value::Bool(true), Value::Null]);
        assert_eq!(column("c"), [Value::String(String::new()), Value::Null]);
    }

    #[test]
    fn a_column_of_integers_outside_i64_keeps_each_digit() {
        // pandas.read_csv gives text for the column a and float64 for b.
        let temp = temp_csv("a,b,c\n12345678901234567890,12345678901234567890,1\n-1,1.5,+2\n,,\n");
        let df = read_csv(temp.path()).unwrap();
        let column = |name: &str| df.get(name).unwrap().values().to_vec();
        assert_eq!(
            column("a"),
            [
                Value::String("12345678901234567890".into()),
                Value::String("-1".into()),
                Value::Null
            ]
        );
        assert_eq!(
            column("b"),
            [
                Value::Float(12345678901234567890.0),
                Value::Float(1.5),
                Value::Null
            ]
        );
        assert_eq!(column("c"), [Value::Int(1), Value::Int(2), Value::Null]);
    }

    #[test]
    fn a_column_name_that_starts_with_a_byte_order_mark_survives() {
        let df = DataFrame::from_columns(vec![("\u{FEFF}a", Series::new(vec![1i64]))]).unwrap();
        let output = NamedTempFile::new().unwrap();
        write_csv(&df, output.path()).unwrap();
        assert_eq!(read_csv(output.path()).unwrap().columns(), df.columns());
    }

    #[test]
    fn bom_is_removed_from_header() {
        let temp = temp_csv("\u{FEFF}a,b\n1,2\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(df.columns(), &["a", "b"]);
        assert_eq!(df.get("a").unwrap().values(), &[Value::Int(1)]);
    }

    #[test]
    fn crlf_line_ends() {
        let temp = temp_csv("a,b\r\n1,2\r\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(df.shape(), (1, 2));
        assert_eq!(df.get("b").unwrap().values(), &[Value::Int(2)]);
    }

    #[test]
    fn no_header_names_columns_by_position() {
        // The last record has no line end.
        let temp = temp_csv("1,2\n3,4");
        let options = CsvOptions {
            has_header: false,
            ..CsvOptions::default()
        };
        let df = read_csv_with_options(temp.path(), options).unwrap();
        assert_eq!(df.columns(), &["col_0", "col_1"]);
        assert_eq!(
            df.get("col_1").unwrap().values(),
            &[Value::Int(2), Value::Int(4)]
        );
    }

    #[test]
    fn empty_file_with_header_is_empty_frame() {
        let temp = temp_csv("");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(df.shape(), (0, 0));
    }

    #[test]
    fn split_records_keeps_a_last_record_without_line_end() {
        assert_eq!(split_records("a\nb", ',', '"').unwrap(), vec!["a", "b"]);
    }

    #[test]
    fn read_csv_rejects_an_unterminated_quote() {
        let temp = temp_csv("a,b\n1,\"x\n2,y\n");
        assert!(matches!(
            read_csv(temp.path()),
            Err(FrameError::IoError(m)) if m.contains("unterminated")
        ));
    }

    #[test]
    fn read_csv_keeps_a_closed_quote_with_a_newline() {
        let temp = temp_csv("a,b\n1,\"x\ny\"\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(df.shape(), (1, 2));
        assert_eq!(
            df.get("b").unwrap().values()[0],
            Value::String("x\ny".into())
        );
    }

    #[test]
    fn quote_inside_an_unquoted_field_is_text() {
        let temp = temp_csv("item,size\npipe,12\"\nbolt,3\nnut,5\"\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(df.shape(), (3, 2));
        assert_eq!(
            df.get("size").unwrap().values(),
            &[
                Value::String("12\"".into()),
                Value::String("3".into()),
                Value::String("5\"".into())
            ]
        );
    }

    #[test]
    fn quote_after_spaces_still_opens_a_quoted_field() {
        let temp = temp_csv("a,b\n  \"x,\ny\" ,2\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(df.shape(), (1, 2));
        assert_eq!(
            df.get("a").unwrap().values(),
            &[Value::String("x,\ny".into())]
        );
    }

    #[test]
    fn missing_file_is_io_error() {
        let dir = tempfile::tempdir().unwrap();
        let result = read_csv(dir.path().join("missing.csv"));
        assert!(matches!(result, Err(FrameError::IoError(_))), "{result:?}");
    }

    #[test]
    fn write_into_missing_directory_is_io_error() {
        let dir = tempfile::tempdir().unwrap();
        let df = DataFrame::from_columns(vec![("a", Series::new(vec![1]))]).unwrap();
        let result = write_csv(&df, dir.path().join("no_dir").join("out.csv"));
        assert!(matches!(result, Err(FrameError::IoError(_))), "{result:?}");
    }

    #[test]
    fn column_with_text_keeps_every_cell_as_written() {
        let temp = temp_csv("id,n\n007,1\nabc,2\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(
            df.get("id").unwrap().values(),
            &[Value::String("007".into()), Value::String("abc".into())]
        );
        assert_eq!(
            df.get("n").unwrap().values(),
            &[Value::Int(1), Value::Int(2)]
        );
    }

    /// This reader takes `Nan` for a name, but another reader can take it for a missing value.
    #[test]
    fn each_spelling_of_nan_as_text_is_quoted() {
        for text in ["nan", "NaN", "NAN", "Nan", "+nan", "-NAN"] {
            assert_eq!(quote_text_field(text, ',', '"'), format!("\"{text}\""));
        }
        assert_eq!(quote_text_field("Nancy", ',', '"'), "Nancy");
    }

    #[test]
    fn quoted_field_is_text_and_keeps_its_spaces() {
        let temp = temp_csv("a,b\n\" x \",1\n\"7\",2\n\"\",3\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(
            df.get("a").unwrap().values(),
            &[
                Value::String(" x ".into()),
                Value::String("7".into()),
                Value::String(String::new())
            ]
        );
    }

    #[test]
    fn leading_blank_lines_are_skipped_before_the_header() {
        for text in ["\na,b\n1,2\n", "\r\n\r\na,b\r\n1,2\r\n"] {
            let mut temp = NamedTempFile::new().unwrap();
            temp.write_all(text.as_bytes()).unwrap();
            let df = read_csv(temp.path()).unwrap();
            assert_eq!(df.columns(), vec!["a", "b"]);
            assert_eq!(df.shape(), (1, 2));
        }
    }

    #[test]
    fn write_then_read_gives_the_same_frame() {
        let strings = [
            "007", " pad ", "true", "1.5", "", "a,b", "q\"q", "l1\nl2", "yes",
        ];
        let df = DataFrame::from_columns(vec![
            (
                " na me ",
                Series::new(
                    strings
                        .iter()
                        .map(|s| Value::String((*s).into()))
                        .collect::<Vec<_>>(),
                ),
            ),
            ("f", Series::new(vec![1.0; strings.len()])),
        ])
        .unwrap();
        let temp = NamedTempFile::new().unwrap();
        write_csv(&df, temp.path()).unwrap();
        let back = read_csv(temp.path()).unwrap();
        for name in df.columns() {
            assert_eq!(
                back.get(name).unwrap().values(),
                df.get(name).unwrap().values()
            );
        }
        assert_eq!(back.columns(), df.columns());
    }

    #[test]
    fn unquoted_spaces_around_a_quoted_field_are_not_part_of_it() {
        let fields = parse_csv_line("  \"a b\"  ,c", ',', '"');
        assert_eq!(fields, vec!["a b", "c"]);
    }

    #[test]
    fn yes_no_column_stays_text() {
        // pandas read_csv reads `yes`, `no`, `Yes` as object (text). Only
        // True/False in any case are bool.
        let temp = temp_csv("answer\nyes\nno\nYes\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(
            df.get("answer").unwrap().values(),
            vec![
                Value::String("yes".into()),
                Value::String("no".into()),
                Value::String("Yes".into())
            ]
        );
        let out = NamedTempFile::new().unwrap();
        write_csv(&df, out.path()).unwrap();
        let back = read_csv(out.path()).unwrap();
        assert_eq!(
            back.get("answer").unwrap().values(),
            df.get("answer").unwrap().values()
        );
    }

    #[test]
    fn mixed_bool_and_number_column_keeps_text() {
        let temp = temp_csv("a\ntrue\n5\n\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(
            df.get("a").unwrap().values(),
            &[Value::String("true".into()), Value::String("5".into())]
        );
    }

    #[test]
    fn empty_unquoted_cell_in_a_text_column_is_null() {
        let temp = temp_csv("a,b\nx,1\n,2\n");
        let df = read_csv(temp.path()).unwrap();
        assert_eq!(
            df.get("a").unwrap().values(),
            &[Value::String("x".into()), Value::Null]
        );
    }

    #[test]
    fn leading_nulls_survive_a_round_trip_without_header() {
        let options = CsvOptions::new().with_has_header(false);
        for values in [
            vec![Value::Null, Value::Int(1)],
            vec![Value::Null, Value::Null, Value::Int(1)],
        ] {
            let df = DataFrame::from_columns(vec![("a", Series::new(values.clone()))]).unwrap();
            let output = NamedTempFile::new().unwrap();
            write_csv_with_options(&df, output.path(), options.clone()).unwrap();
            let back = read_csv_with_options(output.path(), options.clone()).unwrap();
            assert_eq!(back.get("col_0").unwrap().values(), values);
        }
    }

    #[test]
    fn leading_blank_lines_of_a_two_column_file_without_header_are_skipped() {
        let options = CsvOptions::new().with_has_header(false);
        let temp = temp_csv("\n\n1,2\n");
        let df = read_csv_with_options(temp.path(), options).unwrap();
        assert_eq!(df.shape(), (1, 2));
    }

    #[test]
    fn leading_blank_line_of_a_two_column_file_is_shape_mismatch_when_not_skipped() {
        let options = CsvOptions::new()
            .with_has_header(false)
            .with_skip_blank_lines(false);
        let temp = temp_csv("\n1,2\n3,4\n");
        let result = read_csv_with_options(temp.path(), options);
        assert!(matches!(result, Err(FrameError::ShapeMismatch { .. })));
    }

    #[test]
    fn empty_column_name_survives_a_round_trip() {
        let df = DataFrame::from_columns(vec![("", Series::new(vec![1i64, 2]))]).unwrap();
        let output = NamedTempFile::new().unwrap();
        write_csv(&df, output.path()).unwrap();
        let back = read_csv(output.path()).unwrap();
        assert_eq!(back.shape(), (2, 1));
        assert_eq!(back.columns(), &[""]);
        assert_eq!(
            back.get("").unwrap().values(),
            &[Value::Int(1), Value::Int(2)]
        );
    }
}
