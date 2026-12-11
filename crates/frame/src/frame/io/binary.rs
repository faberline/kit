//! Kit binary format for a DataFrame (magic `CCLF`; not Parquet).
//!
//! A simple binary columnar format for fast serialization/deserialization:
//!
//! File layout:
//!   - Magic bytes: "CCLF" (4 bytes)
//!   - Version: u8 (1 byte)
//!   - Number of columns: u32 LE (4 bytes)
//!   - Number of rows: u64 LE (8 bytes), at most 2^26
//!   - For each column:
//!     - Column name length: u16 LE
//!     - Column name: UTF-8 bytes
//!     - Column type tag: u8 (0=null, 1=bool, 2=int, 3=float, 4=string)
//!     - Null bitmap: ceil(nrows/8) bytes
//!     - Data (type-dependent):
//!       - bool: ceil(nrows/8) bytes as bitmap
//!       - int: nrows * 8 bytes (i64 LE)
//!       - float: nrows * 8 bytes (f64 LE)
//!       - string: for each row: u32 LE length + UTF-8 bytes

use crate::frame::dataframe::DataFrame;
use crate::frame::error::{FrameError, Result};
use crate::frame::series::Series;
use crate::frame::value::Value;
use std::io::{Read, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"CCLF";
const VERSION: u8 = 1;

/// The most rows that the format holds in one file: 2^26 (about 67 million).
///
/// The reader builds one 32-byte `Value` for each row, and a null or bool
/// column needs only one or two bits of input for a row. Without a limit, a
/// header of 125 MB could make the reader allocate tens of GB.
const MAX_ROWS: usize = 1 << 26;

// Type tags
const TYPE_NULL: u8 = 0;
const TYPE_BOOL: u8 = 1;
const TYPE_INT: u8 = 2;
const TYPE_FLOAT: u8 = 3;
const TYPE_STRING: u8 = 4;

/// Detect the dominant non-null type in a series.
fn detect_type(values: &[Value]) -> u8 {
    let mut int_count = 0;
    let mut float_count = 0;
    let mut string_count = 0;
    let mut bool_count = 0;

    for v in values {
        match v {
            Value::Int(_) => int_count += 1,
            Value::Float(_) => float_count += 1,
            Value::String(_) => string_count += 1,
            Value::Bool(_) => bool_count += 1,
            Value::Null => {}
        }
    }

    if string_count > 0 {
        TYPE_STRING
    } else if float_count > 0 {
        TYPE_FLOAT
    } else if int_count > 0 {
        TYPE_INT
    } else if bool_count > 0 {
        TYPE_BOOL
    } else {
        TYPE_NULL
    }
}

/// Write a DataFrame in columnar format.
pub fn write_columnar<W: Write>(df: &DataFrame, writer: &mut W) -> Result<()> {
    let nrows = fit(df.nrows(), MAX_ROWS, "row count")?;
    let ncols = df.ncols();

    // Header
    writer.write_all(MAGIC).map_err(io_err)?;
    writer.write_all(&[VERSION]).map_err(io_err)?;
    writer
        .write_all(&(fit(ncols, u32::MAX as usize, "column count")? as u32).to_le_bytes())
        .map_err(io_err)?;
    writer
        .write_all(&(nrows as u64).to_le_bytes())
        .map_err(io_err)?;

    // Columns
    for col_name in df.columns() {
        let series = df.get(col_name)?;
        let values = series.values();

        // Column name
        let name_bytes = col_name.as_bytes();
        writer
            .write_all(
                &(fit(name_bytes.len(), u16::MAX as usize, "column name length")? as u16)
                    .to_le_bytes(),
            )
            .map_err(io_err)?;
        writer.write_all(name_bytes).map_err(io_err)?;

        // Type tag
        let type_tag = detect_type(values);
        writer.write_all(&[type_tag]).map_err(io_err)?;

        // Null bitmap
        let bitmap_len = nrows.div_ceil(8);
        let mut bitmap = vec![0u8; bitmap_len];
        for (i, v) in values.iter().enumerate() {
            if !v.is_null() {
                bitmap[i / 8] |= 1 << (i % 8);
            }
        }
        writer.write_all(&bitmap).map_err(io_err)?;

        // Data
        write_column_data(writer, values, type_tag, nrows)?;
    }

    Ok(())
}

/// Write column data based on type.
fn write_column_data<W: Write>(
    writer: &mut W,
    values: &[Value],
    type_tag: u8,
    nrows: usize,
) -> Result<()> {
    match type_tag {
        TYPE_BOOL => {
            let bitmap_len = nrows.div_ceil(8);
            let mut bitmap = vec![0u8; bitmap_len];
            for (i, v) in values.iter().enumerate() {
                if let Some(true) = v.as_bool() {
                    bitmap[i / 8] |= 1 << (i % 8);
                }
            }
            writer.write_all(&bitmap).map_err(io_err)?;
        }
        TYPE_INT => {
            for v in values {
                let val = v.as_int().unwrap_or(0);
                writer.write_all(&val.to_le_bytes()).map_err(io_err)?;
            }
        }
        TYPE_FLOAT => {
            for v in values {
                let val = v.as_float().unwrap_or(0.0);
                writer.write_all(&val.to_le_bytes()).map_err(io_err)?;
            }
        }
        TYPE_STRING => {
            for v in values {
                // A string column holds only strings and nulls (`Series` converts a
                // mixed column to strings), so `to_string` gives the same bytes as before.
                let owned = match v {
                    Value::Null => String::new(),
                    other => other.to_string(),
                };
                let bytes = owned.as_bytes();
                writer
                    .write_all(
                        &(fit(bytes.len(), u32::MAX as usize, "string length")? as u32)
                            .to_le_bytes(),
                    )
                    .map_err(io_err)?;
                writer.write_all(bytes).map_err(io_err)?;
            }
        }
        _ => {
            // TYPE_NULL: no data to write
        }
    }
    Ok(())
}

/// Read a DataFrame from columnar format.
pub fn read_columnar<R: Read>(reader: &mut R) -> Result<DataFrame> {
    // Magic
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).map_err(io_err)?;
    if &magic != MAGIC {
        return Err(FrameError::InvalidOperation(
            "not a valid columnar file (bad magic)".into(),
        ));
    }

    // Version
    let mut version = [0u8; 1];
    reader.read_exact(&mut version).map_err(io_err)?;
    if version[0] != VERSION {
        return Err(FrameError::InvalidOperation(format!(
            "unsupported version: {}",
            version[0]
        )));
    }

    // Header
    let mut buf4 = [0u8; 4];
    reader.read_exact(&mut buf4).map_err(io_err)?;
    let ncols = u32::from_le_bytes(buf4) as usize;

    let mut buf8 = [0u8; 8];
    reader.read_exact(&mut buf8).map_err(io_err)?;
    // A count that does not fit in usize can never be satisfied by the input.
    let nrows = usize::try_from(u64::from_le_bytes(buf8)).unwrap_or(usize::MAX);
    // Each row becomes a 32-byte `Value`, so the input size does not bound the
    // memory of a null or bool column. Refuse a count above the limit.
    if nrows > MAX_ROWS {
        return Err(FrameError::IoError(format!(
            "row count {nrows} is above the limit {MAX_ROWS} of the columnar format"
        )));
    }

    // Columns. The header counts come from the input, so do not reserve
    // space for them: each block below reads only bytes that exist.
    let mut columns: Vec<(&str, Series)> = Vec::new();
    let mut names: Vec<String> = Vec::new();

    for _ in 0..ncols {
        // Column name
        let mut name_len_buf = [0u8; 2];
        reader.read_exact(&mut name_len_buf).map_err(io_err)?;
        let name_len = u16::from_le_bytes(name_len_buf) as usize;

        let name_buf = read_block(reader, name_len)?;
        let col_name =
            String::from_utf8(name_buf).map_err(|e| FrameError::IoError(e.to_string()))?;

        // Type tag
        let mut type_buf = [0u8; 1];
        reader.read_exact(&mut type_buf).map_err(io_err)?;
        let type_tag = type_buf[0];

        // Null bitmap
        let bitmap = read_block(reader, nrows.div_ceil(8))?;

        // Data
        let values = read_column_data(reader, type_tag, nrows, &bitmap)?;

        names.push(col_name);
        columns.push(("", Series::new(values)));
    }

    // Fix column name references (need to point to owned strings)
    let cols_with_names: Vec<(&str, Series)> = names
        .iter()
        .zip(columns.into_iter().map(|(_, s)| s))
        .map(|(name, s)| (name.as_str(), s))
        .collect();

    DataFrame::from_columns(cols_with_names)
}

/// Read column data based on type.
fn read_column_data<R: Read>(
    reader: &mut R,
    type_tag: u8,
    nrows: usize,
    bitmap: &[u8],
) -> Result<Vec<Value>> {
    let is_not_null = |i: usize| -> bool {
        bitmap
            .get(i / 8)
            .map(|b| b & (1 << (i % 8)) != 0)
            .unwrap_or(false)
    };

    match type_tag {
        TYPE_BOOL => {
            let data_bitmap = read_block(reader, nrows.div_ceil(8))?;

            let values: Vec<Value> = (0..nrows)
                .map(|i| {
                    if is_not_null(i) {
                        let val = data_bitmap
                            .get(i / 8)
                            .map(|b| b & (1 << (i % 8)) != 0)
                            .unwrap_or(false);
                        Value::Bool(val)
                    } else {
                        Value::Null
                    }
                })
                .collect();
            Ok(values)
        }
        TYPE_INT => {
            let buf = read_block(reader, nrows.saturating_mul(8))?;

            let values: Vec<Value> = (0..nrows)
                .map(|i| {
                    if is_not_null(i) {
                        let bytes: [u8; 8] = buf[i * 8..(i + 1) * 8].try_into().unwrap();
                        Value::Int(i64::from_le_bytes(bytes))
                    } else {
                        Value::Null
                    }
                })
                .collect();
            Ok(values)
        }
        TYPE_FLOAT => {
            let buf = read_block(reader, nrows.saturating_mul(8))?;

            let values: Vec<Value> = (0..nrows)
                .map(|i| {
                    if is_not_null(i) {
                        let bytes: [u8; 8] = buf[i * 8..(i + 1) * 8].try_into().unwrap();
                        Value::Float(f64::from_le_bytes(bytes))
                    } else {
                        Value::Null
                    }
                })
                .collect();
            Ok(values)
        }
        TYPE_STRING => {
            let mut values = Vec::new();
            for i in 0..nrows {
                let mut len_buf = [0u8; 4];
                reader.read_exact(&mut len_buf).map_err(io_err)?;
                let str_len = u32::from_le_bytes(len_buf) as usize;

                let str_buf = read_block(reader, str_len)?;

                if is_not_null(i) {
                    let s = String::from_utf8(str_buf)
                        .map_err(|e| FrameError::IoError(e.to_string()))?;
                    values.push(Value::String(s));
                } else {
                    values.push(Value::Null);
                }
            }
            Ok(values)
        }
        TYPE_NULL => Ok(vec![Value::Null; nrows]),
        other => Err(FrameError::InvalidOperation(format!(
            "unknown column type tag {other} in columnar file"
        ))),
    }
}

/// Read exactly `len` bytes.
///
/// `len` comes from the input, so the buffer grows only with the bytes that
/// the reader gives. A header that claims more bytes than the input holds
/// gives an error, not a huge allocation.
fn read_block<R: Read>(reader: &mut R, len: usize) -> Result<Vec<u8>> {
    let limit = u64::try_from(len).unwrap_or(u64::MAX);
    let mut buf = Vec::new();
    let got = reader.take(limit).read_to_end(&mut buf).map_err(io_err)?;
    if got != len {
        return Err(FrameError::IoError(format!(
            "unexpected end of input: expected {len} bytes, found {got}"
        )));
    }
    Ok(buf)
}

/// Check that a length fits in its field of the format.
fn fit(value: usize, max: usize, what: &str) -> Result<usize> {
    if value > max {
        return Err(FrameError::InvalidOperation(format!(
            "{what} {value} does not fit in the columnar format (limit {max})"
        )));
    }
    Ok(value)
}

fn io_err(e: std::io::Error) -> FrameError {
    FrameError::IoError(e.to_string())
}

/// Write DataFrame to a columnar file.
pub fn save_columnar<P: AsRef<Path>>(df: &DataFrame, path: P) -> Result<()> {
    let file = std::fs::File::create(path).map_err(io_err)?;
    write_columnar_buffered(df, file)
}

/// Write through a `BufWriter` over `inner`. A write error of the final
/// buffered bytes comes back as an error.
fn write_columnar_buffered<W: Write>(df: &DataFrame, inner: W) -> Result<()> {
    let mut writer = std::io::BufWriter::new(inner);
    write_columnar(df, &mut writer)?;
    writer.flush().map_err(io_err)
}

/// Read DataFrame from a columnar file.
pub fn load_columnar<P: AsRef<Path>>(path: P) -> Result<DataFrame> {
    let file = std::fs::File::open(path).map_err(io_err)?;
    let mut reader = std::io::BufReader::new(file);
    read_columnar(&mut reader)
}

// Extension trait for DataFrame
impl DataFrame {
    /// Write to columnar format file.
    pub fn to_columnar<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        save_columnar(self, path)
    }

    /// Read from columnar format file.
    pub fn read_columnar<P: AsRef<Path>>(path: P) -> Result<DataFrame> {
        load_columnar(path)
    }

    /// Serialize to columnar bytes.
    pub fn to_columnar_bytes(&self) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        write_columnar(self, &mut buf)?;
        Ok(buf)
    }

    /// Deserialize from columnar bytes.
    pub fn from_columnar_bytes(bytes: &[u8]) -> Result<DataFrame> {
        let mut cursor = std::io::Cursor::new(bytes);
        read_columnar(&mut cursor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A writer that fails on write, or fails on flush.
    struct FailingSink {
        fail_write: bool,
    }

    impl Write for FailingSink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.fail_write {
                Err(std::io::Error::other("disk full"))
            } else {
                Ok(buf.len())
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::other("flush failed"))
        }
    }

    #[test]
    fn reader_refuses_a_row_count_above_the_limit() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.push(VERSION);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(1u64 << 40).to_le_bytes());
        // One null column with a short body.
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.push(b'a');
        bytes.push(TYPE_NULL);
        bytes.extend_from_slice(&[0u8; 16]);
        let result = read_columnar(&mut bytes.as_slice());
        match result {
            Err(FrameError::IoError(m)) => assert!(m.contains("above the limit"), "got: {m}"),
            other => panic!("expected IoError, got {other:?}"),
        }
    }

    #[test]
    fn buffered_write_reports_the_error_of_the_final_write() {
        let df = DataFrame::from_columns(vec![("a", Series::new(vec![1i64, 2, 3]))]).unwrap();
        let result = write_columnar_buffered(&df, FailingSink { fail_write: true });
        assert!(matches!(result, Err(FrameError::IoError(_))), "{result:?}");
        let result = write_columnar_buffered(&df, FailingSink { fail_write: false });
        assert!(matches!(result, Err(FrameError::IoError(_))), "{result:?}");
    }

    #[test]
    fn test_roundtrip_ints() {
        let df = DataFrame::from_columns(vec![
            ("a", Series::new(vec![1i64, 2, 3])),
            ("b", Series::new(vec![10i64, 20, 30])),
        ])
        .unwrap();

        let bytes = df.to_columnar_bytes().unwrap();
        let df2 = DataFrame::from_columnar_bytes(&bytes).unwrap();
        assert_eq!(df2.nrows(), 3);
        assert_eq!(df2.ncols(), 2);
        assert_eq!(df2.get("a").unwrap().iloc(0).unwrap(), &Value::Int(1));
        assert_eq!(df2.get("b").unwrap().iloc(2).unwrap(), &Value::Int(30));
    }

    #[test]
    fn test_roundtrip_floats() {
        let df = DataFrame::from_columns(vec![("x", Series::new(vec![1.5, 2.5, 3.5]))]).unwrap();

        let bytes = df.to_columnar_bytes().unwrap();
        let df2 = DataFrame::from_columnar_bytes(&bytes).unwrap();
        assert_eq!(df2.get("x").unwrap().iloc(1).unwrap(), &Value::Float(2.5));
    }

    #[test]
    fn test_roundtrip_strings() {
        let df =
            DataFrame::from_columns(vec![("name", Series::new(vec!["Alice", "Bob", "Charlie"]))])
                .unwrap();

        let bytes = df.to_columnar_bytes().unwrap();
        let df2 = DataFrame::from_columnar_bytes(&bytes).unwrap();
        assert_eq!(
            df2.get("name").unwrap().iloc(0).unwrap(),
            &Value::String("Alice".into())
        );
    }

    #[test]
    fn test_roundtrip_bools() {
        let df =
            DataFrame::from_columns(vec![("flag", Series::new(vec![true, false, true]))]).unwrap();

        let bytes = df.to_columnar_bytes().unwrap();
        let df2 = DataFrame::from_columnar_bytes(&bytes).unwrap();
        assert_eq!(
            df2.get("flag").unwrap().iloc(0).unwrap(),
            &Value::Bool(true)
        );
        assert_eq!(
            df2.get("flag").unwrap().iloc(1).unwrap(),
            &Value::Bool(false)
        );
    }

    #[test]
    fn test_roundtrip_with_nulls() {
        let df = DataFrame::from_columns(vec![
            (
                "a",
                Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]),
            ),
            (
                "b",
                Series::new(vec![Value::Float(1.0), Value::Float(2.0), Value::Null]),
            ),
        ])
        .unwrap();

        let bytes = df.to_columnar_bytes().unwrap();
        let df2 = DataFrame::from_columnar_bytes(&bytes).unwrap();
        assert_eq!(df2.nrows(), 3);
        assert!(df2.get("a").unwrap().iloc(1).unwrap().is_null());
        assert!(df2.get("b").unwrap().iloc(2).unwrap().is_null());
        assert_eq!(df2.get("a").unwrap().iloc(0).unwrap(), &Value::Int(1));
    }

    #[test]
    fn test_roundtrip_mixed_types() {
        let df = DataFrame::from_columns(vec![
            ("id", Series::new(vec![1i64, 2, 3])),
            ("score", Series::new(vec![95.5, 87.0, 92.3])),
            ("name", Series::new(vec!["Alice", "Bob", "Charlie"])),
        ])
        .unwrap();

        let bytes = df.to_columnar_bytes().unwrap();
        let df2 = DataFrame::from_columnar_bytes(&bytes).unwrap();
        assert_eq!(df2.nrows(), 3);
        assert_eq!(df2.ncols(), 3);
    }

    #[test]
    fn test_roundtrip_empty() {
        let df = DataFrame::new();
        let bytes = df.to_columnar_bytes().unwrap();
        let df2 = DataFrame::from_columnar_bytes(&bytes).unwrap();
        assert!(df2.is_empty());
    }

    #[test]
    fn test_file_roundtrip() {
        let df = DataFrame::from_columns(vec![
            ("a", Series::new(vec![1, 2, 3])),
            ("b", Series::new(vec![4.0, 5.0, 6.0])),
        ])
        .unwrap();

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.cclf");

        df.to_columnar(&path).unwrap();
        let df2 = DataFrame::read_columnar(&path).unwrap();
        assert_eq!(df2.nrows(), 3);
        assert_eq!(df2.ncols(), 2);
    }

    #[test]
    fn roundtrip_keeps_each_type_tag_with_nulls() {
        let df = DataFrame::from_columns(vec![
            ("b", Series::new(vec![Value::Bool(true), Value::Null])),
            ("i", Series::new(vec![Value::Int(7), Value::Null])),
            ("f", Series::new(vec![Value::Float(1.5), Value::Null])),
            (
                "s",
                Series::new(vec![Value::String("x".into()), Value::Null]),
            ),
            ("n", Series::new(vec![Value::Null, Value::Null])),
        ])
        .unwrap();

        let bytes = df.to_columnar_bytes().unwrap();
        let back = DataFrame::from_columnar_bytes(&bytes).unwrap();
        assert_eq!(back.columns(), df.columns());
        for name in ["b", "i", "f", "s", "n"] {
            assert_eq!(
                back.get(name).unwrap().values(),
                df.get(name).unwrap().values(),
                "column {name}"
            );
        }
    }

    /// Header for one column with one row, up to and including the name length.
    fn one_column_header(name_len: u16) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        bytes.push(VERSION);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&name_len.to_le_bytes());
        bytes
    }

    #[test]
    fn column_name_with_invalid_utf8_is_io_error() {
        let mut bytes = one_column_header(1);
        bytes.push(0xFF);
        let result = DataFrame::from_columnar_bytes(&bytes);
        assert!(matches!(result, Err(FrameError::IoError(_))), "{result:?}");
    }

    #[test]
    fn string_value_with_invalid_utf8_is_io_error() {
        let mut bytes = one_column_header(1);
        bytes.push(b's');
        bytes.push(TYPE_STRING);
        bytes.push(0b1); // null bitmap: row 0 is not null
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.push(0xFF);
        let result = DataFrame::from_columnar_bytes(&bytes);
        assert!(matches!(result, Err(FrameError::IoError(_))), "{result:?}");
    }

    /// Header with the given column and row counts.
    fn header(ncols: u32, nrows: u64) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        bytes.push(VERSION);
        bytes.extend_from_slice(&ncols.to_le_bytes());
        bytes.extend_from_slice(&nrows.to_le_bytes());
        bytes
    }

    fn assert_short_input(bytes: &[u8]) {
        let result = DataFrame::from_columnar_bytes(bytes);
        assert!(
            matches!(&result, Err(FrameError::IoError(m)) if m.starts_with("unexpected end of input")),
            "{result:?}"
        );
    }

    #[test]
    fn huge_row_count_is_error_not_abort() {
        // 20 bytes: one int column with no name and u64::MAX rows.
        let mut bytes = header(1, u64::MAX);
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.push(TYPE_INT);
        assert_eq!(bytes.len(), 20);
        // The row count is above the limit, so the reader stops at the header.
        let result = DataFrame::from_columnar_bytes(&bytes);
        assert!(
            matches!(&result, Err(FrameError::IoError(m)) if m.starts_with("row count")),
            "{result:?}"
        );
    }

    #[test]
    fn huge_column_count_is_error_not_abort() {
        let mut bytes = header(u32::MAX, 0);
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.push(TYPE_NULL);
        // The second column header is missing.
        assert!(matches!(
            DataFrame::from_columnar_bytes(&bytes),
            Err(FrameError::IoError(_))
        ));
    }

    #[test]
    fn more_rows_than_bytes_is_error() {
        for tag in [TYPE_BOOL, TYPE_INT, TYPE_FLOAT] {
            let mut bytes = header(1, 1000);
            bytes.extend_from_slice(&0u16.to_le_bytes());
            bytes.push(tag);
            bytes.extend_from_slice(&[0xFF; 125]); // full null bitmap
            bytes.extend_from_slice(&[0; 16]); // data for 2 rows, not 1000
            assert_short_input(&bytes);
        }
    }

    #[test]
    fn huge_name_length_is_error() {
        let mut bytes = one_column_header(u16::MAX);
        bytes.extend_from_slice(b"abc");
        assert_short_input(&bytes);
    }

    #[test]
    fn huge_string_length_is_error() {
        let mut bytes = one_column_header(1);
        bytes.push(b's');
        bytes.push(TYPE_STRING);
        bytes.push(0b1);
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        bytes.extend_from_slice(b"abc");
        assert_short_input(&bytes);
    }

    #[test]
    fn column_name_longer_than_u16_is_error() {
        let name = "a".repeat(70_000);
        let df = DataFrame::from_columns(vec![(name.as_str(), Series::new(vec![1i64]))]).unwrap();
        let result = df.to_columnar_bytes();
        let want = "column name length 70000 does not fit in the columnar format (limit 65535)";
        assert!(
            matches!(&result, Err(FrameError::InvalidOperation(m)) if m == want),
            "{result:?}"
        );
    }

    #[test]
    fn column_name_of_u16_max_bytes_round_trips() {
        let name = "a".repeat(u16::MAX as usize);
        let df = DataFrame::from_columns(vec![(name.as_str(), Series::new(vec![1i64]))]).unwrap();
        let back = DataFrame::from_columnar_bytes(&df.to_columnar_bytes().unwrap()).unwrap();
        assert_eq!(back.columns(), df.columns());
    }

    #[test]
    fn unknown_type_tag_is_error() {
        let mut bytes = one_column_header(1);
        bytes.push(b's');
        bytes.push(0xFF);
        bytes.push(0b1); // null bitmap
        let result = DataFrame::from_columnar_bytes(&bytes);
        assert!(
            matches!(&result, Err(FrameError::InvalidOperation(m)) if m.contains("unknown column type tag 255")),
            "{result:?}"
        );
    }

    #[test]
    fn test_bad_magic() {
        let bytes = b"BAAD\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00";
        let result = DataFrame::from_columnar_bytes(bytes);
        assert!(result.is_err());
    }
}
