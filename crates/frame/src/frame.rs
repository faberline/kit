//! DataFrame module (Pandas-like).
//!
//! # Two series: by position
//!
//! The operators `+`, `-`, `*` and `/`, [`Series::corr`],
//! [`DataFrame::from_columns`], [`DataFrame::insert`] and [`DataFrame::assign`] pair the first
//! row with the first row, the second with the second, and so on. They do not look at the row labels. pandas pairs the rows with the same label. This
//! makes a difference after a sort or a filter: a sorted column goes into a frame in its
//! sorted order.
//!
//! # Null policy
//!
//! - Statistics (`sum`, `mean`, `std`, `var`, `median`, `quantile`, `describe`)
//!   skip `Value::Null`.
//! - A non-null value that is not numeric (a `String`) is `FrameError::TypeMismatch`.
//! - `sum` of no non-null values is `0.0`. `mean`, `std`, `var`, `median` and
//!   `quantile` of no non-null values are `FrameError::InvalidOperation`.
//! - Sort places nulls last in both directions, as pandas
//!   `na_position="last"`. The sort is stable.
//! - Group-by drops rows whose key is null, as pandas `dropna=True`.
//! - Join matches a null key with a null key, as `pandas.merge`.
//! - A join key of text only in one frame and of numbers only in the other is
//!   `FrameError::TypeMismatch`, as pandas raises `ValueError`.
//! - CSV: `read_csv` reads an empty unquoted field as `Null`. A quoted empty
//!   field (`""`) is an empty string in a column of text, and `Null` in a
//!   column of numbers or booleans. It reads an unquoted `NaN`, `nan`,
//!   `-NaN` or `-nan` as `Null` in every column, as pandas does. A quoted `"NaN"`
//!   stays the text `NaN`, and another case, such as the name `Nan`, is text.
//! - A `Value::Float(NaN)` that code puts into a column is a number, not
//!   missing. `isna` and `dropna` do not see it, and `mean`, `sum`, `min`, `max`,
//!   `median` and `quantile` give NaN for a column that holds it, also in `describe`, a group
//!   and a pivot table. It sorts after the numbers in both directions, before a Null, and each
//!   NaN is the same key in a group or a join. pandas treats such a NaN as missing, so use
//!   `Value::Null` for a missing value.
//! - The windows (`rolling`, `expanding`, `ewm`) and the cumulative functions (`cumsum`,
//!   `cumprod`, `cummax`, `cummin`) skip such a NaN, as pandas does. So do `Min` and `Max` of
//!   `resample` in the crate `scikit`.
//! - When such a NaN changes its type, it becomes `Null`: in [`Series::astype`] to `int`,
//!   `str` or `bool`, in a column that mixes it with text or booleans, and in a file that has
//!   no NaN number. `write_csv` writes `NaN`, which `read_csv` reads as `Null`, and JSON gets
//!   `null`. `Workbook` and the columnar format keep the NaN in a column of numbers.
//!
//! ```
//! use frame::frame::{read_csv, Value};
//!
//! let path = std::env::temp_dir().join(format!("kit_null_policy_{}.csv", std::process::id()));
//! std::fs::write(&path, "a,b\n,1\n\"\",2\n").unwrap();
//! let df = read_csv(&path).unwrap();
//! std::fs::remove_file(&path).unwrap();
//! assert_eq!(
//!     df.get("a").unwrap().values(),
//!     &[Value::Null, Value::String(String::new())]
//! );
//! ```

mod column;
mod dataframe;
mod error;
mod index;
pub mod io;
pub mod multi_index;
pub mod ops;
mod series;
mod value;

pub use column::Column;
pub use dataframe::DataFrame;
pub use error::{FrameError, Result};
pub use index::Index;
pub use io::{read_csv, write_csv, CsvOptions, Workbook};
pub use multi_index::MultiIndex;

#[cfg(feature = "io-extra")]
pub use io::{read_json, read_json_str, save_json, write_json_str, JsonOptions, JsonOrient};
pub use ops::{AggFunc, GroupBy, JoinType};
pub use series::Series;
pub use value::Value;
