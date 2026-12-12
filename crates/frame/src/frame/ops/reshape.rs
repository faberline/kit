//! Reshape operations: stack, unstack, wide_to_long, cross_tab, pivot_table.

use crate::frame::dataframe::DataFrame;
use crate::frame::error::{FrameError, Result};
use crate::frame::ops::groupby::{first_non_null, last_non_null, numeric_values};
use crate::frame::series::Series;
use crate::frame::value::{mean_f64, min_value, sum_f64, Value};
use std::collections::HashMap;

/// Aggregation function type for pivot_table.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum AggFunc {
    /// Sum of the values in the group.
    Sum,
    /// Mean of the values in the group.
    Mean,
    /// Number of values in the group.
    Count,
    /// Smallest value in the group.
    Min,
    /// Largest value in the group.
    Max,
    /// First value of the group, in row order.
    First,
    /// Last value of the group, in row order.
    Last,
}

/// Pivot table with aggregation support.
///
/// Groups by (index, columns) and aggregates values. A Null value is skipped. A
/// pair with no row, or with only Null values, is Null for each function. pandas
/// gives 0 for the sum and the count of a pair with only missing values.
///
/// The sum, the mean and the count are floats. The other functions give a value of the column
/// as it is, so they also work for text.
///
/// # Errors
///
/// Returns [`FrameError::TypeMismatch`] for the sum or the mean of a text, as `groupby` does.
pub fn pivot_table(
    df: &DataFrame,
    values: &str,
    index: &str,
    columns: &str,
    aggfunc: AggFunc,
) -> Result<DataFrame> {
    let idx_col = df.get(index)?;
    let col_col = df.get(columns)?;
    let val_col = df.get(values)?;

    // Get unique index and column values (sorted for deterministic output).
    // A Null key is dropped, as in pandas and `cross_tab`.
    let mut unique_idx = idx_col.unique();
    unique_idx.retain(|v| !v.is_null());
    unique_idx.sort();
    let mut unique_cols = col_col.unique();
    unique_cols.retain(|v| !v.is_null());
    unique_cols.sort();

    let idx_map: HashMap<Value, usize> = unique_idx
        .iter()
        .enumerate()
        .map(|(i, v)| (v.clone(), i))
        .collect();

    let col_map: HashMap<Value, usize> = unique_cols
        .iter()
        .enumerate()
        .map(|(i, v)| (v.clone(), i))
        .collect();

    // The rows of each group with a value: (row_idx, col_idx) -> rows of `df`
    let mut groups: HashMap<(usize, usize), Vec<usize>> = HashMap::new();

    for i in 0..df.nrows() {
        let idx_val = idx_col.iloc(i)?;
        let col_val = col_col.iloc(i)?;
        let val = val_col.iloc(i)?;

        // A row with a Null key is dropped. Any other key is in both maps.
        if idx_val.is_null() || col_val.is_null() {
            continue;
        }
        let ri = idx_map[idx_val];
        let ci = col_map[col_val];
        if !val.is_null() {
            groups.entry((ri, ci)).or_default().push(i);
        }
    }

    // Aggregate
    let mut result_data: Vec<Vec<Value>> =
        vec![vec![Value::Null; unique_idx.len()]; unique_cols.len()];

    for (&(ri, ci), rows) in &groups {
        let vals = || rows.iter().map(|&i| &val_col.values()[i]);
        result_data[ci][ri] = match aggfunc {
            AggFunc::Sum => Value::Float(sum_f64(&numeric_values(val_col, rows)?)),
            AggFunc::Mean => Value::Float(mean_f64(&numeric_values(val_col, rows)?)),
            AggFunc::Count => Value::Float(rows.len() as f64),
            AggFunc::Min => min_value(vals()).cloned().unwrap_or(Value::Null),
            AggFunc::Max => vals().max().cloned().unwrap_or(Value::Null),
            AggFunc::First => first_non_null(val_col, rows),
            AggFunc::Last => last_non_null(val_col, rows),
        };
    }

    // Build result DataFrame. The names live in `names` until from_columns has copied them.
    let names: Vec<String> = unique_cols.iter().map(|v| v.to_string()).collect();
    let mut cols_vec: Vec<(&str, Series)> = vec![(index, Series::new(unique_idx))];
    for (i, name) in names.iter().enumerate() {
        cols_vec.push((name.as_str(), Series::new(result_data[i].clone())));
    }

    DataFrame::from_columns(cols_vec)
}

/// Stack: pivot columns into rows (wide -> long).
///
/// Takes specified columns and stacks them into two columns: "variable" and "value".
/// All other columns are repeated for each stacked row.
///
/// # Errors
///
/// Returns [`FrameError::InvalidOperation`] when `columns_to_stack` is empty, because the
/// result would have no rows, and [`FrameError::ColumnNotFound`] for an unknown column.
pub fn stack(df: &DataFrame, columns_to_stack: &[&str]) -> Result<DataFrame> {
    if columns_to_stack.is_empty() {
        return Err(FrameError::InvalidOperation(
            "stack needs at least one column".into(),
        ));
    }
    let id_vars: Vec<&str> = df
        .columns()
        .iter()
        .filter(|c| !columns_to_stack.contains(&c.as_str()))
        .map(|s| s.as_str())
        .collect();

    df.melt(&id_vars, columns_to_stack)
}

/// Unstack: pivot rows into columns (long -> wide).
///
/// Takes a "variable" column and a "value" column and creates separate
/// columns for each unique variable value. Two rows with the same index and variable
/// are an error, as in [`DataFrame::pivot`].
pub fn unstack(df: &DataFrame, index: &str, variable: &str, value: &str) -> Result<DataFrame> {
    df.pivot(index, variable, value)
}

/// The error for a stub name that `wide_to_long` got twice.
fn duplicate_stub(stub: &str) -> FrameError {
    FrameError::InvalidOperation(format!("duplicate stub name '{}'", stub))
}

/// Wide to long format conversion.
///
/// Converts columns with a common prefix (e.g., "score_1", "score_2")
/// into long format with a suffix column and value column. The suffix is text.
///
/// - A column belongs to the longest stub name that fits: with the stubs "score" and
///   "score_adj", the column "score_adj_1" is the suffix "1" of "score_adj".
/// - The result has a block of rows for each suffix of any stub. A stub without a column
///   for that suffix is Null there.
/// - A column that belongs to no stub stays in the result and is repeated for each suffix.
///
/// The columns of the result are `i`, `j`, the other columns, then the stubs. These are
/// errors (`FrameError::InvalidOperation`): a repeated name in `stub_names`, no matching
/// column, and a name that the result would have twice.
pub fn wide_to_long(
    df: &DataFrame,
    stub_names: &[&str],
    i: &str,
    j: &str,
    sep: &str,
) -> Result<DataFrame> {
    // A stub name is an output column name, so it must be unique.
    let mut seen = std::collections::HashSet::new();
    if let Some(stub) = stub_names.iter().find(|s| !seen.insert(**s)) {
        return Err(duplicate_stub(stub));
    }
    if stub_names.is_empty() {
        return Err(FrameError::InvalidOperation(
            "stub_names must not be empty".into(),
        ));
    }

    // The column of each (stub position, suffix), and the columns of no stub.
    let mut members: Vec<(usize, &str, &Series)> = Vec::new();
    let mut others: Vec<(&str, &Series)> = Vec::new();
    for name in df.columns().iter().filter(|name| *name != i) {
        let column = df.get(name)?;
        let owner = stub_names
            .iter()
            .enumerate()
            .filter_map(|(k, stub)| Some((k, name.strip_prefix(stub)?.strip_prefix(sep)?)))
            .filter(|(_, suffix)| !suffix.is_empty())
            .min_by_key(|(_, suffix)| suffix.len());
        match owner {
            Some((k, suffix)) => members.push((k, suffix, column)),
            None => others.push((name, column)),
        }
    }
    if members.is_empty() {
        return Err(FrameError::InvalidOperation(
            "no matching columns found for stub names".into(),
        ));
    }

    // The suffixes in the order of the first stub, then the new ones of the next stubs.
    members.sort_by_key(|(k, _, _)| *k);
    let mut suffixes: Vec<&str> = Vec::new();
    let mut known = std::collections::HashSet::new();
    for (_, suffix, _) in &members {
        if known.insert(*suffix) {
            suffixes.push(suffix);
        }
    }
    let by_key: HashMap<(usize, &str), &Series> = members
        .iter()
        .map(|&(k, suffix, column)| ((k, suffix), column))
        .collect();

    let n_rows = df.nrows();
    let repeated = |column: &Series| Series::new(vec![column.values(); suffixes.len()].concat());
    let mut suffix_data: Vec<Value> = Vec::with_capacity(n_rows * suffixes.len());
    for suffix in &suffixes {
        let value = Value::String(suffix.to_string());
        suffix_data.resize(suffix_data.len() + n_rows, value);
    }

    let mut result_cols: Vec<(&str, Series)> =
        vec![(i, repeated(df.get(i)?)), (j, Series::new(suffix_data))];
    for (name, column) in others {
        result_cols.push((name, repeated(column)));
    }
    for (k, stub) in stub_names.iter().enumerate() {
        let mut data: Vec<Value> = Vec::with_capacity(n_rows * suffixes.len());
        for suffix in &suffixes {
            match by_key.get(&(k, *suffix)) {
                Some(column) => data.extend_from_slice(column.values()),
                None => data.resize(data.len() + n_rows, Value::Null),
            }
        }
        result_cols.push((stub, Series::new(data)));
    }

    DataFrame::from_columns(result_cols)
}

/// Cross tabulation: frequency table of two columns.
///
/// Counts the rows of each (index value, column value) pair, as pandas `crosstab` does.
/// A pair with no row is 0. A row with a null index or column value is not counted.
/// A value that is only in such rows keeps its row or column, with counts of 0. pandas drops it.
pub fn cross_tab(df: &DataFrame, index: &str, columns: &str) -> Result<DataFrame> {
    // Count the rows directly. pivot_table is not used: it gives Null for a pair with no row.
    let idx_col = df.get(index)?;
    let col_col = df.get(columns)?;

    let mut unique_idx: Vec<Value> = idx_col
        .unique()
        .into_iter()
        .filter(|v| *v != Value::Null)
        .collect();
    unique_idx.sort();
    let mut unique_cols: Vec<Value> = col_col
        .unique()
        .into_iter()
        .filter(|v| *v != Value::Null)
        .collect();
    unique_cols.sort();

    let idx_map: HashMap<Value, usize> = unique_idx
        .iter()
        .enumerate()
        .map(|(i, v)| (v.clone(), i))
        .collect();

    let col_map: HashMap<Value, usize> = unique_cols
        .iter()
        .enumerate()
        .map(|(i, v)| (v.clone(), i))
        .collect();

    // Count occurrences
    let mut counts = vec![vec![0i64; unique_idx.len()]; unique_cols.len()];

    for row in 0..df.nrows() {
        let iv = idx_col.iloc(row)?;
        let cv = col_col.iloc(row)?;
        if let (Some(&ri), Some(&ci)) = (idx_map.get(iv), col_map.get(cv)) {
            counts[ci][ri] += 1;
        }
    }

    // The names live in `names` until from_columns has copied them.
    let names: Vec<String> = unique_cols.iter().map(|v| v.to_string()).collect();
    let mut result_cols: Vec<(&str, Series)> = vec![(index, Series::new(unique_idx))];
    for (ci, name) in names.iter().enumerate() {
        let data: Vec<Value> = counts[ci].iter().map(|&c| Value::Int(c)).collect();
        result_cols.push((name.as_str(), Series::new(data)));
    }

    DataFrame::from_columns(result_cols)
}

// Extension methods for DataFrame
impl DataFrame {
    /// Pivot table with aggregation.
    pub fn pivot_table(
        &self,
        values: &str,
        index: &str,
        columns: &str,
        aggfunc: AggFunc,
    ) -> Result<DataFrame> {
        pivot_table(self, values, index, columns, aggfunc)
    }

    /// Stack columns into rows.
    pub fn stack(&self, columns_to_stack: &[&str]) -> Result<DataFrame> {
        stack(self, columns_to_stack)
    }

    /// Unstack rows into columns.
    pub fn unstack(&self, index: &str, variable: &str, value: &str) -> Result<DataFrame> {
        unstack(self, index, variable, value)
    }

    /// Wide to long format.
    pub fn wide_to_long(
        &self,
        stub_names: &[&str],
        i: &str,
        j: &str,
        sep: &str,
    ) -> Result<DataFrame> {
        wide_to_long(self, stub_names, i, j, sep)
    }

    /// Cross tabulation.
    pub fn cross_tab(&self, index: &str, columns: &str) -> Result<DataFrame> {
        cross_tab(self, index, columns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pivot_table_sum() {
        let df = DataFrame::from_columns(vec![
            ("region", Series::new(vec!["east", "east", "west", "west"])),
            ("product", Series::new(vec!["a", "b", "a", "b"])),
            ("sales", Series::new(vec![10.0, 20.0, 30.0, 40.0])),
        ])
        .unwrap();

        let result = df
            .pivot_table("sales", "region", "product", AggFunc::Sum)
            .unwrap();
        assert_eq!(result.nrows(), 2);
        assert!(result.ncols() >= 3); // region + a + b
    }

    #[test]
    fn test_pivot_table_column_names() {
        let df = DataFrame::from_columns(vec![
            ("region", Series::new(vec!["east", "east", "west", "west"])),
            ("product", Series::new(vec!["a", "b", "a", "b"])),
            ("sales", Series::new(vec![10.0, 20.0, 30.0, 40.0])),
        ])
        .unwrap();

        let result = df
            .pivot_table("sales", "region", "product", AggFunc::Sum)
            .unwrap();
        let expected: Vec<String> = vec!["region".into(), "a".into(), "b".into()];
        assert_eq!(result.columns(), expected.as_slice());
        assert_eq!(
            result.get("a").unwrap().iloc(0).unwrap(),
            &Value::Float(10.0)
        );
        assert_eq!(
            result.get("a").unwrap().iloc(1).unwrap(),
            &Value::Float(30.0)
        );
    }

    /// Text and large integers are not lost (#1688).
    #[test]
    fn pivot_table_keeps_text_and_exact_integers() {
        let big = (1i64 << 53) + 1;
        let df = DataFrame::from_columns(vec![
            ("g", Series::new(vec!["a", "a", "a"])),
            ("c", Series::new(vec!["x", "x", "x"])),
            ("text", Series::new(vec!["q", "p", "r"])),
            ("int", Series::new(vec![big, 1, big + 1])),
        ])
        .unwrap();
        let cell = |values: &str, func| {
            let table = df.pivot_table(values, "g", "c", func)?;
            Ok::<_, FrameError>(table.get("x")?.values()[0].clone())
        };
        for (func, text, int) in [
            (AggFunc::First, "q", big),
            (AggFunc::Last, "r", big + 1),
            (AggFunc::Min, "p", 1),
            (AggFunc::Max, "r", big + 1),
        ] {
            assert_eq!(cell("text", func).unwrap(), Value::from(text), "{func:?}");
            assert_eq!(cell("int", func).unwrap(), Value::Int(int), "{func:?}");
        }
        assert_eq!(cell("text", AggFunc::Count).unwrap(), Value::Float(3.0));
        for func in [AggFunc::Sum, AggFunc::Mean] {
            let error = cell("text", func).unwrap_err();
            assert!(matches!(error, FrameError::TypeMismatch(_)), "{error:?}");
        }
    }

    #[test]
    fn test_pivot_table_mean() {
        let df = DataFrame::from_columns(vec![
            ("region", Series::new(vec!["east", "east", "east", "west"])),
            ("product", Series::new(vec!["a", "a", "b", "a"])),
            ("sales", Series::new(vec![10.0, 20.0, 30.0, 40.0])),
        ])
        .unwrap();

        let result = df
            .pivot_table("sales", "region", "product", AggFunc::Mean)
            .unwrap();
        assert_eq!(result.nrows(), 2);
    }

    #[test]
    fn test_stack() {
        let df = DataFrame::from_columns(vec![
            ("id", Series::new(vec!["a", "b"])),
            ("x", Series::new(vec![1, 2])),
            ("y", Series::new(vec![3, 4])),
        ])
        .unwrap();

        let stacked = df.stack(&["x", "y"]).unwrap();
        assert_eq!(stacked.nrows(), 4);
        assert_eq!(stacked.ncols(), 3); // id, variable, value
    }

    #[test]
    fn test_unstack() {
        let df = DataFrame::from_columns(vec![
            ("id", Series::new(vec!["a", "a", "b", "b"])),
            ("variable", Series::new(vec!["x", "y", "x", "y"])),
            ("value", Series::new(vec![1, 2, 3, 4])),
        ])
        .unwrap();

        let unstacked = df.unstack("id", "variable", "value").unwrap();
        assert_eq!(unstacked.nrows(), 2);
    }

    #[test]
    fn test_wide_to_long() {
        let df = DataFrame::from_columns(vec![
            ("id", Series::new(vec!["a", "b"])),
            ("score_1", Series::new(vec![10, 20])),
            ("score_2", Series::new(vec![30, 40])),
        ])
        .unwrap();

        let long = df.wide_to_long(&["score"], "id", "suffix", "_").unwrap();
        assert_eq!(long.nrows(), 4);
        assert!(long.get("id").is_ok());
        assert!(long.get("suffix").is_ok());
        assert!(long.get("score").is_ok());
    }

    #[test]
    fn stack_without_a_column_is_an_error() {
        let error = wide(&["id", "a"]).stack(&[]).unwrap_err();
        assert!(matches!(error, FrameError::InvalidOperation(_)), "{error}");
    }

    fn wide(columns: &[&str]) -> DataFrame {
        let data = (0..).map(|k| Series::new(vec![Value::Int(10 * k + 1), Value::Int(10 * k + 2)]));
        DataFrame::from_columns(columns.iter().copied().zip(data).collect()).unwrap()
    }

    fn show(df: &DataFrame, column: &str) -> Vec<String> {
        let values = df.get(column).unwrap().values();
        values.iter().map(|v| v.to_string()).collect()
    }

    /// pandas: the numeric suffix keeps `score_adj_1` out of the stub `score`.
    #[test]
    fn wide_to_long_gives_a_column_to_the_longest_stub() {
        let columns = ["id", "score_1", "score_2", "score_adj_1", "score_adj_2"];
        for stubs in [["score", "score_adj"], ["score_adj", "score"]] {
            let long = wide(&columns).wide_to_long(&stubs, "id", "t", "_").unwrap();
            assert_eq!(long.columns(), ["id", "t", stubs[0], stubs[1]]);
            assert_eq!(show(&long, "id"), ["1", "2", "1", "2"]);
            assert_eq!(show(&long, "t"), ["1", "1", "2", "2"]);
            assert_eq!(show(&long, "score"), ["11", "12", "21", "22"]);
            assert_eq!(show(&long, "score_adj"), ["31", "32", "41", "42"]);
        }
    }

    /// `pd.wide_to_long(T, ["a", "b"], i="id", j="t", sep="_")` has the same rows.
    #[test]
    fn wide_to_long_keeps_each_suffix_and_each_other_column() {
        let columns = ["name", "a_1", "id", "b_1", "b_2", "a_"];
        let long = wide(&columns)
            .wide_to_long(&["a", "b"], "id", "t", "_")
            .unwrap();
        assert_eq!(long.columns(), ["id", "t", "name", "a_", "a", "b"]);
        assert_eq!(show(&long, "id"), ["21", "22", "21", "22"]);
        assert_eq!(show(&long, "t"), ["1", "1", "2", "2"]);
        assert_eq!(show(&long, "name"), ["1", "2", "1", "2"]);
        assert_eq!(show(&long, "a_"), ["51", "52", "51", "52"]);
        assert_eq!(show(&long, "a"), ["11", "12", "null", "null"]);
        assert_eq!(show(&long, "b"), ["31", "32", "41", "42"]);
    }

    #[test]
    fn wide_to_long_rejects_names_that_do_not_work() {
        let error = |columns: &[&str], stubs: &[&str]| {
            let result = wide(columns).wide_to_long(stubs, "id", "t", "_");
            result.unwrap_err().to_string()
        };
        let empty = "invalid operation: stub_names must not be empty";
        assert_eq!(error(&["id", "a_1"], &[]), empty);
        let none = "invalid operation: no matching columns found for stub names";
        assert_eq!(error(&["id", "a_1"], &["b"]), none);
        assert_eq!(error(&["x", "a_1"], &["a"]), "column not found: id");
        let twice = "invalid operation: duplicate column name: ";
        assert_eq!(error(&["id", "a", "a_1"], &["a"]), format!("{twice}a"));
        assert_eq!(error(&["id", "t", "a_1"], &["a"]), format!("{twice}t"));
    }

    #[test]
    fn wide_to_long_rejects_a_duplicate_stub_name() {
        let df = DataFrame::from_columns(vec![
            ("id", Series::new(vec![Value::Int(1)])),
            ("a_1", Series::new(vec![Value::Int(10)])),
        ])
        .unwrap();
        let error = df.wide_to_long(&["a", "a"], "id", "j", "_").unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid operation: duplicate stub name 'a'"
        );
    }

    #[test]
    fn cross_tab_keeps_a_value_that_is_only_next_to_a_null() {
        let a = Series::new(vec![Value::Null, Value::Int(2), Value::Int(3)]);
        let b = Series::new(vec![Value::Int(1), Value::Int(2), Value::Null]);
        let df = DataFrame::from_columns(vec![("a", a), ("b", b)]).unwrap();
        let t = df.cross_tab("a", "b").unwrap();
        assert_eq!(t.columns(), ["a", "1", "2"]);
        let counts = |c: &str| t.get(c).unwrap().to_i64().unwrap();
        assert_eq!((counts("1"), counts("2")), (vec![0, 0], vec![1, 0]));
    }

    #[test]
    fn test_cross_tab() {
        let df = DataFrame::from_columns(vec![
            ("gender", Series::new(vec!["M", "F", "M", "F", "M"])),
            ("product", Series::new(vec!["a", "a", "b", "b", "a"])),
        ])
        .unwrap();

        let ct = df.cross_tab("gender", "product").unwrap();
        assert_eq!(ct.nrows(), 2); // F, M
    }

    #[test]
    fn test_pivot_table_count() {
        let df = DataFrame::from_columns(vec![
            ("dept", Series::new(vec!["eng", "eng", "sales", "sales"])),
            ("level", Series::new(vec!["jr", "sr", "jr", "sr"])),
            ("salary", Series::new(vec![50.0, 80.0, 40.0, 70.0])),
        ])
        .unwrap();

        let result = df
            .pivot_table("salary", "dept", "level", AggFunc::Count)
            .unwrap();
        assert_eq!(result.nrows(), 2);
    }
}
