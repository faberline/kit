# frame parity with pandas

The reference library is pandas. Each row is one public item of the `frame` crate (`pub fn`, reachable from the crate root).
The states are `has` (the same result as pandas for the cases the tests cover), `partial` (part only; the gap follows the path), and `missing` (Table 2).

Statistics skip Null; see the null policy in crates/frame/src/frame.rs. A float NaN that code builds is a number, not Null, so `isna`, `dropna` and the statistics (`mean`, `sum`, `min`, `max`, `GroupBy`) treat it as a value; `read_csv` reads the texts `NaN`, `nan`, `-NaN` and `-nan` as Null, and keeps another case as text.

A pandas name of `none` means a kit helper with no pandas name; its state is `has`.

## Table 1: public items

## Types

| Function | pandas name | State | Evidence |
|---|---|---|---|
| DataFrame | pandas.DataFrame | partial | crates/frame/src/frame/dataframe.rs; see the rows below |
| Series | pandas.Series | partial | crates/frame/src/frame/series.rs; see the rows below |
| Index | pandas.Index | partial | crates/frame/src/frame/index.rs; see the rows below |
| MultiIndex | pandas.MultiIndex | partial | crates/frame/src/frame/multi_index.rs; see the rows below |
| Value | none (kit value enum) | has | crates/frame/src/frame/value.rs |
| FrameError | none (kit error enum) | has | crates/frame/src/frame/error.rs |
| Result | none (alias of Result<T, FrameError>) | has | crates/frame/src/frame/error.rs |
| AggFunc | pivot_table(aggfunc=) | partial | crates/frame/src/frame/ops/reshape.rs; one aggregate function per call |
| JoinType | merge(how=) | partial | crates/frame/src/frame/ops/join.rs; on only |
| GroupBy | DataFrameGroupBy | partial | crates/frame/src/frame/ops/groupby.rs; see the rows below |
| SeriesRolling | Rolling | partial | crates/frame/src/frame/series.rs; no center or closed argument |
| Expanding | Expanding | has | crates/frame/src/frame/ops/window.rs |
| Ewm | ExponentialMovingWindow | partial | crates/frame/src/frame/ops/window.rs; with Null, acts as ignore_na=True and gives Null at the Null |
| CsvOptions | read_csv arguments | partial | crates/frame/src/frame/io/csv.rs; options are delimiter, header, quote and skip_blank_lines only; with skip_blank_lines false, a blank line in a file with more than one column gives ShapeMismatch |
| JsonOrient | to_json(orient=) | partial, feature io-extra | crates/frame/src/frame/io/json.rs; orient records, columns or values |
| JsonOptions | read_json and to_json arguments | partial, feature io-extra | crates/frame/src/frame/io/json.rs; see the JSON rows |
| Workbook | pandas.ExcelWriter | partial | crates/frame/src/frame/io/workbook.rs; kit text format, not xlsx |


## DataFrame

| Function | pandas name | State | Evidence |
|---|---|---|---|
| DataFrame::new | DataFrame() | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::from_columns | DataFrame(dict) | partial | crates/frame/src/frame/dataframe.rs; by position, pandas aligns the row labels |
| DataFrame::from_map | DataFrame(dict of lists) | partial | crates/frame/src/frame/dataframe.rs; column order is the HashMap order |
| DataFrame::shape | DataFrame.shape | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::nrows | DataFrame.shape[0] | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::ncols | DataFrame.shape[1] | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::is_empty | DataFrame.empty | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::columns | DataFrame.columns | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::index | DataFrame.index | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::set_index | DataFrame.set_index | partial | crates/frame/src/frame/dataframe.rs; takes an Index, not a column name |
| DataFrame::get | DataFrame[name] | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::col | DataFrame[name] | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::get_columns | DataFrame[list] | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::select | DataFrame.filter(items=) | partial | crates/frame/src/frame/dataframe.rs; no like or regex argument |
| DataFrame::insert | DataFrame.insert | partial | crates/frame/src/frame/dataframe.rs; no loc argument; an existing name is replaced; by position, pandas aligns the row labels |
| DataFrame::drop | DataFrame.pop | partial | crates/frame/src/frame/dataframe.rs; removes and returns one column; no axis argument |
| DataFrame::rename | DataFrame.rename(columns=) | partial | crates/frame/src/frame/dataframe.rs; column names only; a name in the map that is not a column has no effect and gives no error, as in pandas by default |
| DataFrame::iloc_row | DataFrame.iloc[int] | partial | crates/frame/src/frame/dataframe.rs; returns a map, not a Series |
| DataFrame::iloc | DataFrame.iloc[list] | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::loc_row | DataFrame.loc[label] | partial | crates/frame/src/frame/dataframe.rs; returns a map, not a Series; a repeated label is an error |
| DataFrame::loc | DataFrame.loc[list] | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::filter | DataFrame.loc[bool mask] | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::query | DataFrame.query | partial | crates/frame/src/frame/dataframe.rs; takes a closure, not an expression string |
| DataFrame::describe | DataFrame.describe | partial | crates/frame/src/frame/dataframe.rs; numeric columns only; no percentiles argument |
| DataFrame::sort_values | DataFrame.sort_values | partial | crates/frame/src/frame/dataframe.rs; one column; no na_position argument; nulls always last |
| DataFrame::sort_values_by | DataFrame.sort_values(by=, ascending=) | partial | crates/frame/src/frame/dataframe.rs; nulls always last; no na_position argument |
| DataFrame::head | DataFrame.head | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::tail | DataFrame.tail | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::reset_index | DataFrame.reset_index | partial | crates/frame/src/frame/dataframe.rs; drops the old index; it is not kept as a column |
| DataFrame::iterrows | DataFrame.iterrows | partial | crates/frame/src/frame/dataframe.rs; yields a map for each row, not a Series |
| DataFrame::isna | DataFrame.isna | partial | crates/frame/src/frame/dataframe.rs; returns a map of column to bool list, not a DataFrame |
| DataFrame::isna_any | DataFrame.isna().any(axis=1) | partial | crates/frame/src/frame/dataframe.rs; returns one bool per row |
| DataFrame::isna_all | DataFrame.isna().all(axis=1) | partial | crates/frame/src/frame/dataframe.rs; returns one bool per row |
| DataFrame::fillna | DataFrame.fillna(value) | partial | crates/frame/src/frame/dataframe.rs; scalar value only; no method argument |
| DataFrame::fillna_column | DataFrame[col].fillna(value) | partial | crates/frame/src/frame/dataframe.rs; one column; scalar value only |
| DataFrame::dropna | DataFrame.dropna() | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::dropna_all | DataFrame.dropna(how='all') | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::dropna_subset | DataFrame.dropna(subset=) | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::apply | DataFrame.apply | partial | crates/frame/src/frame/dataframe.rs; returns a map of results, not a DataFrame; no axis argument |
| DataFrame::applymap | DataFrame.map | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::concat | pd.concat(axis=0) | partial | crates/frame/src/frame/dataframe.rs; vertical only; columns must match in order; the row labels are kept (string with string, int and range as int; a mix of string and int labels, or only range indexes, gives a new range; an input without rows has no effect on this); no ignore_index |
| DataFrame::from_records | DataFrame.from_records | partial | crates/frame/src/frame/dataframe.rs; column names sorted; a missing value is Null; no index argument |
| DataFrame::to_records | DataFrame.to_dict(orient='records') | partial | crates/frame/src/frame/dataframe.rs; returns maps, not ordered records |
| DataFrame::to_dict | DataFrame.to_dict(orient='list') | has | crates/frame/src/frame/dataframe.rs |
| DataFrame::duplicated | DataFrame.duplicated | partial | crates/frame/src/frame/dataframe.rs; keep is first, last or none; none is keep=False |
| DataFrame::drop_duplicates | DataFrame.drop_duplicates | partial | crates/frame/src/frame/dataframe.rs; keep is first, last or none; none is keep=False |
| DataFrame::corr | DataFrame.corr | partial | crates/frame/src/frame/dataframe.rs; Pearson only; a pair without variance gives 0.0, not NaN |
| DataFrame::pivot | DataFrame.pivot | partial | crates/frame/src/frame/dataframe.rs; no aggregation; a repeated index and column pair is an error, as in pandas; rows and columns in order of first appearance, pandas sorts them |
| DataFrame::melt | DataFrame.melt | partial | crates/frame/src/frame/dataframe.rs; fixed names variable and value; no var_name or value_name argument |
| DataFrame::sample | DataFrame.sample | partial | crates/frame/src/frame/dataframe.rs; fixed seed 42; no replace, frac or weights argument |
| DataFrame::sample_seeded | DataFrame.sample(random_state=) | partial | crates/frame/src/frame/dataframe.rs; no replace, frac or weights argument |
| DataFrame::assign | DataFrame.assign | partial | crates/frame/src/frame/dataframe.rs; takes Series, not callables; replaces existing columns; by position, pandas aligns the row labels |

## Index

| Function | pandas name | State | Evidence |
|---|---|---|---|
| Index::range | RangeIndex | partial | crates/frame/src/frame/index.rs; start is always 0; no step argument |
| Index::int | Index(int64) | has | crates/frame/src/frame/index.rs |
| Index::string | Index(object) | has | crates/frame/src/frame/index.rs |
| Index::len | len(Index) | has | crates/frame/src/frame/index.rs |
| Index::is_empty | Index.empty | has | crates/frame/src/frame/index.rs |
| Index::get_loc | Index.get_loc | partial | crates/frame/src/frame/index.rs; one label only; a repeated label is an error, no slice or bool mask |
| Index::get_label | Index[pos] | has | crates/frame/src/frame/index.rs |
| Index::to_values | Index.tolist | has | crates/frame/src/frame/index.rs |
| Index::to_map | none (kit helper) | has | crates/frame/src/frame/index.rs |
| Index::slice | Index.take | partial | crates/frame/src/frame/index.rs; positions only; a range index becomes an integer index |
| Index::reset | RangeIndex(len) | partial | crates/frame/src/frame/index.rs; returns a range index of the same length |

## MultiIndex

| Function | pandas name | State | Evidence |
|---|---|---|---|
| MultiIndex::new | MultiIndex.from_arrays | has | crates/frame/src/frame/multi_index.rs |
| MultiIndex::nlevels | MultiIndex.nlevels | has | crates/frame/src/frame/multi_index.rs |
| MultiIndex::len | len(MultiIndex) | has | crates/frame/src/frame/multi_index.rs |
| MultiIndex::is_empty | MultiIndex.empty | has | crates/frame/src/frame/multi_index.rs |
| MultiIndex::names | MultiIndex.names | has | crates/frame/src/frame/multi_index.rs |
| MultiIndex::get_level_values | MultiIndex.get_level_values | has | crates/frame/src/frame/multi_index.rs |
| MultiIndex::get_level_index | MultiIndex._get_level_number | has | crates/frame/src/frame/multi_index.rs |
| MultiIndex::get_level_values_by_name | MultiIndex.get_level_values(name) | has | crates/frame/src/frame/multi_index.rs |
| MultiIndex::get_tuple | MultiIndex[pos] | has | crates/frame/src/frame/multi_index.rs |
| MultiIndex::get_locs | MultiIndex.get_locs | partial | crates/frame/src/frame/multi_index.rs; prefix match only; no slice or list; a key that is too long gives no row, pandas raises KeyError |
| MultiIndex::select_level | MultiIndex.xs(value, level=) | partial | crates/frame/src/frame/multi_index.rs; returns row positions, not a frame |
| MultiIndex::swaplevel | MultiIndex.swaplevel | has | crates/frame/src/frame/multi_index.rs |
| MultiIndex::droplevel | MultiIndex.droplevel | has | crates/frame/src/frame/multi_index.rs |
| MultiIndex::reorder_levels | MultiIndex.reorder_levels | has | crates/frame/src/frame/multi_index.rs |
| MultiIndex::unique | MultiIndex.unique | partial | crates/frame/src/frame/multi_index.rs; returns tuples, not an index |
| MultiIndex::slice | MultiIndex.take | partial | crates/frame/src/frame/multi_index.rs; positions only |
| MultiIndex::to_group_map | MultiIndex.groupby | partial | crates/frame/src/frame/multi_index.rs; returns a map of tuples to positions |
| MultiIndex::argsort | MultiIndex.argsort | has | crates/frame/src/frame/multi_index.rs |

## Value

| Function | pandas name | State | Evidence |
|---|---|---|---|
| Value::is_null | pd.isna(value) | has | crates/frame/src/frame/value.rs |
| Value::as_int | none (kit helper) | has | crates/frame/src/frame/value.rs |
| Value::as_float | none (kit helper) | has | crates/frame/src/frame/value.rs |
| Value::as_str | none (kit helper) | has | crates/frame/src/frame/value.rs |
| Value::as_bool | none (kit helper) | has | crates/frame/src/frame/value.rs |

## Series

| Function | pandas name | State | Evidence |
|---|---|---|---|
| Series::new | pd.Series(data) | has | crates/frame/src/frame/series.rs |
| Series::with_name | pd.Series(data, name=) | has | crates/frame/src/frame/series.rs |
| Series::with_index | pd.Series(data, index=) | has | crates/frame/src/frame/series.rs |
| Series::name | Series.name | has | crates/frame/src/frame/series.rs |
| Series::set_name | Series.rename | has | crates/frame/src/frame/series.rs |
| Series::len | len(Series) | has | crates/frame/src/frame/series.rs |
| Series::is_empty | Series.empty | has | crates/frame/src/frame/series.rs |
| Series::index | Series.index | has | crates/frame/src/frame/series.rs |
| Series::iloc | Series.iloc[int] | has | crates/frame/src/frame/series.rs |
| Series::loc | Series.loc[label] | partial | crates/frame/src/frame/series.rs; returns one value, so a repeated label is an error; pandas gives all its values |
| Series::iloc_many | Series.iloc[list] | has | crates/frame/src/frame/series.rs |
| Series::values | Series.values | has | crates/frame/src/frame/series.rs |
| Series::to_f64 | Series.astype(float) | partial | crates/frame/src/frame/series.rs; fails on Null and on text |
| Series::to_i64 | Series.astype(int) | partial | crates/frame/src/frame/series.rs; fails on Null, on text and on a float with no i64 value |
| Series::sum | Series.sum | partial | crates/frame/src/frame/series.rs; always returns a float; skips nulls |
| Series::mean | Series.mean | partial | crates/frame/src/frame/series.rs; error on empty or all-Null input; pandas gives NaN |
| Series::min | Series.min | partial | crates/frame/src/frame/series.rs; error on empty or all-Null input; pandas gives NaN |
| Series::max | Series.max | partial | crates/frame/src/frame/series.rs; error on empty or all-Null input; pandas gives NaN |
| Series::count | Series.count | has | crates/frame/src/frame/series.rs |
| Series::filter | Series[bool mask] | has | crates/frame/src/frame/series.rs |
| Series::map | Series.map(func) | has | crates/frame/src/frame/series.rs |
| Series::reset_index | Series.reset_index | partial | crates/frame/src/frame/series.rs; drops the old index |
| Series::sort | Series.sort_values | partial | crates/frame/src/frame/series.rs; no na_position argument; nulls always last |
| Series::unique | Series.unique | has | crates/frame/src/frame/series.rs |
| Series::value_counts | Series.value_counts | partial | crates/frame/src/frame/series.rs; returns a map, not a sorted Series; counts Null too, pandas leaves it out |
| Series::isna | Series.isna | partial | crates/frame/src/frame/series.rs; returns a bool list, not a Series |
| Series::notna | Series.notna | partial | crates/frame/src/frame/series.rs; returns a bool list, not a Series |
| Series::fillna | Series.fillna | partial | crates/frame/src/frame/series.rs; scalar value only; no method argument |
| Series::ffill | Series.ffill | has | crates/frame/src/frame/series.rs |
| Series::bfill | Series.bfill | has | crates/frame/src/frame/series.rs |
| Series::dropna | Series.dropna | has | crates/frame/src/frame/series.rs |
| Series::interpolate | Series.interpolate | partial | crates/frame/src/frame/series.rs; linear by default; no limit or direction argument |
| Series::interpolate_method | Series.interpolate(method=) | partial | crates/frame/src/frame/series.rs; methods linear, nearest, ffill and bfill only |
| Series::null_count | Series.isna().sum() | has | crates/frame/src/frame/series.rs |
| Series::has_nulls | Series.isna().any() | has | crates/frame/src/frame/series.rs |
| Series::apply | Series.apply | has | crates/frame/src/frame/series.rs |
| Series::cumsum | Series.cumsum | partial | crates/frame/src/frame/series.rs; always returns floats; non-numeric values become Null |
| Series::cumprod | Series.cumprod | partial | crates/frame/src/frame/series.rs; always returns floats; non-numeric values become Null |
| Series::cummax | Series.cummax | partial | crates/frame/src/frame/series.rs; always returns floats; non-numeric values become Null |
| Series::cummin | Series.cummin | partial | crates/frame/src/frame/series.rs; always returns floats; non-numeric values become Null |
| Series::shift | Series.shift | has | crates/frame/src/frame/series.rs |
| Series::diff | Series.diff | partial | crates/frame/src/frame/series.rs; periods must be 0 or more |
| Series::pct_change | Series.pct_change | partial | crates/frame/src/frame/series.rs; periods must be 0 or more; a zero previous value gives Null |
| Series::nlargest | Series.nlargest | partial | crates/frame/src/frame/series.rs; never returns a Null; pandas fills up to n with NaN |
| Series::nsmallest | Series.nsmallest | partial | crates/frame/src/frame/series.rs; never returns a Null; pandas fills up to n with NaN |
| Series::clip | Series.clip | partial | crates/frame/src/frame/series.rs; numeric values only; a bool, other values and Null are kept |
| Series::std | Series.std | partial | crates/frame/src/frame/series.rs; returns an error below 2 values; pandas gives NaN |
| Series::var | Series.var | partial | crates/frame/src/frame/series.rs; returns an error below 2 values; pandas gives NaN |
| Series::median | Series.median | partial | crates/frame/src/frame/series.rs; error on empty or all-Null input; pandas gives NaN |
| Series::rank | Series.rank | partial | crates/frame/src/frame/series.rs; average method, ascending only; a Null stays Null, as pandas gives NaN |
| Series::duplicated | Series.duplicated | partial | crates/frame/src/frame/series.rs; keep is first, last or none; none is keep=False |
| Series::drop_duplicates | Series.drop_duplicates | partial | crates/frame/src/frame/series.rs; keep is first, last or none; none is keep=False |
| Series::isin | Series.isin | has | crates/frame/src/frame/series.rs |
| Series::between | Series.between | has | crates/frame/src/frame/series.rs |
| Series::replace | Series.replace(a, b) | has | crates/frame/src/frame/series.rs |
| Series::replace_map | Series.replace(dict) | has | crates/frame/src/frame/series.rs |
| Series::to_dict | Series.to_dict | has | crates/frame/src/frame/series.rs |
| Series::quantile | Series.quantile | partial | crates/frame/src/frame/series.rs; linear interpolation only; error on empty or all-Null input; pandas gives NaN |
| Series::corr | Series.corr | partial | crates/frame/src/frame/series.rs; returns 0.0 when a series has no variance; pandas gives NaN; by position, pandas aligns the row labels |
| Series::rolling | Series.rolling | partial | crates/frame/src/frame/series.rs; no center or closed argument |
| Series::astype | Series.astype | partial | crates/frame/src/frame/series.rs; dtype names int (i64, int64), float (f64, float64), str (string) and bool only; text that is not a number becomes Null, pandas raises ValueError; as bool, the texts true, 1, false and 0 have a value and other text is Null, pandas gives True for each text that is not empty; a NaN becomes Null except as float; another dtype name is an error |
| Series::where_cond | Series.where | partial | crates/frame/src/frame/series.rs; scalar other only; no callable |
| Series::mask | Series.mask | partial | crates/frame/src/frame/series.rs; scalar other only; no callable |
| Series::abs | Series.abs | has | crates/frame/src/frame/series.rs |
| Series::round | Series.round | partial | crates/frame/src/frame/series.rs; rounds half away from zero; pandas rounds half to even; a bool is kept |
| &Series + &Series | Series + Series | partial | crates/frame/src/frame/series.rs; by position, pandas aligns the row labels; the result is Float |
| &Series - &Series | Series - Series | partial | crates/frame/src/frame/series.rs; by position, pandas aligns the row labels; the result is Float |
| &Series * &Series | Series * Series | partial | crates/frame/src/frame/series.rs; by position, pandas aligns the row labels; the result is Float |
| &Series / &Series | Series / Series | partial | crates/frame/src/frame/series.rs; by position, pandas aligns the row labels; a division by zero is Null, pandas gives an infinity or NaN |

## SeriesRolling

| Function | pandas name | State | Evidence |
|---|---|---|---|
| SeriesRolling::min_periods | Series.rolling(min_periods=) | has | crates/frame/src/frame/series.rs |
| SeriesRolling::sum | Series.rolling().sum | has | crates/frame/src/frame/series.rs |
| SeriesRolling::mean | Series.rolling().mean | has | crates/frame/src/frame/series.rs |
| SeriesRolling::min | Series.rolling().min | has | crates/frame/src/frame/series.rs |
| SeriesRolling::max | Series.rolling().max | has | crates/frame/src/frame/series.rs |
| SeriesRolling::std | Series.rolling().std | has | crates/frame/src/frame/series.rs |
| SeriesRolling::var | Series.rolling().var | has | crates/frame/src/frame/series.rs |

## GroupBy

| Function | pandas name | State | Evidence |
|---|---|---|---|
| GroupBy::new | DataFrame.groupby (object) | has | crates/frame/src/frame/ops/groupby.rs |
| GroupBy::ngroups | GroupBy.ngroups | has | crates/frame/src/frame/ops/groupby.rs |
| GroupBy::groups | GroupBy.groups | partial | crates/frame/src/frame/ops/groupby.rs; returns row positions per key, not labels |
| GroupBy::sum | GroupBy.sum | partial | crates/frame/src/frame/ops/groupby.rs; float result; a non-null String is `TypeMismatch` |
| GroupBy::mean | GroupBy.mean | has | crates/frame/src/frame/ops/groupby.rs |
| GroupBy::count | GroupBy.count | has | crates/frame/src/frame/ops/groupby.rs |
| GroupBy::min | GroupBy.min | has | crates/frame/src/frame/ops/groupby.rs |
| GroupBy::max | GroupBy.max | has | crates/frame/src/frame/ops/groupby.rs |
| GroupBy::first | GroupBy.first | has | crates/frame/src/frame/ops/groupby.rs |
| GroupBy::last | GroupBy.last | has | crates/frame/src/frame/ops/groupby.rs |
| GroupBy::aggregate | GroupBy.agg(func) | partial | crates/frame/src/frame/ops/groupby.rs; one closure per group and column; no named aggregations |
| GroupBy::transform | GroupBy.transform | partial | crates/frame/src/frame/ops/groupby.rs; closure returns an optional value per row |
| GroupBy::filter_groups | GroupBy.filter | has | crates/frame/src/frame/ops/groupby.rs |
| GroupBy::var | GroupBy.var | has | crates/frame/src/frame/ops/groupby.rs |
| GroupBy::std | GroupBy.std | has | crates/frame/src/frame/ops/groupby.rs |
| GroupBy::median | GroupBy.median | has | crates/frame/src/frame/ops/groupby.rs |
| GroupBy::agg | GroupBy.agg(dict) | partial | crates/frame/src/frame/ops/groupby.rs; nine names only: sum, mean, count, min, max, first, last, std, median |
| DataFrame::groupby | DataFrame.groupby | has | crates/frame/src/frame/ops/groupby.rs |

## Joins

| Function | pandas name | State | Evidence |
|---|---|---|---|
| join | pd.merge(how=) | partial | crates/frame/src/frame/ops/join.rs; all non-key right columns get the suffix _right; a key of text only against a key of numbers or booleans is TypeMismatch |
| DataFrame::join | DataFrame.join(how=) | partial | crates/frame/src/frame/ops/join.rs; on only; all non-key right columns get the suffix _right |
| DataFrame::merge | DataFrame.merge(how='inner') | partial | crates/frame/src/frame/ops/join.rs; on only; all non-key right columns get the suffix _right |
| DataFrame::left_join | DataFrame.merge(how='left') | partial | crates/frame/src/frame/ops/join.rs; on only; all non-key right columns get the suffix _right |
| DataFrame::right_join | DataFrame.merge(how='right') | partial | crates/frame/src/frame/ops/join.rs; on only; all non-key right columns get the suffix _right |
| DataFrame::outer_join | DataFrame.merge(how='outer') | partial | crates/frame/src/frame/ops/join.rs; on only; all non-key right columns get the suffix _right |

## Reshape and AggFunc

| Function | pandas name | State | Evidence |
|---|---|---|---|
| reshape::pivot_table | pd.pivot_table | partial | crates/frame/src/frame/ops/reshape.rs; one aggregate function; the count is a float; no margins or fill_value; a pair with only Null values is Null, pandas gives 0 for sum and count |
| reshape::stack | DataFrame.stack | partial | crates/frame/src/frame/ops/reshape.rs; melts to long rows; no MultiIndex result |
| reshape::unstack | DataFrame.unstack | partial | crates/frame/src/frame/ops/reshape.rs; calls pivot; one value column; a repeated index and variable pair is an error |
| reshape::wide_to_long | pd.wide_to_long | partial | crates/frame/src/frame/ops/reshape.rs; the suffix is text and can be any text (pandas: numbers by default, set with suffix=); a column belongs to the longest stub that fits; `i` is one column and can have repeated values, where pandas raises an error |
| reshape::cross_tab | pd.crosstab | partial | crates/frame/src/frame/ops/reshape.rs; two column names only; no margins or normalize; counts are Int and a pair with no row is 0, as in pandas; a value that is only next to a Null keeps a row or column of 0 |
| DataFrame::pivot_table | DataFrame.pivot_table | partial | crates/frame/src/frame/ops/reshape.rs; one aggregate function; the count is a float; no margins or fill_value; a pair with only Null values is Null, pandas gives 0 for sum and count |
| DataFrame::stack | DataFrame.stack | partial | crates/frame/src/frame/ops/reshape.rs; melts to long rows; no MultiIndex result |
| DataFrame::unstack | DataFrame.unstack | partial | crates/frame/src/frame/ops/reshape.rs; calls pivot; one value column; a repeated index and variable pair is an error |
| DataFrame::wide_to_long | pd.wide_to_long | partial | crates/frame/src/frame/ops/reshape.rs; the suffix is text and can be any text (pandas: numbers by default, set with suffix=); a column belongs to the longest stub that fits; `i` is one column and can have repeated values, where pandas raises an error |
| DataFrame::cross_tab | pd.crosstab | partial | crates/frame/src/frame/ops/reshape.rs; two column names only; no margins or normalize; counts are Int and a pair with no row is 0, as in pandas; a value that is only next to a Null keeps a row or column of 0 |

## Expanding and Ewm

| Function | pandas name | State | Evidence |
|---|---|---|---|
| Expanding::new | Series.expanding | has | crates/frame/src/frame/ops/window.rs |
| Expanding::min_periods | Series.expanding(min_periods=) | has | crates/frame/src/frame/ops/window.rs |
| Expanding::sum | Series.expanding().sum | has | crates/frame/src/frame/ops/window.rs |
| Expanding::mean | Series.expanding().mean | has | crates/frame/src/frame/ops/window.rs |
| Expanding::min | Series.expanding().min | has | crates/frame/src/frame/ops/window.rs |
| Expanding::max | Series.expanding().max | has | crates/frame/src/frame/ops/window.rs |
| Expanding::std | Series.expanding().std | has | crates/frame/src/frame/ops/window.rs |
| Expanding::var | Series.expanding().var | has | crates/frame/src/frame/ops/window.rs |
| Ewm::with_span | Series.ewm(span=) | has | crates/frame/src/frame/ops/window.rs |
| Ewm::with_alpha | Series.ewm(alpha=) | has | crates/frame/src/frame/ops/window.rs |
| Ewm::with_halflife | Series.ewm(halflife=) | has | crates/frame/src/frame/ops/window.rs |
| Ewm::min_periods | Series.ewm(min_periods=) | has | crates/frame/src/frame/ops/window.rs |
| Ewm::adjust | Series.ewm(adjust=) | has | crates/frame/src/frame/ops/window.rs |
| Ewm::mean | Series.ewm().mean | partial | crates/frame/src/frame/ops/window.rs; with Null, acts as ignore_na=True and gives Null at the Null |
| Ewm::std | Series.ewm().std | partial | crates/frame/src/frame/ops/window.rs; with Null, acts as ignore_na=True and gives Null at the Null |
| Ewm::var | Series.ewm().var | partial | crates/frame/src/frame/ops/window.rs; with Null, acts as ignore_na=True and gives Null at the Null |
| Series::expanding | Series.expanding | has | crates/frame/src/frame/ops/window.rs |
| Series::ewm_span | Series.ewm(span=) | partial | crates/frame/src/frame/ops/window.rs; with Null, acts as ignore_na=True and gives Null at the Null |
| Series::ewm_alpha | Series.ewm(alpha=) | partial | crates/frame/src/frame/ops/window.rs; with Null, acts as ignore_na=True and gives Null at the Null |
| Series::ewm_halflife | Series.ewm(halflife=) | partial | crates/frame/src/frame/ops/window.rs; with Null, acts as ignore_na=True and gives Null at the Null |

## CSV

| Function | pandas name | State | Evidence |
|---|---|---|---|
| read_csv | pd.read_csv | partial | crates/frame/src/frame/io/csv.rs; reads unquoted NaN text as Null in every column (a quoted "NaN" stays text); a column of integers outside `i64` is text (pandas uses `uint64` when all values fit); no dtype, index_col or na_values argument; the words `NA`, `null` and `None` stay text; a quoted number stays text; a row shorter than the header is ShapeMismatch, not null padding; an empty unquoted header name is `Unnamed: <position>`, a quoted empty one is "" |
| read_csv_with_options | pd.read_csv | partial | crates/frame/src/frame/io/csv.rs; options are delimiter, header, quote and skip_blank_lines only; with skip_blank_lines false, a blank line in a file with more than one column gives ShapeMismatch |
| write_csv | DataFrame.to_csv(index=False) | partial | crates/frame/src/frame/io/csv.rs; no index column is written |
| write_csv_with_options | DataFrame.to_csv | partial | crates/frame/src/frame/io/csv.rs; options are delimiter, header and quote only; skip_blank_lines is a read option and write ignores it; no index; a number or a bool that holds the delimiter is quoted, and `read_csv` reads it back as text |
| DataFrame::read_csv | pd.read_csv | partial | crates/frame/src/frame/io/csv.rs; no dtype, index_col or na_values argument |
| DataFrame::to_csv | DataFrame.to_csv(index=False) | partial | crates/frame/src/frame/io/csv.rs; no index column is written |

## JSON

| Function | pandas name | State | Evidence |
|---|---|---|---|
| read_json | pd.read_json | partial, feature io-extra | crates/frame/src/frame/io/json.rs; orient records, columns or values; nested objects flatten with a dot; orient columns is an object of lists, `{"a":[1,2]}`, and the pandas form `{"a":{"0":1,"1":2}}` is an error |
| read_json_str | pd.read_json (string) | partial, feature io-extra | crates/frame/src/frame/io/json.rs; orient records, columns or values; nested objects flatten with a dot; orient columns is an object of lists, `{"a":[1,2]}`, and the pandas form `{"a":{"0":1,"1":2}}` is an error |
| write_json_str | DataFrame.to_json | partial, feature io-extra | crates/frame/src/frame/io/json.rs; orient records, columns or values; no index argument |
| save_json | DataFrame.to_json (file) | partial, feature io-extra | crates/frame/src/frame/io/json.rs; orient records, columns or values; no index argument |
| DataFrame::read_json | pd.read_json | partial, feature io-extra | crates/frame/src/frame/io/json.rs; orient records, columns or values; nested objects flatten with a dot; orient columns is an object of lists, `{"a":[1,2]}`, and the pandas form `{"a":{"0":1,"1":2}}` is an error |
| DataFrame::from_json | pd.read_json (string) | partial, feature io-extra | crates/frame/src/frame/io/json.rs; orient records, columns or values; nested objects flatten with a dot; orient columns is an object of lists, `{"a":[1,2]}`, and the pandas form `{"a":{"0":1,"1":2}}` is an error |
| DataFrame::to_json | DataFrame.to_json | partial, feature io-extra | crates/frame/src/frame/io/json.rs; orient records, columns or values; no index argument |
| DataFrame::save_json | DataFrame.to_json (file) | partial, feature io-extra | crates/frame/src/frame/io/json.rs; orient records, columns or values; no index argument |

## Workbook

| Function | pandas name | State | Evidence |
|---|---|---|---|
| Workbook::new | pd.ExcelWriter | partial | crates/frame/src/frame/io/workbook.rs; kit text format, not xlsx |
| Workbook::add_sheet | ExcelWriter sheet write | partial | crates/frame/src/frame/io/workbook.rs; kit text format; a name that exists is replaced |
| Workbook::get_sheet | pd.read_excel(sheet_name=) | partial | crates/frame/src/frame/io/workbook.rs; kit text format, not xlsx |
| Workbook::nsheets | len(ExcelFile.sheet_names) | partial | crates/frame/src/frame/io/workbook.rs; kit text format, not xlsx |
| Workbook::sheet_names | ExcelFile.sheet_names | partial | crates/frame/src/frame/io/workbook.rs; kit text format, not xlsx |
| Workbook::iter | none (kit helper) | partial | crates/frame/src/frame/io/workbook.rs; kit text format, not xlsx |
| Workbook::save | ExcelWriter.save | partial | crates/frame/src/frame/io/workbook.rs; kit text format, not xlsx |
| Workbook::load | pd.ExcelFile | partial | crates/frame/src/frame/io/workbook.rs; kit text format, not xlsx |
| Workbook::to_string | none (kit text format) | partial | crates/frame/src/frame/io/workbook.rs; kit text format, not xlsx |
| Workbook::from_string | none (kit text format) | partial | crates/frame/src/frame/io/workbook.rs; kit text format, not xlsx |
| save_workbook | ExcelWriter.save | partial | crates/frame/src/frame/io/workbook.rs; kit text format, not xlsx |
| load_workbook | pd.ExcelFile | partial | crates/frame/src/frame/io/workbook.rs; kit text format, not xlsx |

## Binary format

| Function | pandas name | State | Evidence |
|---|---|---|---|
| write_columnar | DataFrame.to_parquet | partial | crates/frame/src/frame/io/binary.rs; kit binary format, not Parquet; the row labels are not written |
| read_columnar | pd.read_parquet | partial | crates/frame/src/frame/io/binary.rs; kit binary format, not Parquet |
| save_columnar | DataFrame.to_parquet (file) | partial | crates/frame/src/frame/io/binary.rs; kit binary format, not Parquet; the row labels are not written |
| load_columnar | pd.read_parquet (file) | partial | crates/frame/src/frame/io/binary.rs; kit binary format, not Parquet |
| DataFrame::to_columnar | DataFrame.to_parquet | partial | crates/frame/src/frame/io/binary.rs; kit binary format, not Parquet; the row labels are not written |
| DataFrame::read_columnar | pd.read_parquet | partial | crates/frame/src/frame/io/binary.rs; kit binary format, not Parquet |
| DataFrame::to_columnar_bytes | DataFrame.to_parquet (bytes) | partial | crates/frame/src/frame/io/binary.rs; kit binary format, not Parquet; the row labels are not written |
| DataFrame::from_columnar_bytes | pd.read_parquet (bytes) | partial | crates/frame/src/frame/io/binary.rs; kit binary format, not Parquet |

## Table 2: pandas features that kit lacks

| pandas feature | State | Later issue title |
|---|---|---|
| merge_asof | missing | frame: add merge_asof |
| resample | missing | frame: add resample |
| to_parquet | missing | frame: add to_parquet |
| read_parquet | missing | frame: add read_parquet |
| read_excel | missing | frame: add read_excel |
| qcut | missing | frame: add qcut |
| cut | missing | frame: add cut |
| explode | missing | frame: add explode |
| eval | missing | frame: add eval |
| to_datetime | missing | frame: add to_datetime |
| DatetimeIndex | missing | frame: add DatetimeIndex |
| Categorical | missing | frame: add Categorical |
| DataFrame.rolling | missing | frame: add DataFrame.rolling |

Tables are maintained by hand; change a row in the same pull request that changes the code.
