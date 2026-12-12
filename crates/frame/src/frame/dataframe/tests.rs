use super::*;

fn create_test_df() -> DataFrame {
    DataFrame::from_columns(vec![
        ("a", Series::new(vec![1, 2, 3, 4, 5])),
        ("b", Series::new(vec![10.0, 20.0, 30.0, 40.0, 50.0])),
        ("c", Series::new(vec!["x", "y", "z", "x", "y"])),
    ])
    .unwrap()
}

#[test]
fn sample_of_zero_rows_keeps_the_columns() {
    let df = create_test_df();
    for out in [df.sample(0).unwrap(), df.sample_seeded(0, 42).unwrap()] {
        assert_eq!(out.shape(), (0, 3));
        assert_eq!(out.columns(), &["a", "b", "c"]);
        assert_eq!(out.get("b").unwrap().len(), 0);
    }
    // A frame with no rows keeps its columns too.
    let empty = df.head(0).unwrap();
    assert_eq!(empty.sample(3).unwrap().shape(), (0, 3));
}

#[test]
fn test_dataframe_basic() {
    let df = create_test_df();
    assert_eq!(df.shape(), (5, 3));
    assert_eq!(df.columns(), &["a", "b", "c"]);
}

#[test]
fn test_dataframe_get_column() {
    let df = create_test_df();
    let col = df.get("a").unwrap();
    assert_eq!(col.len(), 5);
    assert_eq!(col.iloc(0).unwrap(), &Value::Int(1));
}

#[test]
fn test_dataframe_iloc() {
    let df = create_test_df();
    let row = df.iloc_row(1).unwrap();
    assert_eq!(row.get("a").unwrap(), &Value::Int(2));
    assert_eq!(row.get("b").unwrap(), &Value::Float(20.0));
}

#[test]
fn test_dataframe_filter() {
    let df = create_test_df();
    let mask = vec![true, false, true, false, true];
    let filtered = df.filter(&mask).unwrap();
    assert_eq!(filtered.nrows(), 3);
}

fn nulls_df() -> DataFrame {
    DataFrame::from_columns(vec![
        (
            "a",
            Series::new(vec![Value::Int(3), Value::Null, Value::Int(1)]),
        ),
        (
            "b",
            Series::new(vec![Value::Int(10), Value::Int(20), Value::Int(30)]),
        ),
    ])
    .unwrap()
}

#[test]
fn sort_values_nulls_last() {
    let df = nulls_df();

    let asc = df.sort_values("a", true).unwrap();
    assert_eq!(
        asc.get("a").unwrap().values(),
        &[Value::Int(1), Value::Int(3), Value::Null]
    );
    assert_eq!(
        asc.get("b").unwrap().values(),
        &[Value::Int(30), Value::Int(10), Value::Int(20)]
    );

    let desc = df.sort_values("a", false).unwrap();
    assert_eq!(
        desc.get("a").unwrap().values(),
        &[Value::Int(3), Value::Int(1), Value::Null]
    );
    assert_eq!(
        desc.get("b").unwrap().values(),
        &[Value::Int(10), Value::Int(30), Value::Int(20)]
    );
}

#[test]
fn sort_values_by_nulls_last() {
    let df = nulls_df();
    let sorted = df.sort_values_by(&["a"], &[true]).unwrap();
    assert_eq!(
        sorted.get("a").unwrap().values(),
        &[Value::Int(1), Value::Int(3), Value::Null]
    );
}

#[test]
fn test_dataframe_sort() {
    let df = create_test_df();
    let sorted = df.sort_values("a", false).unwrap();
    assert_eq!(sorted.get("a").unwrap().iloc(0).unwrap(), &Value::Int(5));
}

#[test]
fn test_dataframe_head_tail() {
    let df = create_test_df();
    let head = df.head(2).unwrap();
    assert_eq!(head.nrows(), 2);
    let tail = df.tail(2).unwrap();
    assert_eq!(tail.nrows(), 2);
    assert_eq!(tail.get("a").unwrap().iloc(0).unwrap(), &Value::Int(4));
}

#[test]
fn test_dataframe_select() {
    let df = create_test_df();
    let selected = df.select(&["a", "c"]).unwrap();
    assert_eq!(selected.ncols(), 2);
    assert_eq!(selected.columns(), &["a", "c"]);
}

#[test]
fn test_dataframe_isna() {
    let df = DataFrame::from_columns(vec![
        (
            "a",
            Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]),
        ),
        (
            "b",
            Series::new(vec![Value::Null, Value::Int(2), Value::Int(3)]),
        ),
    ])
    .unwrap();

    let isna = df.isna();
    assert_eq!(isna.get("a").unwrap(), &vec![false, true, false]);
    assert_eq!(isna.get("b").unwrap(), &vec![true, false, false]);
}

#[test]
fn test_dataframe_isna_any() {
    let df = DataFrame::from_columns(vec![
        (
            "a",
            Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]),
        ),
        (
            "b",
            Series::new(vec![Value::Null, Value::Int(2), Value::Int(3)]),
        ),
    ])
    .unwrap();

    let mask = df.isna_any();
    assert_eq!(mask, vec![true, true, false]);
}

#[test]
fn test_dataframe_fillna() {
    let df = DataFrame::from_columns(vec![
        (
            "a",
            Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]),
        ),
        (
            "b",
            Series::new(vec![Value::Float(1.0), Value::Null, Value::Float(3.0)]),
        ),
    ])
    .unwrap();

    let filled = df.fillna(Value::Int(0));
    assert_eq!(filled.get("a").unwrap().iloc(1).unwrap(), &Value::Int(0));
    assert_eq!(filled.get("b").unwrap().iloc(1).unwrap(), &Value::Int(0));
}

#[test]
fn test_dataframe_dropna() {
    let df = DataFrame::from_columns(vec![
        (
            "a",
            Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]),
        ),
        (
            "b",
            Series::new(vec![Value::Int(1), Value::Int(2), Value::Null]),
        ),
    ])
    .unwrap();

    let clean = df.dropna().unwrap();
    assert_eq!(clean.nrows(), 1);
    assert_eq!(clean.get("a").unwrap().iloc(0).unwrap(), &Value::Int(1));
}

#[test]
fn test_dataframe_apply() {
    let df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1.0, 2.0, 3.0])),
        ("b", Series::new(vec![10.0, 20.0, 30.0])),
    ])
    .unwrap();

    let sums = df.apply(|col| col.sum().unwrap_or(0.0));
    assert_eq!(*sums.get("a").unwrap(), 6.0);
    assert_eq!(*sums.get("b").unwrap(), 60.0);
}

#[test]
fn test_dataframe_applymap() {
    let df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1.0, 2.0])),
        ("b", Series::new(vec![3.0, 4.0])),
    ])
    .unwrap();

    let doubled = df.applymap(|v| Value::Float(v.as_float().unwrap_or(0.0) * 2.0));
    assert_eq!(
        doubled.get("a").unwrap().iloc(0).unwrap(),
        &Value::Float(2.0)
    );
    assert_eq!(
        doubled.get("b").unwrap().iloc(1).unwrap(),
        &Value::Float(8.0)
    );
}

#[test]
fn test_dataframe_concat() {
    let df1 = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1, 2])),
        ("b", Series::new(vec![3, 4])),
    ])
    .unwrap();

    let df2 = DataFrame::from_columns(vec![
        ("a", Series::new(vec![5, 6])),
        ("b", Series::new(vec![7, 8])),
    ])
    .unwrap();

    let combined = DataFrame::concat(&[&df1, &df2]).unwrap();
    assert_eq!(combined.nrows(), 4);
    assert_eq!(combined.get("a").unwrap().iloc(2).unwrap(), &Value::Int(5));
}

#[test]
fn concat_keeps_the_row_labels_of_the_inputs() {
    let make = |values: Vec<i64>, index: Index| {
        let mut df = DataFrame::from_columns(vec![("x", Series::new(values))]).unwrap();
        df.set_index(index).unwrap();
        df
    };
    let strings = |labels: &[&str]| Index::string(labels.iter().map(|s| s.to_string()).collect());
    let range = |n| Index::range(n);

    // String and string: the labels are kept in order.
    let a = make(vec![1, 2], strings(&["a", "b"]));
    let b = make(vec![3], strings(&["c"]));
    let both = DataFrame::concat(&[&a, &b]).unwrap();
    assert_eq!(
        both.index().to_values(),
        strings(&["a", "b", "c"]).to_values()
    );

    // Int and range: the labels are kept as ints.
    let a = make(vec![1, 2], Index::int(vec![10, 20]));
    let b = make(vec![3], range(1));
    let both = DataFrame::concat(&[&a, &b]).unwrap();
    assert_eq!(
        both.index().to_values(),
        Index::int(vec![10, 20, 0]).to_values()
    );

    // Range and range: a new range.
    let a = make(vec![1, 2], range(2));
    let b = make(vec![3], range(1));
    let both = DataFrame::concat(&[&a, &b]).unwrap();
    assert_eq!(both.index().to_values(), range(3).to_values());

    // String and int labels have no common type: a new range.
    let a = make(vec![1, 2], strings(&["a", "b"]));
    let b = make(vec![3], Index::int(vec![7]));
    let both = DataFrame::concat(&[&a, &b]).unwrap();
    assert_eq!(both.index().to_values(), range(3).to_values());
}

#[test]
fn from_records_uses_the_keys_of_every_record() {
    let r1 = HashMap::from([("a".to_string(), Value::Int(1))]);
    let r2 = HashMap::from([
        ("a".to_string(), Value::Int(2)),
        ("b".to_string(), Value::Int(3)),
    ]);
    let df = DataFrame::from_records(&[r1, r2]).unwrap();
    assert_eq!(df.columns(), ["a", "b"]);
    assert_eq!(df.get("b").unwrap().values(), &[Value::Null, Value::Int(3)]);
}

#[test]
fn test_dataframe_from_records() {
    let records = vec![
        {
            let mut m = HashMap::new();
            m.insert("a".to_string(), Value::Int(1));
            m.insert("b".to_string(), Value::Int(2));
            m
        },
        {
            let mut m = HashMap::new();
            m.insert("a".to_string(), Value::Int(3));
            m.insert("b".to_string(), Value::Int(4));
            m
        },
    ];

    let df = DataFrame::from_records(&records).unwrap();
    assert_eq!(df.nrows(), 2);
    assert_eq!(df.ncols(), 2);
}

#[test]
fn test_dataframe_to_dict() {
    let df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1, 2])),
        ("b", Series::new(vec![3, 4])),
    ])
    .unwrap();

    let dict = df.to_dict();
    assert_eq!(dict.get("a").unwrap().len(), 2);
}

#[test]
fn test_dataframe_duplicated() {
    let df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1, 1, 2, 2])),
        ("b", Series::new(vec![1, 1, 2, 3])),
    ])
    .unwrap();

    let dups = df.duplicated(None, "first").unwrap();
    assert_eq!(dups, vec![false, true, false, false]);
}

#[test]
fn test_dataframe_drop_duplicates() {
    let df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1, 1, 2])),
        ("b", Series::new(vec![1, 1, 2])),
    ])
    .unwrap();

    let unique = df.drop_duplicates(None, "first").unwrap();
    assert_eq!(unique.nrows(), 2);
}

#[test]
fn test_dataframe_corr() {
    let df = DataFrame::from_columns(vec![
        ("x", Series::new(vec![1.0, 2.0, 3.0, 4.0, 5.0])),
        ("y", Series::new(vec![2.0, 4.0, 6.0, 8.0, 10.0])),
    ])
    .unwrap();

    let corr = df.corr().unwrap();
    assert_eq!(corr.nrows(), 2);
    // Perfect correlation
    let x_y_corr = corr.get("y").unwrap().iloc(0).unwrap().as_float().unwrap();
    assert!(f64::abs(x_y_corr - 1.0) < 1e-10);
}

#[test]
fn test_dataframe_melt() {
    let df = DataFrame::from_columns(vec![
        ("id", Series::new(vec!["a", "b"])),
        ("x", Series::new(vec![1, 2])),
        ("y", Series::new(vec![3, 4])),
    ])
    .unwrap();

    let melted = df.melt(&["id"], &["x", "y"]).unwrap();
    assert_eq!(melted.nrows(), 4);
    assert_eq!(melted.ncols(), 3); // id, variable, value
}

#[test]
fn test_dataframe_sample() {
    let df = DataFrame::from_columns(vec![("a", Series::new(vec![1, 2, 3, 4, 5]))]).unwrap();

    let sample = df.sample(3).unwrap();
    assert_eq!(sample.nrows(), 3);
}

/// Reads an integer column as a Vec, for exact comparisons.
fn int_col(df: &DataFrame, name: &str) -> Vec<i64> {
    let s = df.get(name).unwrap();
    (0..s.len())
        .map(|i| match s.iloc(i).unwrap() {
            Value::Int(v) => *v,
            other => panic!("expected an integer, got {other:?}"),
        })
        .collect()
}

#[test]
fn test_dataframe_sample_seeded() {
    let df = DataFrame::from_columns(vec![("a", Series::new((0..10i64).collect::<Vec<i64>>()))])
        .unwrap();

    assert_eq!(
        int_col(&df.sample_seeded(3, 1).unwrap(), "a"),
        vec![8, 7, 2]
    );
    assert_eq!(
        int_col(&df.sample_seeded(3, 2).unwrap(), "a"),
        vec![6, 3, 2]
    );
    assert_eq!(
        int_col(&df.sample_seeded(3, 1).unwrap(), "a"),
        int_col(&df.sample_seeded(3, 1).unwrap(), "a")
    );
    assert_eq!(
        int_col(&df.sample(3).unwrap(), "a"),
        int_col(&df.sample_seeded(3, 42).unwrap(), "a")
    );
    assert_eq!(int_col(&df.sample(3).unwrap(), "a"), vec![8, 4, 1]);
    assert_eq!(
        int_col(&df.sample_seeded(10, 7).unwrap(), "a"),
        vec![1, 6, 5, 3, 8, 9, 4, 0, 7, 2]
    );
    assert_eq!(df.sample_seeded(0, 1).unwrap().nrows(), 0);
    assert_eq!(df.sample_seeded(99, 1).unwrap().nrows(), 10);
}

#[test]
fn test_dataframe_pivot_column_names() {
    let df = DataFrame::from_columns(vec![
        ("row", Series::new(vec!["a", "a", "b", "b"])),
        ("col", Series::new(vec!["x", "y", "x", "y"])),
        ("val", Series::new(vec![1.0, 2.0, 3.0, 4.0])),
    ])
    .unwrap();

    let pivoted = df.pivot("row", "col", "val").unwrap();
    let expected: Vec<String> = vec!["row".into(), "x".into(), "y".into()];
    assert_eq!(pivoted.columns(), expected.as_slice());
    assert_eq!(pivoted.nrows(), 2);
    assert_eq!(
        pivoted.get("x").unwrap().iloc(0).unwrap(),
        &Value::Float(1.0)
    );
    assert_eq!(
        pivoted.get("x").unwrap().iloc(1).unwrap(),
        &Value::Float(3.0)
    );
}

#[test]
fn test_dataframe_assign() {
    let df = DataFrame::from_columns(vec![("a", Series::new(vec![1, 2, 3]))]).unwrap();

    let df2 = df.assign(vec![("b", Series::new(vec![4, 5, 6]))]).unwrap();
    assert_eq!(df2.ncols(), 2);
    assert!(df2.get("b").is_ok());
}

#[test]
fn test_dataframe_describe() {
    let df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1.0, 2.0, 3.0, 4.0, 5.0])),
        ("b", Series::new(vec![10.0, 20.0, 30.0, 40.0, 50.0])),
    ])
    .unwrap();

    let desc = df.describe();
    assert!(desc.contains_key("a"));
    assert!(desc.contains_key("b"));
    assert_eq!(desc.get("a").unwrap().get("count"), Some(&5.0));
    assert_eq!(desc.get("a").unwrap().get("mean"), Some(&3.0));
}

#[test]
fn test_dataframe_query() {
    let df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1, 2, 3, 4, 5])),
        ("b", Series::new(vec![10, 20, 30, 40, 50])),
    ])
    .unwrap();

    let result = df
        .query(|row| row.get("a").and_then(|v| v.as_int()).unwrap_or(0) > 2)
        .unwrap();
    assert_eq!(result.nrows(), 3); // rows where a > 2
}

#[test]
fn test_dataframe_sort_values_by() {
    let df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![2, 1, 2, 1])),
        ("b", Series::new(vec![20, 10, 10, 20])),
    ])
    .unwrap();

    let sorted = df.sort_values_by(&["a", "b"], &[true, true]).unwrap();
    assert_eq!(sorted.nrows(), 4);
    // Should be sorted by a then b
}

#[test]
fn test_dataframe_reset_index() {
    let mut df = DataFrame::from_columns(vec![("a", Series::new(vec![1, 2, 3]))]).unwrap();

    df.reset_index();
    // Index should be range
    assert_eq!(df.nrows(), 3);
}

#[test]
fn test_dataframe_iterrows() {
    let df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1, 2])),
        ("b", Series::new(vec![3, 4])),
    ])
    .unwrap();

    let rows: Vec<_> = df.iterrows().collect();
    assert_eq!(rows.len(), 2);
    assert!(rows[0].1.contains_key("a"));
    assert!(rows[0].1.contains_key("b"));
}

#[test]
fn test_dataframe_isna_all() {
    let df = DataFrame::from_columns(vec![
        (
            "a",
            Series::new(vec![Value::Null, Value::Int(2), Value::Null]),
        ),
        (
            "b",
            Series::new(vec![Value::Null, Value::Int(3), Value::Int(4)]),
        ),
    ])
    .unwrap();

    let mask = df.isna_all();
    assert_eq!(mask, vec![true, false, false]); // Only first row has all nulls
}

#[test]
fn test_dataframe_fillna_column() {
    let df = DataFrame::from_columns(vec![
        (
            "a",
            Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]),
        ),
        (
            "b",
            Series::new(vec![Value::Float(1.0), Value::Null, Value::Float(3.0)]),
        ),
    ])
    .unwrap();

    let filled = df.fillna_column("a", Value::Int(99)).unwrap();
    assert_eq!(filled.get("a").unwrap().iloc(1).unwrap(), &Value::Int(99));
    // b should still have null
    assert!(filled.get("b").unwrap().iloc(1).unwrap().is_null());
}

#[test]
fn test_dataframe_dropna_subset() {
    let df = DataFrame::from_columns(vec![
        (
            "a",
            Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]),
        ),
        (
            "b",
            Series::new(vec![Value::Int(1), Value::Int(2), Value::Null]),
        ),
    ])
    .unwrap();

    let clean = df.dropna_subset(&["a"]).unwrap();
    assert_eq!(clean.nrows(), 2); // Only row with null in 'a' dropped
}

#[test]
fn test_dataframe_col() {
    let df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1, 2, 3])),
        ("b", Series::new(vec![4, 5, 6])),
    ])
    .unwrap();

    let col_a = df.col("a").unwrap();
    assert_eq!(col_a.len(), 3);
}

#[test]
fn test_dataframe_rename() {
    let mut df = DataFrame::from_columns(vec![("a", Series::new(vec![1, 2, 3]))]).unwrap();

    let mut mapping = HashMap::new();
    mapping.insert("a", "x");
    df.rename(mapping).unwrap();
    assert!(df.get("x").is_ok());
    assert!(df.get("a").is_err());
    assert_eq!(df.get("x").unwrap().name(), Some("x"));
}

#[test]
fn test_dataframe_rename_refuses_duplicate_name() {
    let mut df = DataFrame::from_columns(vec![
        ("k", Series::new(vec![1])),
        ("a", Series::new(vec![10])),
        ("b", Series::new(vec![20])),
    ])
    .unwrap();
    let err = df.rename(HashMap::from([("a", "b")])).unwrap_err();
    assert!(err.to_string().contains("duplicate column name: b"));
    assert_eq!(df.columns(), ["k", "a", "b"]);
    // A swap gives unique names, so it is allowed.
    df.rename(HashMap::from([("a", "b"), ("b", "a")])).unwrap();
    assert_eq!(df.columns(), ["k", "b", "a"]);
    assert_eq!(df.get("b").unwrap().name(), Some("b"));
}

#[test]
fn test_dataframe_loc() {
    let mut df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1, 2, 3])),
        ("b", Series::new(vec![4, 5, 6])),
    ])
    .unwrap();

    let _ = df.set_index(Index::String(vec!["x".into(), "y".into(), "z".into()]));
    let rows = df.loc(&[Value::String("y".into())]).unwrap();
    assert_eq!(rows.nrows(), 1);
    assert!(rows.get("a").is_ok());
}

#[test]
fn test_dataframe_set_index() {
    let mut df = DataFrame::from_columns(vec![("a", Series::new(vec![1, 2, 3]))]).unwrap();

    let _ = df.set_index(Index::String(vec!["x".into(), "y".into(), "z".into()]));
    assert_eq!(df.nrows(), 3);
}

#[test]
fn test_dataframe_to_records() {
    let df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1, 2])),
        ("b", Series::new(vec![3, 4])),
    ])
    .unwrap();

    let records = df.to_records();
    assert_eq!(records.len(), 2);
    assert!(records[0].contains_key("a"));
}

#[test]
fn test_dataframe_pivot() {
    let df = DataFrame::from_columns(vec![
        ("row", Series::new(vec!["a", "a", "b", "b"])),
        ("col", Series::new(vec!["x", "y", "x", "y"])),
        ("val", Series::new(vec![1.0, 2.0, 3.0, 4.0])),
    ])
    .unwrap();

    let pivoted = df.pivot("row", "col", "val").unwrap();
    assert!(pivoted.ncols() >= 2); // At least row + some value columns
}

#[test]
fn test_dataframe_from_map() {
    let mut data = HashMap::new();
    data.insert("a", vec![1, 2, 3]);
    data.insert("b", vec![4, 5, 6]);
    let df = DataFrame::from_map(data).unwrap();
    assert_eq!(df.nrows(), 3);
    assert_eq!(df.ncols(), 2);
}

#[test]
fn test_dataframe_is_empty() {
    let df = DataFrame::from_columns(vec![]).unwrap();
    assert!(df.is_empty());

    let df2 = DataFrame::from_columns(vec![("a", Series::new(vec![1, 2, 3]))]).unwrap();
    assert!(!df2.is_empty());
}

#[test]
fn test_dataframe_index() {
    let df = DataFrame::from_columns(vec![("a", Series::new(vec![1, 2, 3]))]).unwrap();
    assert_eq!(df.index().len(), 3);
}

#[test]
fn test_dataframe_get_columns() {
    let df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1, 2, 3])),
        ("b", Series::new(vec![4, 5, 6])),
        ("c", Series::new(vec![7, 8, 9])),
    ])
    .unwrap();

    let subset = df.get_columns(&["a", "c"]).unwrap();
    assert_eq!(subset.ncols(), 2);
    assert!(subset.get("a").is_ok());
    assert!(subset.get("c").is_ok());
    assert!(subset.get("b").is_err());
}

#[test]
fn test_dataframe_insert() {
    let mut df = DataFrame::from_columns(vec![("a", Series::new(vec![1, 2, 3]))]).unwrap();

    df.insert("b", Series::new(vec![4, 5, 6])).unwrap();
    assert_eq!(df.ncols(), 2);
    assert!(df.get("b").is_ok());
}

#[test]
fn test_dataframe_drop() {
    let mut df = DataFrame::from_columns(vec![
        ("a", Series::new(vec![1, 2, 3])),
        ("b", Series::new(vec![4, 5, 6])),
    ])
    .unwrap();

    let dropped = df.drop("b").unwrap();
    assert_eq!(dropped.len(), 3);
    assert_eq!(df.ncols(), 1);
    assert!(df.get("b").is_err());
}

#[test]
fn fillna_and_applymap_keep_the_row_index() {
    let mut df =
        DataFrame::from_columns(vec![("x", Series::new(vec![Value::Int(1), Value::Null]))])
            .unwrap();
    df.set_index(Index::String(vec!["a".into(), "b".into()]))
        .unwrap();
    let filled = df.fillna(Value::Int(0));
    assert!(matches!(filled.index(), Index::String(l) if l == &["a", "b"]));
    assert_eq!(filled.loc_row(&"b".into()).unwrap()["x"], Value::Int(0));
    let mapped = df.applymap(|v| v.clone());
    assert!(matches!(mapped.index(), Index::String(l) if l == &["a", "b"]));
    assert_eq!(mapped.loc_row(&"a".into()).unwrap()["x"], Value::Int(1));
}

#[test]
fn insert_and_assign_name_the_series_after_the_column() {
    let mut df = DataFrame::from_columns(vec![("a", Series::new(vec![1i64, 2]))]).unwrap();
    df.insert("b", Series::new(vec![3i64, 4])).unwrap();
    assert_eq!(df.get("b").unwrap().name(), Some("b"));
    df.insert("b", Series::with_name(vec![5i64, 6], "x"))
        .unwrap();
    assert_eq!(df.get("b").unwrap().name(), Some("b"));
    let out = df
        .assign(vec![("c", Series::with_name(vec![7i64, 8], "y"))])
        .unwrap();
    assert_eq!(out.get("c").unwrap().name(), Some("c"));
}

#[test]
fn test_sample_position_reaches_rows_above_2_pow_31() {
    for nrows in [1u64, 10, 1 << 31, 1 << 32, 1 << 40] {
        let mut state = 7u64;
        let draws: Vec<u64> = (0..200)
            .map(|_| sample_position(&mut state, nrows))
            .collect();
        assert!(draws.iter().all(|&p| p < nrows));
        if nrows > 1 << 31 {
            assert!(draws.iter().any(|&p| p >= 1 << 31), "nrows {nrows}");
        }
    }
}

#[test]
fn test_column_series_carry_the_frame_index() {
    let mut df = DataFrame::from_columns(vec![("x", Series::new(vec![10i64, 20, 30]))]).unwrap();
    df.set_index(Index::int(vec![100, 200, 300])).unwrap();
    let s = df.get("x").unwrap();
    assert_eq!(s.index().to_values(), df.index().to_values());
    assert_eq!(s.loc(&Value::Int(200)).unwrap(), &Value::Int(20));
    assert!(s.loc(&Value::Int(1)).is_err());

    // insert, iloc and reset_index keep the columns in step with the frame.
    df.insert("y", Series::new(vec![1i64, 2, 3])).unwrap();
    let y = df.get("y").unwrap();
    assert_eq!(y.loc(&Value::Int(300)).unwrap(), &Value::Int(3));
    let sub = df.iloc(&[2, 0]).unwrap();
    let x = sub.get("x").unwrap();
    assert_eq!(x.loc(&Value::Int(100)).unwrap(), &Value::Int(10));
    assert_eq!(x.index().to_values(), sub.index().to_values());
    df.reset_index();
    let x = df.get("x").unwrap();
    assert_eq!(x.loc(&Value::Int(1)).unwrap(), &Value::Int(20));
    assert_eq!(
        df.get("y").unwrap().index().to_values(),
        df.index().to_values()
    );
}

fn assert_columns_carry_index(df: &DataFrame, what: &str) {
    for name in df.columns() {
        assert_eq!(
            df.get(name).unwrap().index().to_values(),
            df.index().to_values(),
            "{what}: column {name} has another index than the frame"
        );
    }
}

fn indexed_frame() -> DataFrame {
    let mut df = DataFrame::from_columns(vec![
        ("x", Series::new(vec![3i64, 1, 2, 1])),
        ("y", Series::new(vec![1.0f64, 2.0, 3.0, 4.0])),
    ])
    .unwrap();
    df.set_index(Index::int(vec![100, 200, 300, 400])).unwrap();
    df
}

#[test]
fn from_columns_gives_every_column_the_frame_index() {
    let s = Series::with_index(vec![1, 2], Index::string(vec!["x".into(), "y".into()])).unwrap();
    let df = DataFrame::from_columns(vec![("a", s)]).unwrap();
    assert_columns_carry_index(&df, "from_columns");
    assert_eq!(
        df.get("a").unwrap().loc(&Value::Int(0)).unwrap(),
        &Value::Int(1)
    );
    assert!(df.get("a").unwrap().loc(&Value::from("x")).is_err());
}

#[test]
fn select_keeps_the_source_index_on_frame_and_columns() {
    let df = indexed_frame();
    let sub = df.select(&["x"]).unwrap();
    assert_eq!(sub.index().to_values(), df.index().to_values());
    assert_columns_carry_index(&sub, "select");
    assert!(df.select(&[]).unwrap().is_empty());
}

#[test]
fn row_selection_works_on_a_frame_without_columns() {
    let mut df = DataFrame::from_columns(vec![("x", Series::new(vec![1i64, 2, 3]))]).unwrap();
    df.drop("x").unwrap();
    assert_eq!(df.head(2).unwrap().shape(), (2, 0));
    assert_eq!(df.tail(1).unwrap().shape(), (1, 0));
    assert_eq!(
        df.iloc(&[2]).unwrap().index().to_values(),
        vec![Value::Int(2)]
    );
    assert_eq!(DataFrame::concat(&[&df, &df]).unwrap().shape(), (6, 0));
}

#[test]
fn every_frame_method_keeps_the_column_index_invariant() {
    let df = indexed_frame();
    assert_columns_carry_index(&df, "source");
    assert_columns_carry_index(&df.iloc(&[3, 0]).unwrap(), "iloc");
    assert_columns_carry_index(&df.head(2).unwrap(), "head");
    assert_columns_carry_index(&df.tail(2).unwrap(), "tail");
    assert_columns_carry_index(&df.loc(&[Value::Int(300)]).unwrap(), "loc");
    assert_columns_carry_index(&df.filter(&[true, false, true, false]).unwrap(), "filter");
    assert_columns_carry_index(&df.sort_values("x", true).unwrap(), "sort_values");
    assert_columns_carry_index(
        &df.sort_values_by(&["x", "y"], &[true, false]).unwrap(),
        "sort_values_by",
    );
    assert_columns_carry_index(&df.sample_seeded(3, 7).unwrap(), "sample_seeded");
    assert_columns_carry_index(&df.sample(2).unwrap(), "sample");
    assert_columns_carry_index(&df.dropna().unwrap(), "dropna");
    assert_columns_carry_index(&df.fillna(Value::Int(0)), "fillna");
    assert_columns_carry_index(
        &df.drop_duplicates(Some(&["x"]), "first").unwrap(),
        "drop_duplicates",
    );
    assert_columns_carry_index(&DataFrame::concat(&[&df, &df]).unwrap(), "concat");
    let mut renamed = df.clone();
    renamed.rename(HashMap::from([("x", "z")])).unwrap();
    assert_columns_carry_index(&renamed, "rename");
    let mut dropped = df.clone();
    dropped.drop("y").unwrap();
    assert_columns_carry_index(&dropped, "drop");
    let mut reset = df.clone();
    reset.reset_index();
    assert_columns_carry_index(&reset, "reset_index");
    assert_columns_carry_index(&df.merge(&df, &["x"]).unwrap(), "merge");
}

/// pandas: `df.loc[["y", "x"]]` gives each row of a repeated label.
#[test]
fn loc_gives_all_rows_of_a_repeated_label() {
    let mut df = DataFrame::from_columns(vec![("v", Series::new(vec![1, 2, 3, 4]))]).unwrap();
    df.set_index(Index::from(vec!["x", "y", "x", "z"])).unwrap();
    let rows = df.loc(&["y".into(), "x".into()]).unwrap();
    assert_eq!(rows.get("v").unwrap().to_i64().unwrap(), [2, 1, 3]);
    let labels: Vec<Value> = vec!["y".into(), "x".into(), "x".into()];
    assert_eq!(rows.index().to_values(), labels);
    assert!(df.loc_row(&"x".into()).is_err());
    assert!(df.get("v").unwrap().loc(&"x".into()).is_err());
    assert_eq!(df.loc_row(&"z".into()).unwrap()["v"], Value::Int(4));
}

/// The generator must mix the seed: people draw again with the seeds 1, 2, 3 and so on.
#[test]
fn samples_of_near_seeds_are_not_related() {
    let df = DataFrame::from_columns(vec![("a", Series::new((0..100i64).collect::<Vec<i64>>()))])
        .unwrap();
    let seeds = 2000u64;
    let golden = 0x9e37_79b9_7f4a_7c15u64;
    for step in [1, 100, 1 << 32, golden] {
        let draws: Vec<Vec<i64>> = (0..seeds)
            .map(|k| int_col(&df.sample_seeded(10, k.wrapping_mul(step)).unwrap(), "a"))
            .collect();
        // The distance between the first rows of two near seeds takes each value.
        let distances: std::collections::HashSet<i64> = draws
            .windows(2)
            .map(|w| (w[1][0] - w[0][0]).rem_euclid(100))
            .collect();
        assert!(distances.len() > 95, "{step}: {}", distances.len());
        // Two near seeds share 10 * 10 / 100 = 1 row on average.
        let shared: usize = draws
            .windows(2)
            .map(|w| w[0].iter().filter(|row| w[1].contains(row)).count())
            .sum();
        let mean = shared as f64 / (seeds - 1) as f64;
        assert!((mean - 1.0).abs() < 0.12, "{step}: {mean}");
        // Chi-square of the first row, and of all rows of the sample. A draw without
        // replacement has 90 / 100 of the variance, so the second mean is near 90.
        for (rows, low, high) in [(1, 50.0, 160.0), (10, 45.0, 145.0)] {
            let mut counts = [0f64; 100];
            for row in draws.iter().flat_map(|d| &d[..rows]) {
                counts[*row as usize] += 1.0;
            }
            let expected = seeds as f64 * rows as f64 / 100.0;
            let chi2: f64 = counts
                .iter()
                .map(|c| (c - expected).powi(2) / expected)
                .sum();
            assert!(low < chi2 && chi2 < high, "{step}, {rows} rows: {chi2}");
        }
    }
}

#[test]
fn a_sample_position_is_uniform_for_a_range_near_2_pow_64() {
    // With the plain remainder, the first third would come up half of the time.
    let nrows = (1u64 << 63) + (1 << 62);
    let mut state = 5;
    let low = (0..9000)
        .filter(|_| sample_position(&mut state, nrows) < nrows / 3)
        .count();
    assert!((2800..3200).contains(&low), "{low}");
}

/// pandas: `KeyError`, also for a frame without rows.
#[test]
fn melt_with_an_unknown_id_column_is_an_error() {
    let df = DataFrame::from_columns(vec![("a", Series::new(vec![1, 2]))]).unwrap();
    for frame in [df.clone(), df.head(0).unwrap()] {
        assert!(frame.melt(&["zz"], &["a"]).is_err());
        assert!(frame.melt(&["a", "zz"], &[]).is_err());
        assert!(frame.melt(&["a"], &[]).is_ok());
    }
}

/// pandas gives an error for `duplicated(subset=[])` and for `drop_duplicates(subset=[])`,
/// and gives each row for `sort_values([])` and `dropna(subset=[])`.
#[test]
fn an_empty_list_of_columns() {
    let df = DataFrame::from_columns(vec![("a", Series::new(vec![2, 1, 2]))]).unwrap();
    for error in [
        df.duplicated(Some(&[]), "first").unwrap_err(),
        df.drop_duplicates(Some(&[]), "first").unwrap_err(),
    ] {
        assert!(matches!(error, FrameError::InvalidOperation(_)), "{error}");
    }
    for same in [df.sort_values_by(&[], &[]), df.dropna_subset(&[])] {
        assert_eq!(
            same.unwrap().get("a").unwrap().values(),
            df.get("a").unwrap().values()
        );
    }
}
