use super::*;

#[test]
fn test_series_basic() {
    let s = Series::new(vec![1, 2, 3, 4, 5]);
    assert_eq!(s.len(), 5);
    assert_eq!(s.iloc(0).unwrap(), &Value::Int(1));
    assert_eq!(s.iloc(4).unwrap(), &Value::Int(5));
}

#[test]
fn test_series_with_name() {
    let s = Series::with_name(vec![1.0, 2.0, 3.0], "values");
    assert_eq!(s.name(), Some("values"));
}

#[test]
fn test_series_sum_mean() {
    let s = Series::new(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(s.sum().unwrap(), 15.0);
    assert_eq!(s.mean().unwrap(), 3.0);
}

#[test]
fn test_series_filter() {
    let s = Series::new(vec![1, 2, 3, 4, 5]);
    let mask = vec![true, false, true, false, true];
    let filtered = s.filter(&mask).unwrap();
    assert_eq!(filtered.len(), 3);
    assert_eq!(filtered.iloc(0).unwrap(), &Value::Int(1));
    assert_eq!(filtered.iloc(1).unwrap(), &Value::Int(3));
    assert_eq!(filtered.iloc(2).unwrap(), &Value::Int(5));
}

#[test]
fn test_series_arithmetic() {
    let a = Series::new(vec![1.0, 2.0, 3.0]);
    let b = Series::new(vec![10.0, 20.0, 30.0]);
    let sum = (&a + &b).unwrap();
    assert_eq!(sum.iloc(0).unwrap(), &Value::Float(11.0));
    assert_eq!(sum.iloc(2).unwrap(), &Value::Float(33.0));
}

#[test]
fn sort_puts_nulls_last() {
    let s = Series::new(vec![Value::Int(3), Value::Null, Value::Int(1)]);
    assert_eq!(
        s.sort(true).values(),
        &[Value::Int(1), Value::Int(3), Value::Null]
    );
    assert_eq!(
        s.sort(false).values(),
        &[Value::Int(3), Value::Int(1), Value::Null]
    );
}

#[test]
fn test_series_sort() {
    let s = Series::new(vec![3, 1, 4, 1, 5, 9, 2, 6]);
    let sorted = s.sort(true);
    assert_eq!(sorted.iloc(0).unwrap(), &Value::Int(1));
    assert_eq!(sorted.iloc(1).unwrap(), &Value::Int(1));
    assert_eq!(sorted.iloc(2).unwrap(), &Value::Int(2));
}

#[test]
fn test_series_unique() {
    let s = Series::new(vec![1, 2, 2, 3, 3, 3]);
    let unique = s.unique();
    assert_eq!(unique.len(), 3);
}

#[test]
fn test_series_isna() {
    let s = Series::new(vec![Value::Int(1), Value::Null, Value::Int(3), Value::Null]);
    let mask = s.isna();
    assert_eq!(mask, vec![false, true, false, true]);
}

#[test]
fn test_series_fillna() {
    let s = Series::new(vec![Value::Int(1), Value::Null, Value::Int(3), Value::Null]);
    let filled = s.fillna(Value::Int(0));
    assert_eq!(filled.iloc(0).unwrap(), &Value::Int(1));
    assert_eq!(filled.iloc(1).unwrap(), &Value::Int(0));
    assert_eq!(filled.iloc(2).unwrap(), &Value::Int(3));
    assert_eq!(filled.iloc(3).unwrap(), &Value::Int(0));
}

#[test]
fn test_series_ffill() {
    let s = Series::new(vec![Value::Int(1), Value::Null, Value::Null, Value::Int(4)]);
    let filled = s.ffill();
    assert_eq!(filled.iloc(1).unwrap(), &Value::Int(1));
    assert_eq!(filled.iloc(2).unwrap(), &Value::Int(1));
}

#[test]
fn test_series_bfill() {
    let s = Series::new(vec![Value::Null, Value::Null, Value::Int(3), Value::Int(4)]);
    let filled = s.bfill();
    assert_eq!(filled.iloc(0).unwrap(), &Value::Int(3));
    assert_eq!(filled.iloc(1).unwrap(), &Value::Int(3));
}

#[test]
fn test_series_dropna() {
    let s = Series::new(vec![Value::Int(1), Value::Null, Value::Int(3), Value::Null]);
    let clean = s.dropna();
    assert_eq!(clean.len(), 2);
    assert_eq!(clean.iloc(0).unwrap(), &Value::Int(1));
    assert_eq!(clean.iloc(1).unwrap(), &Value::Int(3));
}

#[test]
fn test_series_apply() {
    let s = Series::new(vec![1.0, 2.0, 3.0]);
    let doubled = s.apply(|v| Value::Float(v.as_float().unwrap_or(0.0) * 2.0));
    assert_eq!(doubled.iloc(0).unwrap(), &Value::Float(2.0));
    assert_eq!(doubled.iloc(2).unwrap(), &Value::Float(6.0));
}

#[test]
fn test_series_cumsum() {
    let s = Series::new(vec![1.0, 2.0, 3.0, 4.0]);
    let result = s.cumsum();
    assert_eq!(result.iloc(0).unwrap(), &Value::Float(1.0));
    assert_eq!(result.iloc(1).unwrap(), &Value::Float(3.0));
    assert_eq!(result.iloc(2).unwrap(), &Value::Float(6.0));
    assert_eq!(result.iloc(3).unwrap(), &Value::Float(10.0));
}

#[test]
fn test_series_cumprod() {
    let s = Series::new(vec![1.0, 2.0, 3.0, 4.0]);
    let result = s.cumprod();
    assert_eq!(result.iloc(0).unwrap(), &Value::Float(1.0));
    assert_eq!(result.iloc(1).unwrap(), &Value::Float(2.0));
    assert_eq!(result.iloc(2).unwrap(), &Value::Float(6.0));
    assert_eq!(result.iloc(3).unwrap(), &Value::Float(24.0));
}

#[test]
fn cumsum_and_cumprod_skip_a_nan_as_pandas_does() {
    let sum = Series::new(vec![1.0, f64::NAN, 2.0]).cumsum();
    assert_eq!(sum.iloc(0).unwrap(), &Value::Float(1.0));
    assert!(sum.iloc(1).unwrap().as_float().unwrap().is_nan());
    assert_eq!(sum.iloc(2).unwrap(), &Value::Float(3.0));
    let prod = Series::new(vec![2.0, f64::NAN, 3.0]).cumprod();
    assert_eq!(prod.iloc(0).unwrap(), &Value::Float(2.0));
    assert!(prod.iloc(1).unwrap().as_float().unwrap().is_nan());
    assert_eq!(prod.iloc(2).unwrap(), &Value::Float(6.0));
}

#[test]
fn cumprod_gives_null_for_a_null_value() {
    let s = Series::new(vec![Value::Int(2), Value::Null, Value::Int(3)]);
    let prod = s.cumprod();
    assert_eq!(prod.iloc(1).unwrap(), &Value::Null);
    assert_eq!(prod.iloc(2).unwrap(), &Value::Float(6.0));
}

#[test]
fn test_series_shift() {
    let s = Series::new(vec![1, 2, 3, 4, 5]);
    let shifted = s.shift(2);
    assert!(shifted.iloc(0).unwrap().is_null());
    assert!(shifted.iloc(1).unwrap().is_null());
    assert_eq!(shifted.iloc(2).unwrap(), &Value::Int(1));
    assert_eq!(shifted.iloc(4).unwrap(), &Value::Int(3));
}

#[test]
fn test_series_diff() {
    let s = Series::new(vec![1.0, 3.0, 6.0, 10.0]);
    let result = s.diff(1);
    assert!(result.iloc(0).unwrap().is_null());
    assert_eq!(result.iloc(1).unwrap(), &Value::Float(2.0));
    assert_eq!(result.iloc(2).unwrap(), &Value::Float(3.0));
    assert_eq!(result.iloc(3).unwrap(), &Value::Float(4.0));
}

#[test]
fn test_series_pct_change() {
    let s = Series::new(vec![100.0, 110.0, 121.0]);
    let result = s.pct_change(1);
    assert!(result.iloc(0).unwrap().is_null());
    assert!(f64::abs(result.iloc(1).unwrap().as_float().unwrap() - 0.1) < 1e-10);
    assert!(f64::abs(result.iloc(2).unwrap().as_float().unwrap() - 0.1) < 1e-10);
}

#[test]
fn test_series_nlargest_nsmallest() {
    let s = Series::new(vec![3, 1, 4, 1, 5, 9, 2, 6]);
    let largest = s.nlargest(3);
    assert_eq!(largest.len(), 3);
    assert_eq!(largest.iloc(0).unwrap(), &Value::Int(9));
    assert_eq!(largest.iloc(1).unwrap(), &Value::Int(6));
    assert_eq!(largest.iloc(2).unwrap(), &Value::Int(5));

    let smallest = s.nsmallest(3);
    assert_eq!(smallest.iloc(0).unwrap(), &Value::Int(1));
}

#[test]
fn test_series_clip() {
    let s = Series::new(vec![1.0, 5.0, 10.0, 15.0]);
    let clipped = s.clip(3.0, 12.0);
    assert_eq!(clipped.iloc(0).unwrap(), &Value::Float(3.0));
    assert_eq!(clipped.iloc(1).unwrap(), &Value::Float(5.0));
    assert_eq!(clipped.iloc(2).unwrap(), &Value::Float(10.0));
    assert_eq!(clipped.iloc(3).unwrap(), &Value::Float(12.0));
}

#[test]
fn test_series_std_var() {
    let s = Series::new(vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
    let variance = s.var().unwrap();
    let std_dev = s.std().unwrap();
    assert!(f64::abs(variance - 4.571428571428571) < 1e-10);
    assert!(f64::abs(std_dev - 2.138089935299395) < 1e-10);
}

#[test]
fn test_series_median() {
    let s = Series::new(vec![1.0, 3.0, 5.0, 7.0, 9.0]);
    assert_eq!(s.median().unwrap(), 5.0);

    let s2 = Series::new(vec![1.0, 3.0, 5.0, 7.0]);
    assert_eq!(s2.median().unwrap(), 4.0);
}

#[test]
fn test_series_rank() {
    let s = Series::new(vec![3, 1, 4, 1, 5]);
    let ranked = s.rank();
    // Values: 3, 1, 4, 1, 5 -> the two 1s share ranks 1 and 2 (average 1.5)
    assert_eq!(ranked.iloc(0).unwrap(), &Value::Float(3.0));
    assert_eq!(ranked.iloc(1).unwrap(), &Value::Float(1.5));
    assert_eq!(ranked.iloc(2).unwrap(), &Value::Float(4.0));
    assert_eq!(ranked.iloc(3).unwrap(), &Value::Float(1.5));
    assert_eq!(ranked.iloc(4).unwrap(), &Value::Float(5.0));
}

#[test]
fn test_series_rank_ties_average() {
    let ranked = Series::new(vec![1, 1, 2]).rank();
    assert_eq!(ranked.iloc(0).unwrap(), &Value::Float(1.5));
    assert_eq!(ranked.iloc(1).unwrap(), &Value::Float(1.5));
    assert_eq!(ranked.iloc(2).unwrap(), &Value::Float(3.0));
}

#[test]
fn test_series_rank_no_ties() {
    let ranked = Series::new(vec![3, 1, 2]).rank();
    assert_eq!(ranked.iloc(0).unwrap(), &Value::Float(3.0));
    assert_eq!(ranked.iloc(1).unwrap(), &Value::Float(1.0));
    assert_eq!(ranked.iloc(2).unwrap(), &Value::Float(2.0));
}

#[test]
fn test_series_rank_all_tied() {
    let ranked = Series::new(vec![5, 5, 5]).rank();
    assert_eq!(ranked.iloc(0).unwrap(), &Value::Float(2.0));
    assert_eq!(ranked.iloc(1).unwrap(), &Value::Float(2.0));
    assert_eq!(ranked.iloc(2).unwrap(), &Value::Float(2.0));
}

#[test]
fn test_series_duplicated() {
    let s = Series::new(vec![1, 2, 2, 3, 3, 3]);
    let dups = s.duplicated("first").unwrap();
    assert_eq!(dups, vec![false, false, true, false, true, true]);
}

#[test]
fn test_series_drop_duplicates() {
    let s = Series::new(vec![1, 2, 2, 3, 3, 3]);
    let unique = s.drop_duplicates("first").unwrap();
    assert_eq!(unique.len(), 3);
}

#[test]
fn test_series_isin() {
    let s = Series::new(vec![1, 2, 3, 4, 5]);
    let mask = s.isin(&[Value::Int(2), Value::Int(4)]);
    assert_eq!(mask, vec![false, true, false, true, false]);
}

#[test]
fn test_series_between() {
    let s = Series::new(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let mask = s.between(2.0, 4.0);
    assert_eq!(mask, vec![false, true, true, true, false]);
}

#[test]
fn test_series_replace() {
    let s = Series::new(vec![1, 2, 3, 2, 1]);
    let replaced = s.replace(&Value::Int(2), &Value::Int(99));
    assert_eq!(replaced.iloc(1).unwrap(), &Value::Int(99));
    assert_eq!(replaced.iloc(3).unwrap(), &Value::Int(99));
}

#[test]
fn test_series_quantile() {
    let s = Series::new(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(s.quantile(0.0).unwrap(), 1.0);
    assert_eq!(s.quantile(0.5).unwrap(), 3.0);
    assert_eq!(s.quantile(1.0).unwrap(), 5.0);
}

#[test]
fn test_series_corr() {
    let x = Series::new(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let y = Series::new(vec![2.0, 4.0, 6.0, 8.0, 10.0]);
    let corr = x.corr(&y).unwrap();
    assert!(f64::abs(corr - 1.0) < 1e-10); // Perfect correlation
}

// Phase 2 interpolation tests
#[test]
fn test_series_interpolate_linear() {
    let s = Series::new(vec![
        Value::Float(1.0),
        Value::Null,
        Value::Float(3.0),
        Value::Null,
        Value::Float(5.0),
    ]);
    let filled = s.interpolate();
    assert_eq!(filled.iloc(1).unwrap(), &Value::Float(2.0));
    assert_eq!(filled.iloc(3).unwrap(), &Value::Float(4.0));
}

#[test]
fn test_series_interpolate_nearest() {
    let s = Series::new(vec![
        Value::Float(1.0),
        Value::Null,
        Value::Null,
        Value::Float(10.0),
    ]);
    let filled = s.interpolate_method("nearest").unwrap();
    // Position 1 is closer to 0 (1.0), position 2 is closer to 3 (10.0)
    assert!(filled.iloc(1).unwrap().as_float().is_some());
    assert!(filled.iloc(2).unwrap().as_float().is_some());
}

#[test]
fn test_series_interpolate_nearest_keeps_edge_nulls() {
    // pandas: [NaN, 1, 1, 3, NaN]. Leading and trailing nulls stay null.
    let s = Series::new(vec![
        Value::Null,
        Value::Float(1.0),
        Value::Null,
        Value::Float(3.0),
        Value::Null,
    ]);
    let filled = s.interpolate_method("nearest").unwrap();
    assert!(filled.iloc(0).unwrap().is_null());
    assert_eq!(filled.iloc(1).unwrap(), &Value::Float(1.0));
    assert_eq!(filled.iloc(2).unwrap(), &Value::Float(1.0));
    assert_eq!(filled.iloc(3).unwrap(), &Value::Float(3.0));
    assert!(filled.iloc(4).unwrap().is_null());
}

#[test]
fn test_series_null_count() {
    let s = Series::new(vec![Value::Int(1), Value::Null, Value::Int(3), Value::Null]);
    assert_eq!(s.null_count(), 2);
    assert!(s.has_nulls());
}

#[test]
fn test_series_no_nulls() {
    let s = Series::new(vec![1, 2, 3]);
    assert_eq!(s.null_count(), 0);
    assert!(!s.has_nulls());
}

#[test]
fn test_series_cummax() {
    let s = Series::new(vec![1.0, 3.0, 2.0, 5.0, 4.0]);
    let result = s.cummax();
    assert_eq!(result.iloc(0).unwrap(), &Value::Float(1.0));
    assert_eq!(result.iloc(1).unwrap(), &Value::Float(3.0));
    assert_eq!(result.iloc(2).unwrap(), &Value::Float(3.0));
    assert_eq!(result.iloc(3).unwrap(), &Value::Float(5.0));
    assert_eq!(result.iloc(4).unwrap(), &Value::Float(5.0));
}

#[test]
fn test_series_cummin() {
    let s = Series::new(vec![5.0, 3.0, 4.0, 1.0, 2.0]);
    let result = s.cummin();
    assert_eq!(result.iloc(0).unwrap(), &Value::Float(5.0));
    assert_eq!(result.iloc(1).unwrap(), &Value::Float(3.0));
    assert_eq!(result.iloc(2).unwrap(), &Value::Float(3.0));
    assert_eq!(result.iloc(3).unwrap(), &Value::Float(1.0));
    assert_eq!(result.iloc(4).unwrap(), &Value::Float(1.0));
}

#[test]
fn test_series_value_counts() {
    let s = Series::new(vec!["a", "b", "a", "c", "a", "b"]);
    let counts = s.value_counts();
    assert_eq!(counts.get(&Value::String("a".into())), Some(&3));
    assert_eq!(counts.get(&Value::String("b".into())), Some(&2));
    assert_eq!(counts.get(&Value::String("c".into())), Some(&1));
}

#[test]
fn test_series_notna() {
    let s = Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]);
    let result = s.notna();
    assert_eq!(result, vec![true, false, true]);
}

#[test]
fn test_series_values() {
    let s = Series::new(vec![1, 2, 3]);
    let vals = s.values();
    assert_eq!(vals.len(), 3);
    assert_eq!(vals[0], Value::Int(1));
}

#[test]
fn test_series_to_f64() {
    let s = Series::new(vec![1.0, 2.0, 3.0]);
    let vals = s.to_f64().unwrap();
    assert_eq!(vals, vec![1.0, 2.0, 3.0]);
}

#[test]
fn test_series_to_i64() {
    let s = Series::new(vec![1, 2, 3]);
    let vals = s.to_i64().unwrap();
    assert_eq!(vals, vec![1, 2, 3]);
}

#[test]
fn test_series_iloc_many() {
    let s = Series::new(vec![10, 20, 30, 40, 50]);
    let result = s.iloc_many(&[0, 2, 4]).unwrap();
    assert_eq!(result.len(), 3);
    assert_eq!(result.iloc(0).unwrap(), &Value::Int(10));
    assert_eq!(result.iloc(1).unwrap(), &Value::Int(30));
    assert_eq!(result.iloc(2).unwrap(), &Value::Int(50));
}

#[test]
fn test_series_set_name() {
    let mut s = Series::new(vec![1, 2, 3]);
    s.set_name("my_series");
    assert_eq!(s.name(), Some("my_series"));
}

#[test]
fn test_series_with_index() {
    let s = Series::with_index(
        vec![1, 2, 3],
        Index::String(vec!["a".into(), "b".into(), "c".into()]),
    )
    .unwrap();
    assert_eq!(s.index().len(), 3);
}

#[test]
fn test_series_astype() {
    let s = Series::new(vec![1, 2, 3]);
    let floats = s.astype("float").unwrap();
    assert_eq!(floats.iloc(0).unwrap(), &Value::Float(1.0));
}

#[test]
fn test_series_round() {
    let s = Series::new(vec![1.234, 2.567, 3.891]);
    let rounded = s.round(1);
    assert_eq!(rounded.iloc(0).unwrap(), &Value::Float(1.2));
    assert_eq!(rounded.iloc(1).unwrap(), &Value::Float(2.6));
}

#[test]
fn test_series_mask() {
    let s = Series::new(vec![1, 2, 3, 4, 5]);
    let masked = s
        .mask(&[false, true, false, true, false], &Value::Int(0))
        .unwrap();
    assert_eq!(masked.iloc(0).unwrap(), &Value::Int(1));
    assert_eq!(masked.iloc(1).unwrap(), &Value::Int(0));
    assert_eq!(masked.iloc(2).unwrap(), &Value::Int(3));
    assert_eq!(masked.iloc(3).unwrap(), &Value::Int(0));
}

#[test]
fn test_series_where_cond() {
    let s = Series::new(vec![1, 2, 3, 4, 5]);
    let result = s
        .where_cond(&[true, false, true, false, true], &Value::Int(-1))
        .unwrap();
    assert_eq!(result.iloc(0).unwrap(), &Value::Int(1));
    assert_eq!(result.iloc(1).unwrap(), &Value::Int(-1));
    assert_eq!(result.iloc(2).unwrap(), &Value::Int(3));
}

#[test]
fn test_series_replace_map() {
    let s = Series::new(vec![1, 2, 3, 2, 1]);
    let mut replacements = std::collections::HashMap::new();
    replacements.insert(Value::Int(1), Value::Int(10));
    replacements.insert(Value::Int(2), Value::Int(20));
    let result = s.replace_map(&replacements);
    assert_eq!(result.iloc(0).unwrap(), &Value::Int(10));
    assert_eq!(result.iloc(1).unwrap(), &Value::Int(20));
    assert_eq!(result.iloc(2).unwrap(), &Value::Int(3)); // unchanged
}

#[test]
fn test_series_rolling() {
    let s = Series::new(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let result = s.rolling(3).mean();
    // First two values should be null (not enough data)
    assert!(result.iloc(0).unwrap().is_null());
    assert!(result.iloc(1).unwrap().is_null());
    // Third value: mean(1, 2, 3) = 2.0
    assert_eq!(result.iloc(2).unwrap(), &Value::Float(2.0));
}

#[test]
fn test_series_min_periods() {
    let s = Series::new(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let result = s.rolling(3).min_periods(2).mean();
    // With min_periods=2, we should get results starting from index 1
    assert!(result.iloc(0).unwrap().is_null()); // Only 1 value
    assert!(!result.iloc(1).unwrap().is_null()); // 2 values >= min_periods
}

#[test]
fn test_series_loc() {
    let s = Series::with_index(
        vec![10, 20, 30],
        Index::String(vec!["a".into(), "b".into(), "c".into()]),
    )
    .unwrap();

    let val = s.loc(&Value::String("b".into())).unwrap();
    assert_eq!(val, &Value::Int(20));
}

#[test]
fn test_series_reset_index() {
    let mut s = Series::with_index(
        vec![10, 20, 30],
        Index::String(vec!["a".into(), "b".into(), "c".into()]),
    )
    .unwrap();

    s.reset_index();
    assert_eq!(s.index().len(), 3);
    // Index should now be Range type
}

#[test]
fn shift_by_more_than_len_gives_all_null() {
    let s = Series::new(vec![Value::Int(1), Value::Int(2), Value::Int(3)]);
    let forward = s.shift(5);
    let backward = s.shift(-5);
    assert_eq!(forward.len(), 3);
    assert_eq!(backward.len(), 3);
    for i in 0..3 {
        assert!(forward.iloc(i).unwrap().is_null());
        assert!(backward.iloc(i).unwrap().is_null());
    }
}

#[test]
fn min_and_max_skip_nulls() {
    let s = Series::new(vec![
        Value::Int(4),
        Value::Null,
        Value::Int(2),
        Value::Int(9),
    ]);
    assert_eq!(s.min().unwrap(), Value::Int(2));
    assert_eq!(s.max().unwrap(), Value::Int(9));
}

#[test]
fn min_and_max_of_only_nulls_fail() {
    let s = Series::new(vec![Value::Null, Value::Null]);
    assert!(s.min().is_err());
    assert!(s.max().is_err());
}

#[test]
fn count_ignores_nulls() {
    let s = Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]);
    assert_eq!(s.count(), 2);
}

#[test]
fn map_keeps_name_and_applies_function() {
    let s = Series::with_name(vec![1, 2, 3], "n");
    let doubled = s.map(|v| match v {
        Value::Int(x) => Value::Int(x * 2),
        other => other.clone(),
    });
    assert_eq!(doubled.name(), Some("n"));
    assert_eq!(
        doubled.values(),
        &[Value::Int(2), Value::Int(4), Value::Int(6)]
    );
}

#[test]
fn to_dict_maps_labels_to_values() {
    let s = Series::new(vec![10, 20]);
    let d = s.to_dict();
    assert_eq!(d.len(), 2);
    assert_eq!(d.get(&Value::Int(0)), Some(&Value::Int(10)));
    assert_eq!(d.get(&Value::Int(1)), Some(&Value::Int(20)));
}

#[test]
fn arithmetic_rejects_length_mismatch() {
    let a = Series::new(vec![1.0, 2.0]);
    let b = Series::new(vec![1.0]);
    assert!((&a + &b).is_err());
    assert!((&a - &b).is_err());
    assert!((&a * &b).is_err());
    assert!((&a / &b).is_err());
}

#[test]
fn division_by_zero_gives_null() {
    let a = Series::new(vec![1.0, 4.0]);
    let b = Series::new(vec![0.0, 2.0]);
    let q = (&a / &b).unwrap();
    assert_eq!(q.iloc(0).unwrap(), &Value::Null);
    assert_eq!(q.iloc(1).unwrap(), &Value::Float(2.0));
}

#[test]
fn with_index_rejects_length_mismatch() {
    assert!(Series::with_index(vec![1, 2], Index::Range(3)).is_err());
}

#[test]
fn is_empty_reports_zero_length() {
    assert!(Series::new(Vec::<i32>::new()).is_empty());
    assert!(!Series::new(vec![1]).is_empty());
}

#[test]
fn loc_finds_label_and_rejects_missing_label() {
    let s = Series::new(vec![1, 2]);
    assert_eq!(s.loc(&Value::Int(1)).unwrap(), &Value::Int(2));
    assert!(s.loc(&Value::Int(9)).is_err());
}

#[test]
fn iloc_many_keeps_order_and_rejects_out_of_bounds() {
    let s = Series::with_name(vec![10, 20, 30], "x");
    let picked = s.iloc_many(&[2, 0]).unwrap();
    assert_eq!(picked.name(), Some("x"));
    assert_eq!(picked.values(), &[Value::Int(30), Value::Int(10)]);
    assert!(s.iloc_many(&[0, 5]).is_err());
}

#[test]
fn numeric_conversions_reject_text() {
    let text = Series::new(vec![Value::String("a".to_string())]);
    assert!(text.to_f64().is_err());
    assert!(text.to_i64().is_err());
    assert_eq!(
        Series::new(vec![1, 2]).to_i64().unwrap(),
        vec![1_i64, 2_i64]
    );
}

#[test]
fn reductions_reject_text_and_all_null_input() {
    let text = Series::new(vec![Value::String("a".to_string())]);
    assert!(text.sum().is_err());
    assert!(text.mean().is_err());
    let nulls = Series::new(vec![Value::Null]);
    assert!(nulls.mean().is_err());
}

#[test]
fn filter_rejects_mask_of_wrong_length() {
    let s = Series::new(vec![1, 2]);
    assert!(s.filter(&[true]).is_err());
}

#[test]
fn clip_bounds_numbers_and_keeps_text() {
    let s = Series::new(vec![
        Value::Float(1.0),
        Value::Float(5.0),
        Value::Float(10.0),
    ]);
    assert_eq!(
        s.clip(2.0, 8.0).values(),
        &[Value::Float(2.0), Value::Float(5.0), Value::Float(8.0)]
    );
    // pandas: pd.Series([1.0, 5.0, 10.0]).clip(8, 2)
    assert_eq!(s.clip(8.0, 2.0).values(), s.clip(2.0, 8.0).values());
    assert_eq!(s.clip(f64::NAN, 8.0).values()[0], Value::Float(1.0));
    let text = Series::new(vec![Value::String("x".to_string())]);
    assert_eq!(
        text.clip(0.0, 1.0).values(),
        &[Value::String("x".to_string())]
    );
}

#[test]
fn std_and_var_use_sample_formula() {
    let s = Series::new(vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
    assert!((s.var().unwrap() - 32.0 / 7.0).abs() < 1e-12);
    assert!((s.std().unwrap() - (32.0_f64 / 7.0).sqrt()).abs() < 1e-12);
}

#[test]
fn std_and_var_need_two_values() {
    let s = Series::new(vec![1.0]);
    assert!(s.std().is_err());
    assert!(s.var().is_err());
}

#[test]
fn median_odd_even_and_empty() {
    assert_eq!(Series::new(vec![3.0, 1.0, 2.0]).median().unwrap(), 2.0);
    assert_eq!(Series::new(vec![1.0, 2.0, 3.0, 4.0]).median().unwrap(), 2.5);
    assert!(Series::new(Vec::<f64>::new()).median().is_err());
    assert!(Series::new(vec![Value::Null]).median().is_err());
}

#[test]
fn duplicated_supports_last_and_all() {
    let s = Series::new(vec![1, 2, 1, 3, 2]);
    assert_eq!(
        s.duplicated("last").unwrap(),
        vec![true, true, false, false, false]
    );
    assert_eq!(
        s.duplicated("first").unwrap(),
        vec![false, false, true, false, true]
    );
    for keep in ["none", "all"] {
        let marks = s.duplicated(keep).unwrap();
        assert_eq!(marks, vec![true, true, true, false, true]);
    }
}

#[test]
fn drop_duplicates_keeps_first_occurrence() {
    let s = Series::new(vec![1, 2, 1, 3]);
    assert_eq!(
        s.drop_duplicates("first").unwrap().values(),
        &[Value::Int(1), Value::Int(2), Value::Int(3)]
    );
}

#[test]
fn quantile_interpolates_and_rejects_bad_input() {
    let s = Series::new(vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(s.quantile(0.0).unwrap(), 1.0);
    assert_eq!(s.quantile(0.5).unwrap(), 2.5);
    assert_eq!(s.quantile(1.0).unwrap(), 4.0);
    assert!(s.quantile(1.5).is_err());
    assert!(Series::new(vec![Value::Null]).quantile(0.5).is_err());
}

#[test]
fn corr_handles_linear_constant_and_bad_input() {
    let x = Series::new(vec![1.0, 2.0, 3.0]);
    let y = Series::new(vec![2.0, 4.0, 6.0]);
    assert!((x.corr(&y).unwrap() - 1.0).abs() < 1e-12);

    let flat = Series::new(vec![1.0, 1.0, 1.0]);
    assert_eq!(flat.corr(&y).unwrap(), 0.0);

    assert!(Series::new(vec![1.0])
        .corr(&Series::new(vec![2.0]))
        .is_err());
    assert!(x.corr(&Series::new(vec![1.0])).is_err());
    let text = Series::new(vec![Value::String("a".to_string()); 3]);
    assert!(text.corr(&y).is_err());
}

/// Equal values have no correlation, also when their mean has a rounding error. The size of
/// the values does not change the result (#1648).
#[test]
fn corr_of_equal_values_is_zero_and_the_scale_does_not_matter() {
    let y = Series::new(vec![2.0, 4.0, 7.0]);
    let flat = Series::new(vec![0.1; 3]);
    assert_eq!(flat.corr(&flat).unwrap(), 0.0);
    assert_eq!(flat.corr(&y).unwrap(), 0.0);
    assert_eq!(y.corr(&flat).unwrap(), 0.0);
    for scale in [1e-200, 1.0, 1e200] {
        let x = Series::new(vec![scale, 2.0 * scale, 3.5 * scale]);
        assert!((x.corr(&y).unwrap() - 1.0).abs() < 1e-12, "{scale}");
    }
}

#[test]
fn corr_skips_a_null_pair_and_rejects_text_in_other() {
    let x = Series::new(vec![Value::Float(1.0), Value::Null, Value::Float(3.0)]);
    let y = Series::new(vec![2.0, 5.0, 6.0]);
    // The row with a null is skipped: (1, 2) and (3, 6) are on one line.
    assert!((x.corr(&y).unwrap() - 1.0).abs() < 1e-12);

    let text = Series::new(vec![Value::String("a".to_string()); 3]);
    assert!(matches!(
        y.corr(&text),
        Err(FrameError::TypeMismatch(msg)) if msg == "cannot convert to f64"
    ));
}

#[test]
fn astype_converts_each_dtype() {
    assert_eq!(
        Series::new(vec![Value::Int(3)])
            .astype("int")
            .unwrap()
            .values(),
        &[Value::Int(3)]
    );
    assert_eq!(
        Series::new(vec![Value::Int(2)])
            .astype("f64")
            .unwrap()
            .values(),
        &[Value::Float(2.0)]
    );
    assert_eq!(
        Series::new(vec![Value::Bool(true)])
            .astype("f64")
            .unwrap()
            .values(),
        &[Value::Float(1.0)]
    );
    assert_eq!(
        Series::new(vec![Value::Int(7)])
            .astype("str")
            .unwrap()
            .values(),
        &[Value::String("7".to_string())]
    );
    assert_eq!(
        Series::new(vec![Value::Bool(false)])
            .astype("bool")
            .unwrap()
            .values(),
        &[Value::Bool(false)]
    );
    for name in ["int", "i64", "int64"] {
        let ints = Series::new(vec![2.0]).astype(name).unwrap();
        assert_eq!(ints.values(), &[Value::Int(2)]);
    }
    for name in ["float", "f64", "float64"] {
        let floats = Series::new(vec!["2"]).astype(name).unwrap();
        assert_eq!(floats.values(), &[Value::Float(2.0)]);
    }
}

/// pandas: `TypeError: data type 'unknown' not understood`.
#[test]
fn an_unknown_option_name_is_an_error() {
    let s = Series::new(vec![1, 1]);
    for (error, what) in [
        (s.astype("unknown").unwrap_err(), "unknown dtype"),
        (s.duplicated("First").unwrap_err(), "keep must be"),
        (s.drop_duplicates("False").unwrap_err(), "keep must be"),
        (
            s.interpolate_method("cubic").unwrap_err(),
            "unknown interpolation method",
        ),
    ] {
        assert!(error.to_string().contains(what), "{error}");
    }
    for method in ["linear", "ffill", "bfill", "nearest"] {
        assert_eq!(s.interpolate_method(method).unwrap().values(), s.values());
    }
}

/// pandas: `pd.Series([1.0, None]).astype(str)` gives `['1.0', nan]`.
#[test]
fn astype_keeps_a_null_in_each_type() {
    let s = Series::new(vec![Value::Int(1), Value::Null]);
    for dtype in ["int", "float", "str", "bool"] {
        let out = s.astype(dtype).unwrap();
        assert_eq!(out.isna(), [false, true], "{dtype}");
    }
}

/// pandas: `pd.Series([1.0, nan]).astype(str)` gives `['1.0', nan]`, with a missing value.
#[test]
fn astype_makes_a_nan_null() {
    let numbers = Series::new(vec![1.0, f64::NAN]);
    for dtype in ["int", "str", "bool"] {
        assert_eq!(
            numbers.astype(dtype).unwrap().isna(),
            [false, true],
            "{dtype}"
        );
    }
    assert!(matches!(
        numbers.astype("float").unwrap().iloc(1),
        Ok(Value::Float(f)) if f.is_nan()
    ));
    let text = Series::new(vec!["1", "NaN", "-nan", "a"]);
    for dtype in ["int", "float"] {
        assert_eq!(
            text.astype(dtype).unwrap().isna(),
            [false, true, true, true],
            "{dtype}"
        );
    }
}

#[test]
fn where_cond_keeps_true_and_replaces_false() {
    let s = Series::new(vec![1, 2, 3]);
    assert_eq!(
        s.where_cond(&[true, false, true], &Value::Int(0))
            .unwrap()
            .values(),
        &[Value::Int(1), Value::Int(0), Value::Int(3)]
    );
}

#[test]
fn abs_keeps_non_numbers() {
    // A series of mixed types becomes all text, so the numbers are text too.
    let s = Series::new(vec![
        Value::Int(-2),
        Value::Float(-1.5),
        Value::String("t".to_string()),
    ]);
    assert_eq!(
        s.abs().values(),
        &[
            Value::String("-2".to_string()),
            Value::String("-1.5".to_string()),
            Value::String("t".to_string())
        ]
    );
}

#[test]
fn round_rounds_numbers_and_keeps_text() {
    let r = Series::new(vec![Value::Float(1.2345)]).round(2);
    assert!(matches!(r.iloc(0).unwrap(), Value::Float(f) if (f - 1.23).abs() < 1e-12));
    let t = Series::new(vec![Value::String("t".to_string())]).round(2);
    assert_eq!(t.iloc(0).unwrap(), &Value::String("t".to_string()));
}

#[test]
fn sub_and_mul_compute_elementwise() {
    let a = Series::new(vec![5.0, 3.0]);
    let b = Series::new(vec![1.0, 1.0]);
    assert_eq!(
        (&a - &b).unwrap().values(),
        &[Value::Float(4.0), Value::Float(2.0)]
    );
    let c = Series::new(vec![2.0, 3.0]);
    let d = Series::new(vec![4.0, 5.0]);
    assert_eq!(
        (&c * &d).unwrap().values(),
        &[Value::Float(8.0), Value::Float(15.0)]
    );
}

#[test]
fn arithmetic_gives_null_for_null_operands() {
    let a = Series::new(vec![Value::Null, Value::Int(1)]);
    let b = Series::new(vec![Value::Int(1), Value::Int(2)]);
    assert_eq!(
        (&a + &b).unwrap().values(),
        &[Value::Null, Value::Float(3.0)]
    );
    assert_eq!(
        (&a - &b).unwrap().values(),
        &[Value::Null, Value::Float(-1.0)]
    );
    assert_eq!(
        (&a * &b).unwrap().values(),
        &[Value::Null, Value::Float(2.0)]
    );
}

#[test]
fn column_int_with_null() {
    let s = Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]);
    assert_eq!(
        s.column(),
        &Column::from_ints(vec![1, 0, 3], vec![false, true, false]).unwrap()
    );
    assert_eq!(s.values(), &[Value::Int(1), Value::Null, Value::Int(3)]);
    assert_eq!(s.iloc(1).unwrap(), &Value::Null);
}

#[test]
fn column_float_with_nan_and_null() {
    let s = Series::new(vec![Value::Float(1.5), Value::Float(f64::NAN), Value::Null]);
    assert!(s.column().as_floats().is_some());
    assert_eq!(s.column().nulls(), &[false, false, true]);
}

#[test]
fn column_str_and_bool() {
    assert_eq!(
        Series::new(vec!["a", "b"]).column(),
        &Column::from_strings(vec!["a".to_string(), "b".to_string()], vec![false, false]).unwrap()
    );
    assert_eq!(
        Series::new(vec![true, false]).column(),
        &Column::from_bools(vec![true, false], vec![false, false]).unwrap()
    );
}

#[test]
fn mixed_int_float_series_is_float() {
    assert_eq!(
        Series::new(vec![Value::Int(1), Value::Float(2.5)]).values(),
        &[Value::Float(1.0), Value::Float(2.5)]
    );
}

#[test]
fn mixed_text_series_is_text() {
    assert_eq!(
        Series::new(vec![Value::Int(1), Value::String("x".to_string())]).values(),
        &[
            Value::String("1".to_string()),
            Value::String("x".to_string())
        ]
    );
}

#[test]
fn null_survives_derived_series() {
    let s = Series::new(vec![Value::Int(1), Value::Null]);
    assert_eq!(s.cumsum().iloc(1).unwrap(), &Value::Null);
    assert_eq!(
        s.fillna(Value::Int(0)).values(),
        &[Value::Int(1), Value::Int(0)]
    );
    assert_eq!(s.dropna().values(), &[Value::Int(1)]);
}

#[test]
fn clone_keeps_column() {
    let s = Series::new(vec![1, 2]);
    let _ = s.values();
    let c = s.clone();
    assert_eq!(c.column(), s.column());
    assert_eq!(c.values(), s.values());
}

#[test]
fn abs_of_int_min_is_not_negative_and_does_not_panic() {
    let s = Series::new(vec![Value::Int(i64::MIN), Value::Int(-3), Value::Int(4)]);
    let a = s.abs();
    assert_eq!(
        a.values(),
        &[
            Value::Float(9.223_372_036_854_776e18),
            Value::Int(3),
            Value::Int(4)
        ]
    );
}

#[test]
fn shift_by_isize_extremes_gives_all_null() {
    let s = Series::new(vec![Value::Int(1), Value::Int(2), Value::Int(3)]);
    for n in [isize::MIN, isize::MAX] {
        let shifted = s.shift(n);
        assert_eq!(shifted.values(), &[Value::Null, Value::Null, Value::Null]);
    }
}

#[test]
fn interpolate_with_one_valid_value_forward_fills_like_pandas() {
    // pandas: pd.Series([1.0, nan]).interpolate() -> [1.0, 1.0]
    let s = Series::new(vec![Value::Float(1.0), Value::Null]);
    assert_eq!(
        s.interpolate().values(),
        &[Value::Float(1.0), Value::Float(1.0)]
    );
    // pandas: pd.Series([nan, 1.0, nan]).interpolate() -> [nan, 1.0, 1.0]
    let s = Series::new(vec![Value::Null, Value::Float(1.0), Value::Null]);
    assert_eq!(
        s.interpolate().values(),
        &[Value::Null, Value::Float(1.0), Value::Float(1.0)]
    );
}

#[test]
fn interpolate_with_no_valid_value_keeps_nulls() {
    let s = Series::new(vec![Value::Null, Value::Null]);
    assert_eq!(s.interpolate().values(), &[Value::Null, Value::Null]);
}

#[test]
fn astype_int_refuses_non_finite_floats_and_parses_strings() {
    // pandas raises for NaN and inf to int; here they give Null, not 0 or i64::MAX.
    let s = Series::new(vec![
        Value::Float(f64::NAN),
        Value::Float(f64::INFINITY),
        Value::Float(f64::NEG_INFINITY),
        Value::Float(1e30),
        Value::Float(-2.9),
    ]);
    assert_eq!(
        s.astype("int").unwrap().values(),
        &[
            Value::Null,
            Value::Null,
            Value::Null,
            Value::Null,
            Value::Int(-2)
        ]
    );
    // pandas converts the string "5" to 5; text that is not an integer gives Null.
    let s = Series::new(vec![
        Value::String("5".into()),
        Value::String(" -7 ".into()),
        Value::String("x".into()),
    ]);
    assert_eq!(
        s.astype("int").unwrap().values(),
        &[Value::Int(5), Value::Int(-7), Value::Null]
    );
}

#[test]
fn astype_bool_converts_floats() {
    // pandas: pd.Series([1.0, 0.0, 2.5]).astype(bool) gives [True, False, True]
    let s = Series::new(vec![
        Value::Float(1.0),
        Value::Float(0.0),
        Value::Float(2.5),
        Value::Float(f64::NAN),
    ]);
    assert_eq!(
        s.astype("bool").unwrap().values(),
        &[
            Value::Bool(true),
            Value::Bool(false),
            Value::Bool(true),
            Value::Null
        ]
    );
}

#[test]
fn where_cond_and_mask_refuse_a_condition_of_the_wrong_length() {
    let s = Series::new(vec![1, 2, 3]);
    for result in [
        s.where_cond(&[true], &Value::Null),
        s.mask(&[true, false, true, false], &Value::Null),
    ] {
        assert!(
            matches!(
                result,
                Err(FrameError::ShapeMismatch {
                    expected: 3,
                    actual: 1 | 4
                })
            ),
            "{result:?}"
        );
    }
}

#[test]
fn nlargest_and_nsmallest_drop_nulls() {
    let s = Series::new(vec![Value::Int(1), Value::Null, Value::Int(3)]);
    assert_eq!(s.nlargest(3).values(), &[Value::Int(3), Value::Int(1)][..]);
    assert_eq!(s.nsmallest(3).values(), &[Value::Int(1), Value::Int(3)][..]);
}

#[test]
fn astype_float_parses_a_numeric_string() {
    let s = Series::new(vec![
        Value::String("1.5".into()),
        Value::String(" 2 ".into()),
        Value::String("x".into()),
    ]);
    assert_eq!(
        s.astype("float").unwrap().values(),
        &[Value::Float(1.5), Value::Float(2.0), Value::Null][..]
    );
}

#[test]
fn pick_drops_a_position_that_is_not_below_the_length() {
    let s = Series::new(vec![10, 20, 30]);
    let picked = s.pick(&[2, 5, 0]);
    assert_eq!(picked.values(), &[Value::Int(30), Value::Int(10)]);
    assert_eq!(
        picked.index().to_values(),
        vec![Value::Int(2), Value::Int(0)]
    );
}

/// The result is the one of a scan over all the valid points, for each gap (#1651).
#[test]
fn interpolate_finds_the_neighbours_of_each_gap() {
    let mut seed = 11u64;
    let values: Vec<Value> = (0..200)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if seed >> 62 == 0 {
                Value::Float((seed >> 30) as f64 / 1e9)
            } else {
                Value::Null
            }
        })
        .collect();
    let valid: Vec<(usize, f64)> = values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.as_float().map(|f| (i, f)))
        .collect();
    let s = Series::new(values.clone());
    let (linear, nearest) = (s.interpolate(), s.interpolate_method("nearest").unwrap());
    for i in 0..values.len() {
        let prev = valid.iter().rev().find(|(k, _)| *k <= i);
        let next = valid.iter().find(|(k, _)| *k >= i);
        let (want_linear, want_nearest) = match (prev, next) {
            (Some(&(a, x)), Some(&(b, y))) if a < b => (
                Value::Float(x + (i - a) as f64 / (b - a) as f64 * (y - x)),
                Value::Float(if i - a <= b - i { x } else { y }),
            ),
            (Some(&(_, x)), Some(_)) => (Value::Float(x), Value::Float(x)),
            (Some(&(_, x)), None) => (Value::Float(x), Value::Null),
            _ => (Value::Null, Value::Null),
        };
        assert_eq!(linear.values()[i], want_linear, "{i}");
        assert_eq!(nearest.values()[i], want_nearest, "{i}");
    }
}

/// A float with no i64 value is an error, not 0 or i64::MAX (#1651).
#[test]
fn to_i64_rejects_a_float_with_no_integer_value() {
    for f in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        9223372036854775808.0,
        -1e19,
    ] {
        assert_eq!(Value::Float(f).as_int(), None, "{f}");
        assert!(Series::new(vec![1.0, f]).to_i64().is_err(), "{f}");
        assert!(Series::new(vec![f]).astype("int").unwrap().values()[0].is_null());
    }
    let s = Series::new(vec![-9223372036854775808.0, -1.9, 2.5]);
    assert_eq!(s.to_i64().unwrap(), vec![i64::MIN, -1, 2]);
}

/// The scaled value must not overflow to infinity or NaN (#1651).
#[test]
fn round_keeps_a_value_that_has_no_digit_at_the_position() {
    let s = Series::new(vec![1e300, -2.5, 1e-5]);
    assert_eq!(s.round(20).values()[0], Value::Float(1e300));
    assert_eq!(s.round(400).values(), s.values());
    assert_eq!(s.round(i32::MAX).values(), s.values());
    assert!(s
        .round(i32::MIN)
        .values()
        .iter()
        .all(|v| *v == Value::Float(0.0)));
    let s = Series::new(vec![1250.0, 1249.0, f64::INFINITY]);
    let want = vec![1300.0, 1200.0, f64::INFINITY];
    assert_eq!(s.round(-2).values(), Series::new(want).values());
    assert!(Series::new(vec![f64::NAN]).round(2).to_f64().unwrap()[0].is_nan());
}

/// A linear relation has a correlation of at most 1 (#1651).
#[test]
fn corr_is_never_above_one() {
    for n in 3..200 {
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() * 0.1).collect();
        let y: Vec<f64> = x.iter().map(|v| 3.0 * v).collect();
        let r = Series::new(x.clone()).corr(&Series::new(y)).unwrap();
        assert!(r <= 1.0 && r > 1.0 - 1e-12, "{n}: {r}");
    }
}

/// pandas has one key for each NaN. The sign of a NaN depends on the processor.
#[test]
fn the_sign_of_a_nan_does_not_make_two_keys() {
    use crate::frame::DataFrame;
    let keys = Series::new(vec![-f64::NAN, 1.0, f64::NAN]);
    assert_eq!(keys.unique().len(), 2);
    assert_eq!(keys.value_counts()[&Value::Float(f64::NAN)], 2);
    assert_eq!(keys.duplicated("first").unwrap(), [false, false, true]);
    assert_eq!(keys.sort(true).iloc(0).unwrap(), &Value::Float(1.0));
    let df = DataFrame::from_columns(vec![("k", keys), ("v", Series::new(vec![1.0, 2.0, 4.0]))]);
    let sums = df.unwrap().groupby(&["k"]).unwrap().sum().unwrap();
    assert_eq!(sums.nrows(), 2);
}

/// NumPy gives NaN for each statistic of data with a NaN.
#[test]
fn a_nan_in_the_data_gives_a_nan_statistic() {
    use crate::frame::{AggFunc, DataFrame};
    for nan in [f64::NAN, -f64::NAN] {
        let s = Series::new(vec![nan, 1.0, 2.0]);
        for value in [s.min(), s.max(), Series::new(vec![1.0, nan]).min()] {
            assert_eq!(value.unwrap(), Value::Float(f64::NAN));
        }
        assert!(s.quantile(0.0).unwrap().is_nan());
        assert!(s.median().unwrap().is_nan());
        assert!(s.quantile(0.5).unwrap().is_nan());
        let g = Series::new(vec!["a"; 3]);
        let df = DataFrame::from_columns(vec![("g", g.clone()), ("c", g), ("v", s)]).unwrap();
        let stats = &df.describe()["v"];
        assert!(stats["50%"].is_nan() && stats["max"].is_nan());
        assert!(stats["min"].is_nan());
        let values = df.select(&["g", "v"]).unwrap();
        let median = values.groupby(&["g"]).unwrap().median().unwrap();
        let cell = |df: &DataFrame, name: &str| df.get(name).unwrap().iloc(0).unwrap().clone();
        assert_eq!(cell(&median, "v"), Value::Float(f64::NAN));
        let groups = values.groupby(&["g"]).unwrap();
        assert_eq!(cell(&groups.min().unwrap(), "v"), Value::Float(f64::NAN));
        let agg = groups.agg(&[("v", "min")]).unwrap();
        assert_eq!(cell(&agg, "v"), Value::Float(f64::NAN));
        for func in [AggFunc::Min, AggFunc::Max] {
            let table = df.pivot_table("v", "g", "c", func).unwrap();
            assert_eq!(cell(&table, "a"), Value::Float(f64::NAN));
        }
    }
}

/// The row labels have no effect, also after a sort. pandas aligns them.
#[test]
fn two_series_pair_their_rows_by_position() {
    let a = Series::new(vec![3.0, 1.0, 2.0]);
    let sorted = a.sort(true);
    assert_eq!(sorted.index().to_values(), [1, 2, 0].map(Value::Int));
    let sum = (&a + &sorted).unwrap();
    assert_eq!(sum.values(), [4.0, 3.0, 5.0].map(Value::Float));
    assert_eq!(sum.index().to_values(), [0, 1, 2].map(Value::Int));
    // With an alignment, the correlation would be 1.
    assert!((a.corr(&sorted).unwrap() + 0.5).abs() < 1e-12);

    let columns = vec![("a", a.clone()), ("s", sorted.clone())];
    let both = crate::frame::DataFrame::from_columns(columns).unwrap();
    assert_eq!(both.get("s").unwrap().values(), sorted.values());
    let mut df = crate::frame::DataFrame::from_columns(vec![("a", a)]).unwrap();
    df.insert("s", sorted.clone()).unwrap();
    assert_eq!(df.get("s").unwrap().values(), sorted.values());
    assert_eq!(
        df.get("s").unwrap().index().to_values(),
        [0, 1, 2].map(Value::Int)
    );
}

/// The numbers, then a NaN, then a Null, in both directions. pandas has the numbers first too.
#[test]
fn a_nan_sorts_after_the_numbers_in_both_directions() {
    let (n, nan) = (Value::Float, Value::Float(f64::NAN));
    let s = Series::new(vec![Value::Null, nan.clone(), n(1.0), n(2.0)]);
    let up = [n(1.0), n(2.0), nan.clone(), Value::Null];
    let down = [n(2.0), n(1.0), nan, Value::Null];
    assert_eq!(s.sort(true).values(), up);
    assert_eq!(s.sort(false).values(), down);
    assert_eq!(s.nlargest(1).values(), [n(2.0)]);
    let df = crate::frame::DataFrame::from_columns(vec![("v", s)]).unwrap();
    let sorted = df.sort_values("v", false).unwrap();
    assert_eq!(sorted.get("v").unwrap().values(), down);
    let sorted = df.sort_values_by(&["v"], &[false]).unwrap();
    assert_eq!(sorted.get("v").unwrap().values(), down);
}

/// The windows and the cumulative functions skip a NaN (docs/limits.md).
#[test]
fn windows_and_cumulative_functions_skip_a_nan() {
    let s = Series::new(vec![1.0, f64::NAN, 3.0]);
    let last = |s: Series| s.iloc(2).unwrap().clone();
    assert_eq!(last(s.rolling(3).min_periods(1).min()), Value::Float(1.0));
    assert_eq!(last(s.expanding().max()), Value::Float(3.0));
    assert_eq!(last(s.cumsum()), Value::Float(4.0));
    assert_eq!(s.max().unwrap(), Value::Float(f64::NAN));
}

#[test]
fn astype_bool_reads_the_usual_texts() {
    let s = Series::new(vec!["true", "TRUE", " 1 ", "False", "0", "yes", ""]);
    let (t, f) = (Value::Bool(true), Value::Bool(false));
    let want = [
        t.clone(),
        t.clone(),
        t,
        f.clone(),
        f,
        Value::Null,
        Value::Null,
    ];
    assert_eq!(s.astype("bool").unwrap().values(), want);
}

/// What an empty list gives, as the docs say.
#[test]
fn an_empty_list_gives_an_empty_result() {
    use crate::frame::{DataFrame, MultiIndex};
    let df = DataFrame::from_columns(vec![
        ("g", Series::new(vec!["a", "a"])),
        ("v", Series::new(vec![1, 2])),
    ]);
    let df = df.unwrap();
    assert_eq!(df.select(&[]).unwrap().shape(), (0, 0));
    assert_eq!(DataFrame::concat(&[]).unwrap().shape(), (0, 0));
    let keys = df.groupby(&["g"]).unwrap().agg(&[]).unwrap();
    assert_eq!(
        (keys.shape(), keys.columns()),
        ((1, 1), &["g".to_string()][..])
    );
    let index = MultiIndex::new(vec![]).unwrap();
    assert_eq!((index.nlevels(), index.len()), (0, 0));
}
