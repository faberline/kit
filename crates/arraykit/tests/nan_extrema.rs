//! Rolling min and max and the infinity norms give NaN for input that holds a NaN.

use arraykit::NdArray;

fn arr(v: Vec<f64>) -> NdArray<f64> {
    let n = v.len();
    NdArray::new(v, vec![n]).unwrap()
}

#[test]
fn rolling_min_gives_nan_for_a_window_with_nan() {
    let r = arr(vec![1.0, f64::NAN, 3.0]).rolling(2).unwrap().min();
    assert!(r.data().iter().all(|v| v.is_nan()), "{:?}", r.data());
    let r = arr(vec![f64::NAN, f64::NAN]).rolling(2).unwrap().min();
    assert!(r.data().iter().all(|v| v.is_nan()), "{:?}", r.data());
}

#[test]
fn rolling_max_gives_nan_for_a_window_with_nan() {
    let r = arr(vec![1.0, f64::NAN, 3.0]).rolling(2).unwrap().max();
    assert!(r.data().iter().all(|v| v.is_nan()), "{:?}", r.data());
    let r = arr(vec![f64::NAN, f64::NAN]).rolling(2).unwrap().max();
    assert!(r.data().iter().all(|v| v.is_nan()), "{:?}", r.data());
}

#[test]
fn rolling_min_and_max_keep_clean_windows() {
    let a = arr(vec![3.0, 1.0, 2.0, f64::NAN, 5.0, 6.0]);
    let a = a.rolling(2).unwrap();
    let min = a.min();
    let max = a.max();
    assert_eq!(min.data()[1..3], [1.0, 1.0]);
    assert_eq!(max.data()[1..3], [3.0, 2.0]);
    assert_eq!(min.data()[5], 5.0);
    assert_eq!(max.data()[5], 6.0);
}

#[test]
fn norm_of_infinity_order_gives_nan_for_nan() {
    assert!(arr(vec![1.0, f64::NAN]).norm(Some(f64::INFINITY)).is_nan());
    assert!(arr(vec![f64::NAN]).norm(Some(f64::INFINITY)).is_nan());
    assert!(arr(vec![1.0, f64::NAN])
        .norm(Some(f64::NEG_INFINITY))
        .is_nan());
    assert_eq!(arr(vec![-3.0, 2.0]).norm(Some(f64::INFINITY)), 3.0);
    assert_eq!(arr(vec![-3.0, 2.0]).norm(Some(f64::NEG_INFINITY)), 2.0);
}
