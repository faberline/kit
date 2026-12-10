//! Edge cases of axis reductions and histogram.

use arraykit::NdArray;

#[test]
fn mean_axis_of_empty_integer_axis_does_not_panic() {
    let arr = NdArray::<i32>::new(vec![], vec![0, 2]).unwrap();
    let mean = arr.mean_axis(0).unwrap();
    assert_eq!(mean.dims(), &[2]);
    assert_eq!(mean.data(), &[0, 0]);
}

#[test]
fn mean_axis_of_empty_float_axis_is_nan() {
    let arr = NdArray::<f64>::new(vec![], vec![0, 2]).unwrap();
    let mean = arr.mean_axis(0).unwrap();
    assert!(mean.data().iter().all(|v| v.is_nan()));
}

#[test]
fn min_and_max_axis_of_empty_axis_return_an_error() {
    let arr = NdArray::<i32>::new(vec![], vec![2, 0]).unwrap();
    assert!(arr.min_axis(1).is_err());
    assert!(arr.max_axis(1).is_err());
    // No cell in the result: nothing to reduce, so no error.
    let none = NdArray::<i32>::new(vec![], vec![0, 0]).unwrap();
    assert_eq!(none.min_axis(0).unwrap().size(), 0);
}

#[test]
fn histogram_skips_nan() {
    let arr = NdArray::new(vec![0.0, f64::NAN, 1.0, f64::NAN], vec![4]).unwrap();
    let (counts, edges) = arr.histogram(2);
    assert_eq!(counts, vec![1, 1]);
    assert_eq!(edges, vec![0.0, 0.5, 1.0]);
}

#[test]
fn histogram_counts_infinity_in_the_outer_bins() {
    let arr = NdArray::new(vec![f64::NEG_INFINITY, 0.0, 1.0, f64::INFINITY], vec![4]).unwrap();
    let (counts, edges) = arr.histogram(2);
    assert_eq!(counts, vec![2, 2]);
    assert!(edges.iter().all(|e| e.is_finite()));
}

#[test]
fn histogram_without_finite_values_is_empty() {
    let arr = NdArray::new(vec![f64::NAN, f64::INFINITY], vec![2]).unwrap();
    assert_eq!(arr.histogram(3), (vec![], vec![]));
}

#[test]
fn histogram_of_one_finite_value_counts_all_non_nan() {
    let arr = NdArray::new(vec![2.0, 2.0, f64::NAN, f64::INFINITY], vec![4]).unwrap();
    assert_eq!(arr.histogram(3), (vec![3], vec![2.0, 2.0]));
}

#[test]
fn histogram_with_zero_bins_is_empty() {
    let arr = NdArray::new(vec![1.0], vec![1]).unwrap();
    assert_eq!(arr.histogram(0), (vec![], vec![]));
}
