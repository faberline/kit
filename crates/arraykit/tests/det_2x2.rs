//! The 2 by 2 determinant keeps its digits when the two products are close or overflow (#1708).

use arraykit::array::NdArray;

fn det(values: [f64; 4]) -> f64 {
    let matrix = NdArray::new(values.to_vec(), vec![2, 2]).unwrap();
    matrix.det().unwrap()
}

#[test]
fn det_2x2_has_no_error_of_cancellation() {
    let n = 1e8;
    assert_eq!(det([n + 1.0, n, n, n - 1.0]), -1.0);
}

#[test]
fn det_2x2_of_products_that_overflow() {
    assert_eq!(det([1e200; 4]), 0.0);
    assert_eq!(det([1e200, 1.0, 1.0, 1e200]), f64::INFINITY);
}

#[test]
fn det_2x2_of_values_that_are_not_finite() {
    assert!(det([f64::NAN, 1.0, 1.0, 1.0]).is_nan());
    assert!(det([f64::INFINITY, f64::INFINITY, 1.0, 1.0]).is_nan());
    assert_eq!(det([f64::INFINITY, 0.0, 0.0, 1.0]), f64::INFINITY);
}
