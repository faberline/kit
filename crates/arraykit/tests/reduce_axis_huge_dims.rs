//! Axis reductions return an error for an output that is too large.

use arraykit::array::{ArrayError, NdArray};

fn empty(dims: Vec<usize>) -> NdArray<f64> {
    NdArray::new(vec![], dims).unwrap()
}

#[test]
fn sum_axis_returns_an_error_when_the_output_size_overflows() {
    let a = empty(vec![1 << 33, 1 << 33, 0]);
    assert!(matches!(
        a.sum_axis(2),
        Err(ArrayError::InvalidOperation(_))
    ));
}

#[test]
fn every_axis_reduction_returns_an_error_for_a_huge_output() {
    let a = empty(vec![1 << 61, 0]);
    assert!(a.sum_axis(1).is_err());
    assert!(a.mean_axis(1).is_err());
    assert!(a.var_axis(1).is_err());
    assert!(a.std_axis(1).is_err());
    assert!(a.min_axis(1).is_err());
    assert!(a.max_axis(1).is_err());
}

#[test]
fn reduction_of_an_empty_output_still_works() {
    let a = empty(vec![3, 0]);
    let r = a.sum_axis(1).unwrap();
    assert_eq!(r.dims(), &[3]);
    let r = a.sum_axis(0).unwrap();
    assert_eq!(r.dims(), &[0]);
    assert!(r.data().is_empty());
}
