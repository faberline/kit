//! `concatenate`, `stack` and `split` do not overflow on huge dims of an empty array.

use arraykit::array::{ArrayError, NdArray};

fn empty(dims: Vec<usize>) -> NdArray<f64> {
    NdArray::new(vec![], dims).unwrap()
}

#[test]
fn concatenate_returns_an_error_when_the_axis_length_overflows() {
    let a = empty(vec![0, usize::MAX]);
    let r = NdArray::concatenate(&[&a, &a], 1);
    assert!(matches!(r, Err(ArrayError::InvalidOperation(_))));
}

#[test]
fn stack_of_empty_arrays_with_a_huge_leading_dim_does_not_overflow() {
    let a = empty(vec![usize::MAX, 0]);
    let r = NdArray::stack(&[&a, &a], 0).unwrap();
    assert_eq!(r.dims(), &[2, usize::MAX, 0]);
}

#[test]
fn stack_of_empty_arrays_with_huge_dims_keeps_size_zero() {
    let a = empty(vec![0, usize::MAX]);
    let r = NdArray::stack(&[&a, &a], 0).unwrap();
    assert_eq!(r.dims(), &[2, 0, usize::MAX]);
}

#[test]
fn split_of_an_empty_array_with_huge_dims_does_not_overflow() {
    let a = empty(vec![usize::MAX, usize::MAX, 0]);
    let parts = a.split(&[], 0).unwrap();
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].dims(), &[usize::MAX, usize::MAX, 0]);
}
