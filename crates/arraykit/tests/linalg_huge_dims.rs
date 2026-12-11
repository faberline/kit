//! `matmul`, `dot` and `outer` return an error for a result that is too large.

use arraykit::array::{ArrayError, NdArray};

fn empty(dims: Vec<usize>) -> NdArray<f64> {
    NdArray::new(vec![], dims).unwrap()
}

#[test]
fn matmul_returns_an_error_when_the_result_size_overflows() {
    let a = empty(vec![1 << 33, 0]);
    let b = empty(vec![0, 1 << 33]);
    assert!(matches!(a.matmul(&b), Err(ArrayError::InvalidOperation(_))));
}

#[test]
fn matmul_returns_an_error_when_the_result_bytes_overflow() {
    let a = empty(vec![1 << 31, 0]);
    let b = empty(vec![0, 1 << 31]);
    assert!(matches!(a.matmul(&b), Err(ArrayError::InvalidOperation(_))));
}

#[test]
fn dot_of_a_matrix_and_a_vector_returns_an_error_for_a_huge_row_count() {
    let a = empty(vec![usize::MAX, 0]);
    let b = empty(vec![0]);
    assert!(matches!(a.dot(&b), Err(ArrayError::InvalidOperation(_))));
}

#[test]
fn matmul_of_empty_matrices_still_gives_an_empty_result() {
    let a = empty(vec![3, 0]);
    let b = empty(vec![0, 2]);
    let c = a.matmul(&b).unwrap();
    assert_eq!(c.dims(), &[3, 2]);
    assert!(c.data().iter().all(|&x| x == 0.0));
}
