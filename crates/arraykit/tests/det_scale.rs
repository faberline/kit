//! `det` of badly scaled but non-singular matrices.

use arraykit::NdArray;

fn diag(values: &[f64]) -> NdArray<f64> {
    let n = values.len();
    let mut data = vec![0.0; n * n];
    for (i, v) in values.iter().enumerate() {
        data[i * n + i] = *v;
    }
    NdArray::new(data, vec![n, n]).unwrap()
}

#[test]
fn det_of_small_scaled_diagonal_is_not_zero() {
    let det = diag(&[1e-10, 1e-10, 1e-10]).det().unwrap();
    assert!((det / 1e-30 - 1.0).abs() < 1e-12, "det = {det}");
}

#[test]
fn det_of_mixed_scale_diagonal_is_the_product() {
    let det = diag(&[1e10, 1e-10, 1e-10]).det().unwrap();
    assert!((det / 1e-10 - 1.0).abs() < 1e-12, "det = {det}");
}

#[test]
fn det_of_singular_matrix_is_zero() {
    let m = NdArray::new(
        vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 0.0, 1.0],
        vec![3, 3],
    )
    .unwrap();
    assert_eq!(m.det().unwrap(), 0.0);
}

#[test]
fn det_of_zero_matrix_is_zero() {
    assert_eq!(diag(&[0.0, 0.0, 0.0]).det().unwrap(), 0.0);
}

/// A partial product out of the range does not change the result (#1667).
#[test]
fn det_is_finite_when_only_a_partial_product_is_out_of_range() {
    let det = |d: &[f64]| diag(d).det().unwrap();
    let near = |got: f64, want: f64| assert!((got / want - 1.0).abs() < 1e-12, "{got} {want}");
    near(det(&[1e200, -1e200, 1e-200, 1e-200]), -1.0);
    near(det(&[1e-200, 1e-200, 3.0, 1e200, 1e200]), 3.0);
    // Here the whole product is out of the range, as for NumPy.
    assert_eq!(det(&[1e200, -1e200, 1e200]), f64::NEG_INFINITY);
    assert_eq!(det(&[1e-200, 1e-200, 1e-200]), 0.0);
}
