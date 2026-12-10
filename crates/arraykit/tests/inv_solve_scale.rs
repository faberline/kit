//! `inv` and `solve` of badly scaled but non-singular matrices.

use arraykit::NdArray;

fn diag2(a: f64, b: f64) -> NdArray<f64> {
    NdArray::new(vec![a, 0.0, 0.0, b], vec![2, 2]).unwrap()
}

fn close(got: f64, want: f64) -> bool {
    (got / want - 1.0).abs() < 1e-12
}

#[test]
fn inv_of_badly_scaled_diagonal_is_not_singular() {
    let inv = diag2(1.0, 1e-17).inv().unwrap();
    let d = inv.data();
    assert!(close(d[0], 1.0) && close(d[3], 1e17), "inv = {d:?}");
    assert_eq!((d[1], d[2]), (0.0, 0.0));
}

#[test]
fn solve_of_mixed_scale_diagonal_is_not_singular() {
    let b = NdArray::new(vec![1.0, 1.0], vec![2]).unwrap();
    let x = diag2(1e10, 1e-10).solve(&b).unwrap();
    let d = x.data();
    assert!(close(d[0], 1e-10) && close(d[1], 1e10), "x = {d:?}");
}

#[test]
fn inv_and_solve_of_exactly_singular_matrix_are_errors() {
    let m = NdArray::new(vec![1.0, 2.0, 2.0, 4.0], vec![2, 2]).unwrap();
    let b = NdArray::new(vec![1.0, 1.0], vec![2]).unwrap();
    assert!(m.inv().is_err());
    assert!(m.solve(&b).is_err());
    assert!(diag2(1.0, 0.0).inv().is_err());
}
