//! `qr` and `eig` of a small-scaled matrix, as in NumPy.

use arraykit::NdArray;

#[test]
fn qr_of_a_small_scaled_column_is_triangular_and_exact() {
    let a = NdArray::new(vec![1e-15, 1.0, 1e-15, 2.0], vec![2, 2]).unwrap();
    let qr = a.qr().unwrap();
    let (q, r) = (qr.q.data(), qr.r.data());
    assert_eq!(r[2], 0.0);
    for i in 0..2 {
        for j in 0..2 {
            let prod: f64 = (0..2).map(|k| q[i * 2 + k] * r[k * 2 + j]).sum();
            let want = a.data()[i * 2 + j];
            assert!((prod - want).abs() < 1e-16 + 1e-14 * want.abs());
        }
    }
}

#[test]
fn eig_of_a_small_scaled_matrix_matches_numpy() {
    let a = NdArray::new(
        vec![2e-15, 1e-15, 0.0, 1e-15, 2e-15, 1e-15, 0.0, 1e-15, 2e-15],
        vec![3, 3],
    )
    .unwrap();
    let got = a.eig().unwrap().values;
    let s = 2.0_f64.sqrt();
    for (g, w) in got.iter().zip([2.0 - s, 2.0, 2.0 + s]) {
        assert!((g - w * 1e-15).abs() < 1e-9 * 1e-15);
    }
}
