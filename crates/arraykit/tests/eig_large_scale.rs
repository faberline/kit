//! `eig` of a matrix with large entries finds the eigenvectors, as for the scaled matrix.

use arraykit::NdArray;

/// Check `A v = lambda v` for every column of the result, relative to the largest entry.
fn check(a: &[f64], n: usize) {
    let r = NdArray::new(a.to_vec(), vec![n, n]).unwrap().eig().unwrap();
    let big = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let v = r.vectors.data();
    for (k, lambda) in r.values.iter().enumerate() {
        let mut norm = 0.0;
        for i in 0..n {
            let av: f64 = (0..n).map(|j| a[i * n + j] * v[j * n + k]).sum();
            assert!((av - lambda * v[i * n + k]).abs() <= 1e-8 * big);
            norm += v[i * n + k] * v[i * n + k];
        }
        assert!((norm - 1.0).abs() < 1e-9);
    }
}

#[test]
fn eig_of_a_diagonal_matrix_with_entries_near_1e25() {
    let r = NdArray::new(vec![2e25, 0.0, 0.0, 1e25], vec![2, 2])
        .unwrap()
        .eig()
        .unwrap();
    assert!((r.values[0] - 1e25).abs() < 1e-9 * 1e25);
    assert!((r.values[1] - 2e25).abs() < 1e-9 * 2e25);
    check(&[2e25, 0.0, 0.0, 1e25], 2);
}

#[test]
fn eig_of_a_full_symmetric_matrix_times_1e25() {
    let base = [2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0];
    let a: Vec<f64> = base.iter().map(|x| x * 1e25).collect();
    check(&a, 3);
}
