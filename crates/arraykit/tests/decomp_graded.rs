//! `eig`, `eigh` and `svd` keep the small eigenvalues and singular values of
//! a block that stands next to a much larger entry (#1708). The reference
//! values are from NumPy.

use arraykit::NdArray;

fn matrix(n: usize, data: &[f64]) -> NdArray<f64> {
    NdArray::new(data.to_vec(), vec![n, data.len() / n]).unwrap()
}

/// Asserts that `got` and `want` agree to 1e-12 relative to each value.
fn assert_values(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-12 * w.abs(), "{what}: {got:?} {want:?}");
    }
}

/// Asserts that each column `v` of `vectors` is a unit vector with
/// `A v = lambda v`. Each row of the residual is compared with the largest term
/// of that row and with the rounding error of `lambda`. So the vector of a small
/// value next to a large one is checked as well. NumPy passes this check.
fn assert_eigenpairs(a: &[f64], n: usize, values: &[f64], vectors: &[f64]) {
    for (k, &lambda) in values.iter().enumerate() {
        let v: Vec<f64> = (0..n).map(|i| vectors[i * n + k]).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-12, "vector {k}: {v:?}");
        for i in 0..n {
            let terms: Vec<f64> = (0..n).map(|j| a[i * n + j] * v[j]).collect();
            let size = terms
                .iter()
                .fold((lambda * v[i]).abs(), |m, x| m.max(x.abs()));
            let error = terms.iter().sum::<f64>() - lambda * v[i];
            let limit = 1e-12 * size + 1e-15 * lambda.abs();
            assert!(error.abs() <= limit, "value {k} row {i}: {v:?}");
        }
    }
}

#[test]
fn eig_finds_a_complex_pair_next_to_a_large_entry() {
    // numpy.linalg.eigvals([[1e16, 1, 0], [1, 0, -1], [0, 1, 0]]) = 1e16, +-1j
    for big in [1e15, 1e16, 1e20, 1e100] {
        let a = matrix(3, &[big, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0]);
        let error = a.eig().map(|r| r.values).unwrap_err().to_string();
        assert!(error.contains("complex eigenvalues"), "{big:e}: {error}");
    }
}

#[test]
fn eig_of_a_small_block_next_to_a_large_entry_is_exact() {
    // numpy.linalg.eigvals([[1e16, 1, 0], [1, 1, 0.5], [0, 0.5, 1]]) = 1e16, 1.5, 0.5
    for big in [1e15, 1e16, 1e20, 1e100] {
        let a = [big, 1.0, 0.0, 1.0, 1.0, 0.5, 0.0, 0.5, 1.0];
        let eig = matrix(3, &a).eig().unwrap();
        assert_values(&eig.values, &[0.5, 1.5, big], "eig");
        assert_eigenpairs(&a, 3, &eig.values, eig.vectors.data());
    }
}

#[test]
fn eigh_of_a_small_block_next_to_a_large_entry_is_exact() {
    // numpy.linalg.eigh([[1e15, 0, 0], [0, 1, 0.5], [0, 0.5, 1]])
    let a = [1e15, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.5, 1.0];
    let eigh = matrix(3, &a).eigh().unwrap();
    assert_values(&eigh.values, &[0.5, 1.5, 1e15], "eigh");
    assert_eigenpairs(&a, 3, &eigh.values, eigh.vectors.data());
    let half = 0.5_f64.sqrt();
    let v = eigh.vectors.data();
    for (got, want) in v
        .iter()
        .zip([0.0, 0.0, 1.0, half, half, 0.0, half, half, 0.0])
    {
        assert!((got.abs() - want).abs() < 1e-12, "{v:?}");
    }

    // A covariance next to a large variance.
    let a = [1e20, 0.0, 0.0, 0.0, 0.01, 0.005, 0.0, 0.005, 0.01];
    let eigh = matrix(3, &a).eigh().unwrap();
    assert_values(&eigh.values, &[0.005, 0.015, 1e20], "eigh covariance");
    assert_eigenpairs(&a, 3, &eigh.values, eigh.vectors.data());

    // Zeros on the diagonal of the small block:
    // numpy.linalg.eigh([[1e20, 0, 0], [0, 0, 0.01], [0, 0.01, 0]]) = -0.01, 0.01, 1e20
    let a = [1e20, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.01, 0.0];
    let eigh = matrix(3, &a).eigh().unwrap();
    assert_values(&eigh.values, &[-0.01, 0.01, 1e20], "eigh zero diagonal");
    assert_eigenpairs(&a, 3, &eigh.values, eigh.vectors.data());
}

/// Asserts that the n x n row-major matrix `q` is orthogonal.
fn assert_orthogonal(q: &[f64], n: usize, what: &str) {
    for i in 0..n {
        for j in 0..n {
            let dot: f64 = (0..n).map(|k| q[k * n + i] * q[k * n + j]).sum();
            let want = f64::from(i == j);
            assert!((dot - want).abs() < 1e-12, "{what} {i} {j}: {q:?}");
        }
    }
}

#[test]
fn svd_of_a_small_block_next_to_a_large_entry_is_exact() {
    // numpy.linalg.svd([[1e15, 0, 0], [0, 1, 1], [0, 0, 1]])[1]
    let golden = 1.25_f64.sqrt() + 0.5;
    let want = [1e15, golden, golden - 1.0];
    let a = [1e15, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
    let mut at = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            at[j * 3 + i] = a[i * 3 + j];
        }
    }
    for (data, what) in [(a, "A"), (at, "A^T")] {
        let svd = matrix(3, &data).svd().unwrap();
        assert_values(&svd.s, &want, what);
        let (u, vt) = (svd.u.data(), svd.vt.data());
        assert_orthogonal(u, 3, what);
        assert_orthogonal(vt, 3, what);
        // U S V^T gives each entry back, also the small ones.
        for i in 0..3 {
            for j in 0..3 {
                let x: f64 = (0..3)
                    .map(|k| u[i * 3 + k] * svd.s[k] * vt[k * 3 + j])
                    .sum();
                let w = data[i * 3 + j];
                assert!(
                    (x - w).abs() <= 1e-12 * w.abs().max(1.0),
                    "{what} {i} {j}: {x}"
                );
            }
        }
    }
    // A wide matrix takes the path through A^T.
    let wide = [1e15, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    assert_values(&matrix(3, &wide).svd().unwrap().s, &want, "wide");
}
