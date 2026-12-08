//! Property tests for numeric invariants of `arraykit` (issue #520).
//!
//! The reference tests check each function at fixed inputs against NumPy.
//! These tests check rules that must hold for every input: round trips,
//! permutations, residuals and reconstructions. Each tolerance is a bound in
//! units of the machine epsilon, scaled by the size of the problem.

use arraykit::array::NdArray;
use proptest::prelude::*;

const EPS: f64 = f64::EPSILON;

/// A finite value in a range where products of a few terms stay exact enough.
fn value() -> impl Strategy<Value = f64> {
    -100.0..100.0_f64
}

/// A vector of 0 to 64 finite values.
fn values() -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(value(), 0..64)
}

/// A rows x cols matrix with finite entries, 1 to 6 on each side.
fn matrix() -> impl Strategy<Value = NdArray<f64>> {
    (1usize..7, 1usize..7).prop_flat_map(|(r, c)| {
        prop::collection::vec(value(), r * c)
            .prop_map(move |d| NdArray::new(d, vec![r, c]).expect("shape matches data"))
    })
}

/// A square, strictly diagonally dominant matrix: it is invertible and well
/// conditioned (condition number below about 3).
fn dominant() -> impl Strategy<Value = NdArray<f64>> {
    (1usize..8).prop_flat_map(|n| {
        prop::collection::vec(-1.0..1.0_f64, n * n).prop_map(move |mut d| {
            for i in 0..n {
                d[i * n + i] = if d[i * n + i] < 0.0 { -2.0 } else { 2.0 } * n as f64;
            }
            NdArray::new(d, vec![n, n]).expect("shape matches data")
        })
    })
}

fn at(a: &NdArray<f64>, i: usize, j: usize) -> f64 {
    a.get(&[i, j]).expect("index in bounds")
}

fn max_abs(a: &NdArray<f64>) -> f64 {
    a.data().iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// Largest absolute difference of two arrays of the same shape.
fn max_diff(a: &NdArray<f64>, b: &NdArray<f64>) -> f64 {
    assert_eq!(a.dims(), b.dims(), "shapes differ");
    a.data()
        .iter()
        .zip(b.data())
        .fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

fn diag(values: &[f64], rows: usize, cols: usize) -> NdArray<f64> {
    let mut d = vec![0.0; rows * cols];
    for (i, v) in values.iter().enumerate() {
        d[i * cols + i] = *v;
    }
    NdArray::new(d, vec![rows, cols]).expect("shape matches data")
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// reshape to 1-D and back gives the same array.
    #[test]
    fn reshape_round_trip(a in matrix()) {
        let dims = a.dims().to_vec();
        let flat = a.reshape(vec![a.size()]).unwrap();
        prop_assert_eq!(flat.data(), a.data());
        let back = flat.reshape(dims).unwrap();
        prop_assert_eq!(back.dims(), a.dims());
        prop_assert_eq!(back.data(), a.data());
    }

    /// transpose swaps the indices, and twice is the identity.
    #[test]
    fn transpose_swaps_indices(a in matrix()) {
        let t = a.transpose();
        let (r, c) = (a.dims()[0], a.dims()[1]);
        prop_assert_eq!(t.dims(), &[c, r][..]);
        for i in 0..r {
            for j in 0..c {
                prop_assert_eq!(at(&t, j, i), at(&a, i, j));
            }
        }
        let tt = t.transpose();
        prop_assert_eq!(tt.data(), a.data());
    }

    /// A column plus a row broadcasts to the outer sum, in both orders.
    #[test]
    fn broadcast_add_is_outer_sum(col in prop::collection::vec(value(), 1..8),
                                  row in prop::collection::vec(value(), 1..8)) {
        let (m, n) = (col.len(), row.len());
        let a = NdArray::new(col.clone(), vec![m, 1]).unwrap();
        let b = NdArray::new(row.clone(), vec![1, n]).unwrap();
        let ab = a.add(&b).unwrap();
        let ba = b.add(&a).unwrap();
        prop_assert_eq!(ab.dims(), &[m, n][..]);
        prop_assert_eq!(ab.data(), ba.data());
        for (i, c) in col.iter().enumerate() {
            for (j, r) in row.iter().enumerate() {
                prop_assert_eq!(at(&ab, i, j), c + r);
            }
        }
    }

    /// argsort is a permutation that sorts the data, and it is stable.
    #[test]
    fn argsort_is_stable_sorting_permutation(v in prop::collection::vec(-5i64..5, 0..64)) {
        let a = NdArray::new(v.clone(), vec![v.len()]).unwrap();
        let idx = a.argsort();
        let mut seen = idx.clone();
        seen.sort_unstable();
        prop_assert_eq!(seen, (0..v.len()).collect::<Vec<_>>());
        for w in idx.windows(2) {
            prop_assert!(v[w[0]] < v[w[1]] || (v[w[0]] == v[w[1]] && w[0] < w[1]));
        }
        let sorted: Vec<i64> = idx.iter().map(|&i| v[i]).collect();
        let by_sort = a.sort();
        prop_assert_eq!(by_sort.data(), &sorted[..]);
    }

    /// argsort of floats puts NaN last, as `numpy.argsort` does, and sorts
    /// the other values.
    #[test]
    fn argsort_puts_nan_last(v in prop::collection::vec(prop_oneof![4 => value(), 1 => Just(f64::NAN)], 0..64)) {
        let a = NdArray::new(v.clone(), vec![v.len()]).unwrap();
        let idx = a.argsort();
        let nans = v.iter().filter(|x| x.is_nan()).count();
        let keep = v.len() - nans;
        for w in idx[..keep].windows(2) {
            prop_assert!(v[w[0]] <= v[w[1]], "{:?} not sorted", idx);
        }
        prop_assert!(idx[keep..].iter().all(|&i| v[i].is_nan()), "NaN not last: {:?}", idx);
        // The axis variant agrees.
        let by_axis: Vec<usize> = a.argsort_axis(0).unwrap().data().iter().map(|&x| x as usize).collect();
        prop_assert_eq!(by_axis, idx);
    }

    /// sum is within the bound of naive summation of the exact sum, and the
    /// mean is the sum over the count.
    #[test]
    fn sum_and_mean_are_accurate(v in values()) {
        let a = NdArray::new(v.clone(), vec![v.len()]).unwrap();
        let abs_sum: f64 = v.iter().map(|x| x.abs()).sum();
        // Kahan-Babuska summation as the reference.
        let (mut s, mut c) = (0.0_f64, 0.0_f64);
        for &x in &v {
            let t = s + x;
            c += if s.abs() >= x.abs() { (s - t) + x } else { (x - t) + s };
            s = t;
        }
        let exact = s + c;
        let bound = (v.len() as f64 + 1.0) * EPS * abs_sum;
        prop_assert!((a.sum() - exact).abs() <= bound);
        if v.is_empty() {
            prop_assert!(a.mean().is_nan());
        } else {
            prop_assert!((a.mean() - exact / v.len() as f64).abs() <= bound / v.len() as f64 + EPS * abs_sum);
        }
    }

    /// The vector norms follow their definitions; `ord = 0` counts the
    /// non-zero entries, as `numpy.linalg.norm(x, 0)` does.
    #[test]
    fn norms_follow_definitions(v in prop::collection::vec(prop_oneof![3 => value(), 1 => Just(0.0)], 1..32)) {
        let a = NdArray::new(v.clone(), vec![v.len()]).unwrap();
        let l1: f64 = v.iter().map(|x| x.abs()).sum();
        let linf = v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let l2 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let tol = 4.0 * v.len() as f64 * EPS;
        prop_assert!((a.norm(Some(1.0)) - l1).abs() <= tol * l1);
        prop_assert_eq!(a.norm(Some(f64::INFINITY)), linf);
        prop_assert!((a.norm(None) - l2).abs() <= tol * l2);
        prop_assert!(a.norm(None) <= l1 * (1.0 + tol) && linf <= a.norm(None) * (1.0 + tol));
        let nonzero = v.iter().filter(|x| **x != 0.0).count() as f64;
        prop_assert_eq!(a.norm(Some(0.0)), nonzero);
    }

    /// solve returns x with a small residual: |A x - b| <= c n eps |A| |x|.
    #[test]
    fn solve_has_small_residual(a in dominant(), seed in prop::collection::vec(value(), 8)) {
        let n = a.dims()[0];
        let b = NdArray::new(seed[..n].to_vec(), vec![n]).unwrap();
        let x = a.solve(&b).unwrap();
        let ax = a.matmul(&x.reshape(vec![n, 1]).unwrap()).unwrap().reshape(vec![n]).unwrap();
        let bound = 16.0 * n as f64 * EPS * max_abs(&a) * max_abs(&x) * n as f64 + 16.0 * EPS * max_abs(&b);
        prop_assert!(max_diff(&ax, &b) <= bound, "residual {} > {}", max_diff(&ax, &b), bound);
    }

    /// inv(A) A and A inv(A) are the identity for a well-conditioned A.
    #[test]
    fn inverse_times_matrix_is_identity(a in dominant()) {
        let n = a.dims()[0];
        let inv = a.inv().unwrap();
        let eye = NdArray::<f64>::eye(n);
        let tol = 64.0 * n as f64 * EPS;
        prop_assert!(max_diff(&inv.matmul(&a).unwrap(), &eye) <= tol);
        prop_assert!(max_diff(&a.matmul(&inv).unwrap(), &eye) <= tol);
    }

    /// det(A B) = det(A) det(B), and det(A^T) = det(A).
    #[test]
    fn det_is_multiplicative(a in dominant(), shift in 0.0..1.0_f64) {
        let n = a.dims()[0];
        let b = a.transpose().add(&NdArray::<f64>::eye(n).mul_scalar(shift)).unwrap();
        let (da, db) = (a.det().unwrap(), b.det().unwrap());
        let dab = a.matmul(&b).unwrap().det().unwrap();
        prop_assert!((dab - da * db).abs() <= 1e-9 * (da * db).abs());
        prop_assert!((a.transpose().det().unwrap() - da).abs() <= 1e-9 * da.abs());
    }

    /// QR: Q R = A, Q is orthogonal, R is upper triangular.
    #[test]
    fn qr_reconstructs(a in matrix()) {
        let (m, n) = (a.dims()[0], a.dims()[1]);
        let qr = a.qr().unwrap();
        let tol = 64.0 * (m + n) as f64 * EPS * max_abs(&a).max(1.0);
        prop_assert!(max_diff(&qr.q.matmul(&qr.r).unwrap(), &a) <= tol);
        let qtq = qr.q.transpose().matmul(&qr.q).unwrap();
        prop_assert!(max_diff(&qtq, &NdArray::<f64>::eye(m)) <= 64.0 * m as f64 * EPS);
        for i in 0..m {
            for j in 0..n.min(i) {
                prop_assert!(at(&qr.r, i, j).abs() <= tol, "R[{i},{j}] = {}", at(&qr.r, i, j));
            }
        }
    }

    /// SVD: U diag(s) Vt = A, U and V are orthogonal, s is sorted and >= 0.
    #[test]
    fn svd_reconstructs(a in matrix()) {
        let (m, n) = (a.dims()[0], a.dims()[1]);
        let svd = a.svd().unwrap();
        prop_assert_eq!(svd.s.len(), m.min(n));
        prop_assert!(svd.s.iter().all(|s| *s >= 0.0));
        prop_assert!(svd.s.windows(2).all(|w| w[0] >= w[1]), "s not sorted: {:?}", svd.s);
        let usv = svd.u.matmul(&diag(&svd.s, m, n)).unwrap().matmul(&svd.vt).unwrap();
        let tol = 1e3 * (m + n) as f64 * EPS * max_abs(&a).max(1.0);
        prop_assert!(max_diff(&usv, &a) <= tol, "|USV - A| = {}", max_diff(&usv, &a));
        let utu = svd.u.transpose().matmul(&svd.u).unwrap();
        prop_assert!(max_diff(&utu, &NdArray::<f64>::eye(m)) <= 1e3 * m as f64 * EPS);
        let vvt = svd.vt.matmul(&svd.vt.transpose()).unwrap();
        prop_assert!(max_diff(&vvt, &NdArray::<f64>::eye(n)) <= 1e3 * n as f64 * EPS);
        // The 2-norm of A is the largest singular value.
        let fro = a.norm(None);
        let s_fro = svd.s.iter().map(|s| s * s).sum::<f64>().sqrt();
        prop_assert!((fro - s_fro).abs() <= tol);
    }

    /// Cholesky: L L^T = A for a symmetric positive definite A, L lower triangular.
    #[test]
    fn cholesky_reconstructs(b in dominant()) {
        let n = b.dims()[0];
        let a = b.matmul(&b.transpose()).unwrap();
        let l = a.cholesky().unwrap();
        let tol = 64.0 * n as f64 * EPS * max_abs(&a);
        prop_assert!(max_diff(&l.matmul(&l.transpose()).unwrap(), &a) <= tol);
        for i in 0..n {
            prop_assert!(at(&l, i, i) > 0.0);
            for j in i + 1..n {
                prop_assert_eq!(at(&l, i, j), 0.0);
            }
        }
    }

    /// eigh: A v = lambda v for each pair, values ascending, vectors orthonormal.
    #[test]
    fn eigh_pairs_satisfy_definition(b in matrix()) {
        let a = b.transpose().matmul(&b).unwrap();
        let n = a.dims()[0];
        let e = a.eigh().unwrap();
        prop_assert!(e.values.windows(2).all(|w| w[0] <= w[1]), "not ascending: {:?}", e.values);
        let av = a.matmul(&e.vectors).unwrap();
        let tol = 1e3 * n as f64 * EPS * max_abs(&a).max(1.0);
        for j in 0..n {
            for i in 0..n {
                let lhs = at(&av, i, j);
                let rhs = e.values[j] * at(&e.vectors, i, j);
                prop_assert!((lhs - rhs).abs() <= tol, "pair {j}: {lhs} vs {rhs}");
            }
        }
        let vtv = e.vectors.transpose().matmul(&e.vectors).unwrap();
        prop_assert!(max_diff(&vtv, &NdArray::<f64>::eye(n)) <= 1e3 * n as f64 * EPS);
    }

    /// lstsq on a square invertible system gives the solve result and zero rank deficit.
    #[test]
    fn lstsq_matches_solve_on_square_system(a in dominant(), seed in prop::collection::vec(value(), 8)) {
        let n = a.dims()[0];
        let b = NdArray::new(seed[..n].to_vec(), vec![n]).unwrap();
        let ls = a.lstsq(&b).unwrap();
        let x = a.solve(&b).unwrap();
        prop_assert_eq!(ls.rank, n);
        prop_assert!(max_diff(&ls.x.reshape(vec![n]).unwrap(), &x) <= 1e3 * n as f64 * EPS * max_abs(&x).max(1.0));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// argmin and argmax return the first extreme index, or the first NaN
    /// when there is one, as `numpy.argmin` and `numpy.argmax` do.
    #[test]
    fn argmin_argmax_follow_numpy(v in prop::collection::vec(prop_oneof![6 => -5.0..5.0_f64, 1 => Just(f64::NAN)], 1..32)) {
        let a = NdArray::new(v.clone(), vec![v.len()]).unwrap();
        if let Some(first_nan) = v.iter().position(|x| x.is_nan()) {
            prop_assert_eq!(a.argmin(), Some(first_nan));
            prop_assert_eq!(a.argmax(), Some(first_nan));
        } else {
            let min = v.iter().cloned().fold(f64::INFINITY, f64::min);
            let max = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            prop_assert_eq!(a.argmin(), v.iter().position(|x| *x == min));
            prop_assert_eq!(a.argmax(), v.iter().position(|x| *x == max));
        }
    }
}
