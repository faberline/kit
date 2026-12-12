//! Matrix decompositions: QR, Cholesky, Eigenvalue, SVD, Least Squares.

use super::error::{ArrayError, Result};
use super::ndarray::{try_vec_with_capacity, try_zeros_vec, NdArray};

/// Result of QR decomposition: A = Q * R.
#[non_exhaustive]
pub struct QrResult {
    /// Orthogonal matrix Q (m × m).
    pub q: NdArray<f64>,
    /// Upper triangular matrix R (m × n).
    pub r: NdArray<f64>,
}

/// Result of eigenvalue decomposition.
#[non_exhaustive]
pub struct EigResult {
    /// Eigenvalues (real only, ascending).
    pub values: Vec<f64>,
    /// Eigenvectors as columns of an n × n matrix.
    pub vectors: NdArray<f64>,
}

/// Result of Singular Value Decomposition: A = U * diag(S) * V^T.
#[non_exhaustive]
pub struct SvdResult {
    /// Left singular vectors (m × m).
    pub u: NdArray<f64>,
    /// Singular values (min(m,n)).
    pub s: Vec<f64>,
    /// Right singular vectors transposed (n × n).
    pub vt: NdArray<f64>,
}

/// Result of least squares: min ||Ax - b||^2.
#[non_exhaustive]
pub struct LstsqResult {
    /// Solution vector x.
    pub x: NdArray<f64>,
    /// Sum of squared residuals.
    pub residuals: f64,
    /// Rank of matrix A.
    pub rank: usize,
}

impl NdArray<f64> {
    /// QR decomposition using Householder reflections.
    ///
    /// Returns Q (orthogonal) and R (upper triangular) such that A = Q * R.
    pub fn qr(&self) -> Result<QrResult> {
        if self.ndim() != 2 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![self.ndim()],
            });
        }

        let m = self.dims()[0];
        let n = self.dims()[1];

        // Work on a copy for R
        let mut r_data = self.data.clone();
        // Q starts as identity
        let mut q_data = try_zeros_vec::<f64>(&[m, m])?;
        for i in 0..m {
            q_data[i * m + i] = 1.0;
        }

        let min_mn = m.min(n);

        for k in 0..min_mn {
            // Extract column k below diagonal
            let mut col = vec![0.0; m - k];
            for i in k..m {
                col[i - k] = r_data[i * n + k];
            }

            // Compute Householder vector. The vector does not depend on the scale,
            // so scale the column first. A column of any small size keeps its step.
            let scale = col.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            if scale == 0.0 {
                continue;
            }
            for v in &mut col {
                *v /= scale;
            }
            let norm = col.iter().map(|x| x * x).sum::<f64>().sqrt();

            let sign = if col[0] >= 0.0 { 1.0 } else { -1.0 };
            col[0] += sign * norm;
            // The column has a maximum of 1 after the scaling, so `norm` is at
            // least 1 and `col_norm` is at least `norm`: no zero division.
            let col_norm = col.iter().map(|x| x * x).sum::<f64>().sqrt();
            for v in &mut col {
                *v /= col_norm;
            }

            // Apply H = I - 2*v*v^T to R (columns k..n)
            for j in k..n {
                let mut dot = 0.0;
                for i in 0..col.len() {
                    dot += col[i] * r_data[(k + i) * n + j];
                }
                for i in 0..col.len() {
                    r_data[(k + i) * n + j] -= 2.0 * col[i] * dot;
                }
            }

            // The reflection zeroes column k below the diagonal. Remove the rounding residue.
            for i in k + 1..m {
                r_data[i * n + k] = 0.0;
            }

            // Apply H to Q (all columns)
            for j in 0..m {
                let mut dot = 0.0;
                for i in 0..col.len() {
                    dot += col[i] * q_data[(k + i) * m + j];
                }
                for i in 0..col.len() {
                    q_data[(k + i) * m + j] -= 2.0 * col[i] * dot;
                }
            }
        }

        // Transpose Q (we accumulated H^T, so Q = (H1 H2 ... Hk)^T needs transpose)
        let mut qt = try_zeros_vec::<f64>(&[m, m])?;
        for i in 0..m {
            for j in 0..m {
                qt[i * m + j] = q_data[j * m + i];
            }
        }

        Ok(QrResult {
            q: NdArray::new(qt, vec![m, m])?,
            r: NdArray::new(r_data, vec![m, n])?,
        })
    }

    /// Cholesky decomposition for symmetric positive-definite matrices.
    ///
    /// Returns lower triangular L such that A = L * L^T. Only the lower triangle of A is read.
    /// A matrix that is not positive definite, or that holds a NaN there, is an error.
    pub fn cholesky(&self) -> Result<NdArray<f64>> {
        if self.ndim() != 2 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![self.ndim()],
            });
        }

        let n = self.dims()[0];
        if self.dims()[1] != n {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![n, n],
                got: self.dims().to_vec(),
            });
        }

        let mut l = vec![0.0; n * n];

        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.0;
                for k in 0..j {
                    sum += l[i * n + k] * l[j * n + k];
                }

                if i == j {
                    let diag = self.data[i * n + i] - sum;
                    if diag.is_nan() || diag <= 0.0 {
                        return Err(ArrayError::InvalidOperation(
                            "matrix is not positive definite".into(),
                        ));
                    }
                    l[i * n + j] = diag.sqrt();
                } else {
                    l[i * n + j] = (self.data[i * n + j] - sum) / l[j * n + j];
                }
            }
        }

        NdArray::new(l, vec![n, n])
    }

    /// Eigenvalue decomposition: shifted QR iteration for the eigenvalues,
    /// inverse iteration for the eigenvectors.
    ///
    /// Works on square matrices with finite entries. Returns real eigenvalues
    /// in ascending order and the eigenvectors as columns. Real eigenvalues
    /// only: complex eigenvalues return an error, and so does a failure to
    /// converge.
    pub fn eig(&self) -> Result<EigResult> {
        if self.ndim() != 2 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![self.ndim()],
            });
        }

        let n = self.dims()[0];
        if self.dims()[1] != n {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![n, n],
                got: self.dims().to_vec(),
            });
        }

        if self.data.iter().any(|v| !v.is_finite()) {
            return Err(ArrayError::InvalidOperation(
                "matrix contains NaN or infinity".into(),
            ));
        }

        if n == 0 {
            return Ok(EigResult {
                values: vec![],
                vectors: NdArray::new(vec![], vec![0, 0])?,
            });
        }

        if n == 1 {
            return Ok(EigResult {
                values: vec![self.data[0]],
                vectors: NdArray::new(vec![1.0], vec![1, 1])?,
            });
        }

        // A zero matrix has a zero shift, so the inverse iteration would always
        // meet a singular matrix. Its eigenvectors are the unit vectors.
        if self.data.iter().all(|x| *x == 0.0) {
            let mut identity = vec![0.0; n * n];
            for k in 0..n {
                identity[k * n + k] = 1.0;
            }
            return Ok(EigResult {
                values: vec![0.0; n],
                vectors: NdArray::new(identity, vec![n, n])?,
            });
        }

        // Eigenvalues: reduce a copy of A to Hessenberg form, then shifted QR
        // on its unreduced blocks. V is not accumulated.
        let factor = unit_factor(&self.data);
        let work: Vec<f64> = self.data.iter().map(|x| x * factor).collect();
        let norm_a = work.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let mut a = work.clone();
        hessenberg(&mut a, n);
        let mut values = hessenberg_eigenvalues(&mut a, n)?;
        values.sort_by(f64::total_cmp);

        // Eigenvectors by inverse iteration, one per eigenvalue (the columns of V).
        let mut v_data = vec![0.0; n * n];
        let mut found: Vec<(f64, Vec<f64>)> = Vec::with_capacity(n);
        for (k, &lambda) in values.iter().enumerate() {
            let tol = 1e-8 * lambda.abs().max(norm_a);
            // Vectors already found for the same (repeated) eigenvalue
            let cluster: Vec<Vec<f64>> = found
                .iter()
                .filter(|(mu, _)| (mu - lambda).abs() <= tol)
                .map(|(_, v)| v.clone())
                .collect();
            let v = eigenvector_by_inverse_iteration(&work, n, lambda, &cluster)?;
            for (row, &x) in v.iter().enumerate() {
                v_data[row * n + k] = x;
            }
            found.push((lambda, v));
        }
        for value in &mut values {
            *value /= factor;
        }

        Ok(EigResult {
            values,
            vectors: NdArray::new(v_data, vec![n, n])?,
        })
    }

    /// Symmetric eigenvalue decomposition with the cyclic Jacobi method.
    ///
    /// Returns eigenvalues in ascending order and the eigenvectors as columns.
    /// Returns an error for a non-square, non-symmetric or non-finite matrix,
    /// and when the method does not converge in 100 sweeps.
    #[allow(clippy::needless_range_loop)]
    pub fn eigh(&self) -> Result<EigResult> {
        if self.ndim() != 2 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![self.ndim()],
            });
        }

        let n = self.dims()[0];
        if self.dims()[1] != n {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![n, n],
                got: self.dims().to_vec(),
            });
        }

        if self.data.iter().any(|x| !x.is_finite()) {
            return Err(ArrayError::InvalidOperation(
                "matrix contains NaN or infinity".into(),
            ));
        }

        if n == 0 {
            return Ok(EigResult {
                values: vec![],
                vectors: NdArray::new(vec![], vec![0, 0])?,
            });
        }

        if n == 1 {
            return Ok(EigResult {
                values: vec![self.data[0]],
                vectors: NdArray::new(vec![1.0], vec![1, 1])?,
            });
        }

        // The tolerance follows the largest entry, so it does not depend on the
        // unit of the data.
        let scale = self.data.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        for i in 0..n {
            for j in (i + 1)..n {
                if (self.data[i * n + j] - self.data[j * n + i]).abs() > 1e-12 * scale {
                    return Err(ArrayError::InvalidOperation(
                        "matrix is not symmetric".into(),
                    ));
                }
            }
        }

        let factor = unit_factor(&self.data);
        let mut a: Vec<f64> = self.data.iter().map(|x| x * factor).collect();
        let mut v = vec![0.0; n * n];
        for i in 0..n {
            v[i * n + i] = 1.0;
        }

        let total: f64 = a.iter().map(|x| x * x).sum();
        let off_sq = |a: &[f64]| -> f64 {
            let mut off = 0.0;
            for i in 0..n {
                for j in 0..n {
                    if i != j {
                        off += a[i * n + j] * a[i * n + j];
                    }
                }
            }
            off
        };

        let mut converged = false;
        let settled = |a: &[f64]| {
            let off = off_sq(a);
            off == 0.0 || off < 1e-30 * total
        };
        for _sweep in 0..100 {
            if settled(&a) {
                converged = true;
                break;
            }
            for p in 0..n {
                for q in (p + 1)..n {
                    let apq = a[p * n + q];
                    if apq == 0.0 {
                        continue;
                    }
                    let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                    let t = if theta == 0.0 {
                        1.0
                    } else {
                        theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                    };
                    let c = 1.0 / (t * t + 1.0).sqrt();
                    let s = t * c;

                    for k in 0..n {
                        let (akp, akq) = (a[k * n + p], a[k * n + q]);
                        a[k * n + p] = c * akp - s * akq;
                        a[k * n + q] = s * akp + c * akq;
                    }
                    for k in 0..n {
                        let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                        a[p * n + k] = c * apk - s * aqk;
                        a[q * n + k] = s * apk + c * aqk;
                    }
                    for k in 0..n {
                        let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                        v[k * n + p] = c * vkp - s * vkq;
                        v[k * n + q] = s * vkp + c * vkq;
                    }
                }
            }
        }
        if !(converged || settled(&a)) {
            return Err(ArrayError::InvalidOperation("eigh did not converge".into()));
        }

        let raw: Vec<f64> = (0..n).map(|i| a[i * n + i] / factor).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&x, &y| raw[x].total_cmp(&raw[y]));

        let values: Vec<f64> = order.iter().map(|&i| raw[i]).collect();
        let mut vectors_data = vec![0.0; n * n];
        for row in 0..n {
            for (new_col, &old_col) in order.iter().enumerate() {
                vectors_data[row * n + new_col] = v[row * n + old_col];
            }
        }

        Ok(EigResult {
            values,
            vectors: NdArray::new(vectors_data, vec![n, n])?,
        })
    }

    /// Singular Value Decomposition: A = U * diag(S) * V^T.
    ///
    /// Uses one-sided Jacobi on the columns of A. It never forms A^T * A and
    /// never calls `eig`, so small singular values keep their accuracy.
    /// Returns U (m × m), S (min(m, n), descending) and V^T (n × n).
    /// Returns an error for a NaN or infinite entry, or when the sweeps do
    /// not converge.
    pub fn svd(&self) -> Result<SvdResult> {
        if self.ndim() != 2 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![self.ndim()],
            });
        }

        let m = self.dims()[0];
        let n = self.dims()[1];

        // U is m x m and V^T is n x n, and they can be large for an empty matrix.
        // Check that they fit before any work.
        try_vec_with_capacity::<f64>(&[m, m])?;
        try_vec_with_capacity::<f64>(&[n, n])?;

        if self.data.iter().any(|x| !x.is_finite()) {
            return Err(ArrayError::InvalidOperation(
                "matrix contains NaN or infinity".into(),
            ));
        }

        if m >= n {
            let (u_thin, s, v) = svd_tall(&self.data, m, n)?;
            let u_cols: Vec<Vec<f64>> = (0..n)
                .map(|j| (0..m).map(|i| u_thin[i * n + j]).collect())
                .collect();
            let u = to_row_major(&complete_basis(u_cols, m)?, m);
            // V^T is the transpose of V.
            let mut vt = vec![0.0; n * n];
            for row in 0..n {
                for col in 0..n {
                    vt[row * n + col] = v[col * n + row];
                }
            }
            Ok(SvdResult {
                u: NdArray::new(u, vec![m, m])?,
                s,
                vt: NdArray::new(vt, vec![n, n])?,
            })
        } else {
            // A^T = U' S V'^T, so A = V' S U'^T.
            let mut at = vec![0.0; n * m];
            for i in 0..m {
                for j in 0..n {
                    at[j * m + i] = self.data[i * n + j];
                }
            }
            let (u_thin, s, v) = svd_tall(&at, n, m)?;
            // U = V' (m × m). The rows of V^T for the first m singular
            // values are the columns of U'; complete them to an n × n basis.
            let u_cols: Vec<Vec<f64>> = (0..m)
                .map(|j| (0..n).map(|i| u_thin[i * m + j]).collect())
                .collect();
            let w = to_row_major(&complete_basis(u_cols, n)?, n);
            let mut vt = vec![0.0; n * n];
            for row in 0..n {
                for col in 0..n {
                    vt[row * n + col] = w[col * n + row];
                }
            }
            Ok(SvdResult {
                u: NdArray::new(v, vec![m, m])?,
                s,
                vt: NdArray::new(vt, vec![n, n])?,
            })
        }
    }

    /// Thin SVD of a 2-D matrix with `k = min(m, n)`. Returns `(u, s, vt)`:
    /// `u` is `m x k`, `s` has `k` values, `vt` is `k x n`, all row-major.
    /// It makes no complete basis, so memory is O(m * n).
    fn thin_svd(&self) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let m = self.dims()[0];
        let n = self.dims()[1];
        if self.data.iter().any(|x| !x.is_finite()) {
            return Err(ArrayError::InvalidOperation(
                "matrix contains NaN or infinity".into(),
            ));
        }
        if m >= n {
            let (u, s, v) = svd_tall(&self.data, m, n)?;
            let mut vt = vec![0.0; n * n];
            for row in 0..n {
                for col in 0..n {
                    vt[row * n + col] = v[col * n + row];
                }
            }
            Ok((u, s, vt))
        } else {
            // A^T = U' S V'^T, so A = V' S U'^T.
            let at = self.t()?;
            let (u_thin, s, v) = svd_tall(&at.data, n, m)?;
            let mut vt = vec![0.0; m * n];
            for row in 0..m {
                for col in 0..n {
                    vt[row * n + col] = u_thin[col * m + row];
                }
            }
            Ok((v, s, vt))
        }
    }

    /// Least squares solution: min ||Ax - b||^2.
    ///
    /// Uses the SVD. For a rank-deficient or underdetermined system, `x` is
    /// the minimum-norm solution, as in NumPy. A singular value counts as zero
    /// when it is not larger than `eps * max(m, n) * s_max`.
    pub fn lstsq(&self, b: &NdArray<f64>) -> Result<LstsqResult> {
        if self.ndim() != 2 || b.ndim() != 1 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2, 1],
                got: vec![self.ndim(), b.ndim()],
            });
        }

        let m = self.dims()[0];
        let n = self.dims()[1];
        if b.size() != m {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![m],
                got: vec![b.size()],
            });
        }

        // Minimum-norm solution x = V * S^+ * U^T * b. A singular value is
        // zero when it is not larger than eps * max(m, n) * s_max, as in NumPy
        // with rcond=None, so the cutoff follows the scale of A. The thin SVD
        // is enough: memory is O(m * n) and time is O(m * n^2).
        // The solution has n entries, and V^T has n columns. Check that n * n
        // does not overflow before any work, as `svd` does.
        if n.checked_mul(n).is_none() {
            return Err(ArrayError::InvalidOperation(format!(
                "result shape {:?} is too large",
                [n, n]
            )));
        }
        let (u, s, vt) = self.thin_svd()?;
        let k = s.len();
        let s_max = s.first().copied().unwrap_or(0.0);
        let cutoff = f64::EPSILON * m.max(n) as f64 * s_max;
        let mut x = vec![0.0; n];
        let mut eff_rank = 0;
        for (i, &si) in s.iter().enumerate() {
            if si <= cutoff {
                continue;
            }
            eff_rank += 1;
            let ut_b: f64 = (0..m).map(|r| u[r * k + i] * b.data[r]).sum();
            let coef = ut_b / si;
            for (j, xj) in x.iter_mut().enumerate() {
                *xj += coef * vt[i * n + j];
            }
        }

        // Compute residuals: ||Ax - b||^2
        let x_arr = NdArray::new(x.clone(), vec![n])?;
        let ax = self.dot(&x_arr)?;
        let residuals: f64 = ax
            .data
            .iter()
            .zip(b.data.iter())
            .map(|(&a, &bi)| (a - bi).powi(2))
            .sum();

        Ok(LstsqResult {
            x: NdArray::new(x, vec![n])?,
            residuals,
            rank: eff_rank,
        })
    }

    /// Transpose helper for 2D arrays.
    fn t(&self) -> Result<NdArray<f64>> {
        if self.ndim() != 2 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![self.ndim()],
            });
        }
        let m = self.dims()[0];
        let n = self.dims()[1];
        let mut result = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                result[j * m + i] = self.data[i * n + j];
            }
        }
        NdArray::new(result, vec![n, m])
    }
}

/// Reduces the n x n row-major matrix `a` to upper Hessenberg form with
/// Householder reflections. A reflection is a similarity transform, so the
/// eigenvalues do not change.
fn hessenberg(a: &mut [f64], n: usize) {
    for k in 0..n.saturating_sub(2) {
        let norm = (k + 1..n).map(|i| a[i * n + k].powi(2)).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        let alpha = if a[(k + 1) * n + k] > 0.0 {
            -norm
        } else {
            norm
        };
        // v = x - alpha e1, where x is the column k below the diagonal
        let mut v = vec![0.0; n];
        for (i, vi) in v.iter_mut().enumerate().skip(k + 1) {
            *vi = a[i * n + k];
        }
        v[k + 1] -= alpha;
        // `norm` is not zero, so `v[k + 1]` has a size of at least `norm`: `vv` is not zero.
        let vv: f64 = v.iter().map(|x| x * x).sum();
        // A = H A: the rows k+1.. of every column
        for j in 0..n {
            let s: f64 = (k + 1..n).map(|i| v[i] * a[i * n + j]).sum();
            let f = 2.0 * s / vv;
            for (i, vi) in v.iter().enumerate().skip(k + 1) {
                a[i * n + j] -= f * vi;
            }
        }
        // A = A H: the columns k+1.. of every row
        for i in 0..n {
            let s: f64 = (k + 1..n).map(|j| a[i * n + j] * v[j]).sum();
            let f = 2.0 * s / vv;
            for (j, vj) in v.iter().enumerate().skip(k + 1) {
                a[i * n + j] -= f * vj;
            }
        }
        for i in k + 2..n {
            a[i * n + k] = 0.0;
        }
    }
}

/// True when the sub-diagonal entry `a[i][i-1]` (i >= 1) of the n x n row-major
/// matrix `a` is negligible.
fn negligible_sub(a: &[f64], n: usize, i: usize) -> bool {
    let sub = a[i * n + i - 1].abs();
    sub == 0.0 || sub <= 1e-12 * (a[i * n + i].abs() + a[(i - 1) * n + i - 1].abs())
}

/// Eigenvalues of the n x n row-major upper Hessenberg matrix `a` by shifted QR
/// iteration. The matrix is split at negligible sub-diagonal entries, and each
/// unreduced block is iterated until it is 1x1 or 2x2. A 1x1 block gives a real
/// eigenvalue, a 2x2 block gives two real roots, and a complex 2x2 block is an error.
fn hessenberg_eigenvalues(a: &mut [f64], n: usize) -> Result<Vec<f64>> {
    let max_iter = 50 * n;
    let mut values = Vec::with_capacity(n);
    let mut hi = n - 1;
    let mut iter = 0;
    loop {
        // The unreduced block [lo..=hi]: the entry above its first row is negligible
        let mut lo = hi;
        while lo > 0 && !negligible_sub(a, n, lo) {
            lo -= 1;
        }
        if lo > 0 {
            a[lo * n + lo - 1] = 0.0;
        }
        if lo == hi {
            values.push(a[hi * n + hi]);
        } else if lo + 1 == hi {
            let (p, q, r, s) = (
                a[lo * n + lo],
                a[lo * n + hi],
                a[hi * n + lo],
                a[hi * n + hi],
            );
            let disc = ((p - s) / 2.0).powi(2) + q * r;
            if disc < 0.0 {
                return Err(ArrayError::InvalidOperation(
                    "matrix has complex eigenvalues".into(),
                ));
            }
            let mid = (p + s) / 2.0;
            values.push(mid - disc.sqrt());
            values.push(mid + disc.sqrt());
        } else {
            if iter == max_iter {
                return Err(ArrayError::InvalidOperation("eig did not converge".into()));
            }
            iter += 1;
            qr_step(a, n, lo, hi, iter)?;
            continue;
        }
        if lo == 0 {
            return Ok(values);
        }
        hi = lo - 1;
        iter = 0;
    }
}

/// One shifted QR step on the unreduced block [lo..=hi] of the Hessenberg matrix
/// `a`, written back in place. The shift is the Wilkinson shift of the bottom 2x2
/// of the block, or its corner entry when that 2x2 is complex. Every tenth step
/// of a block uses an exceptional shift, so a stall ends.
fn qr_step(a: &mut [f64], n: usize, lo: usize, hi: usize, iter: usize) -> Result<()> {
    let m = hi - lo + 1;
    let (p, q, r, s) = (
        a[(hi - 1) * n + hi - 1],
        a[(hi - 1) * n + hi],
        a[hi * n + hi - 1],
        a[hi * n + hi],
    );
    let shift = if iter.is_multiple_of(10) {
        s + r.abs()
    } else if ((p - s) / 2.0).powi(2) + q * r < 0.0 {
        s
    } else {
        wilkinson_shift(p, q, r, s)
    };
    let mut block = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            block[i * m + j] = a[(lo + i) * n + lo + j];
        }
        block[i * m + i] -= shift;
    }
    let qr = NdArray::new(block, vec![m, m])?.qr()?;
    let rq = qr.r.matmul(&qr.q)?;
    for i in 0..m {
        for j in 0..m {
            a[(lo + i) * n + lo + j] = rq.data[i * m + j];
        }
        a[(lo + i) * n + lo + i] += shift;
    }
    Ok(())
}

/// Solves `m * x = b` for an n x n row-major matrix `m` by Gaussian elimination
/// with partial pivoting. Returns None for a singular or non-finite result.
fn solve_linear(m: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut a = m.to_vec();
    let mut x = b.to_vec();
    for col in 0..n {
        let mut piv = col;
        for row in col + 1..n {
            if a[row * n + col].abs() > a[piv * n + col].abs() {
                piv = row;
            }
        }
        if a[piv * n + col].abs() <= 1e-300 {
            return None;
        }
        if piv != col {
            for k in 0..n {
                a.swap(col * n + k, piv * n + k);
            }
            x.swap(col, piv);
        }
        for row in col + 1..n {
            let factor = a[row * n + col] / a[col * n + col];
            for k in col..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            x[row] -= factor * x[col];
        }
    }
    for row in (0..n).rev() {
        let mut sum = x[row];
        for k in row + 1..n {
            sum -= a[row * n + k] * x[k];
        }
        x[row] = sum / a[row * n + row];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Eigenvector of the real eigenvalue `lambda` of the n x n row-major matrix `a`,
/// by inverse iteration. `cluster` holds the vectors already found for the same
/// eigenvalue; the new vector is made orthogonal to them. A vector is accepted
/// only when its residual `|A v - lambda v|` is small. Otherwise the next start
/// vector is tried.
fn eigenvector_by_inverse_iteration(
    a: &[f64],
    n: usize,
    lambda: f64,
    cluster: &[Vec<f64>],
) -> Result<Vec<f64>> {
    let norm_a = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let scale = 1e-10 * lambda.abs().max(norm_a);
    let tol = 1e-9 * norm_a;
    // The ones vector first, then the unit vectors
    let mut starts: Vec<Vec<f64>> = vec![vec![1.0; n]];
    for k in 0..n {
        let mut e = vec![0.0; n];
        e[k] = 1.0;
        starts.push(e);
    }
    for start in &starts {
        // Up to four tries with the shift perturbed by a factor 10 each time
        let mut delta = scale;
        for _ in 0..4 {
            let mut m = a.to_vec();
            for i in 0..n {
                m[i * n + i] -= lambda + delta;
            }
            if let Some(v) = inverse_iterate(&m, n, start.clone(), cluster) {
                if residual(a, n, lambda, &v) <= tol {
                    return Ok(v);
                }
            }
            delta *= 10.0;
        }
    }
    if !cluster.is_empty() {
        // A defective repeated eigenvalue has fewer independent eigenvectors than
        // its multiplicity. Then the vector without the orthogonality step is
        // returned: the columns are equal, and each one is still an eigenvector.
        return eigenvector_by_inverse_iteration(a, n, lambda, &[]);
    }
    Err(ArrayError::InvalidOperation(
        "eigenvector did not converge".into(),
    ))
}

/// Largest `|(A v)_i - lambda v_i|` over the rows of the n x n matrix `a`.
fn residual(a: &[f64], n: usize, lambda: f64, v: &[f64]) -> f64 {
    (0..n)
        .map(|i| {
            let av: f64 = (0..n).map(|j| a[i * n + j] * v[j]).sum();
            (av - lambda * v[i]).abs()
        })
        .fold(0.0, f64::max)
}

/// Up to ten steps of inverse iteration with the matrix `m`, starting from `v`.
/// After each step the vector is made orthogonal to `cluster` and normalized.
/// Returns None when a solve fails or the vector lies in the span of `cluster`.
fn inverse_iterate(m: &[f64], n: usize, mut v: Vec<f64>, cluster: &[Vec<f64>]) -> Option<Vec<f64>> {
    for _ in 0..10 {
        v = solve_linear(m, &v, n)?;
        let before = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for c in cluster {
            let dot: f64 = v.iter().zip(c).map(|(x, y)| x * y).sum();
            for (x, y) in v.iter_mut().zip(c) {
                *x -= dot * y;
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        // A vector that lies (almost) in the span of `cluster` leaves only rounding
        // noise after the projection, so it is rejected
        if !(norm.is_finite() && norm > 0.0 && norm > 1e-8 * before) {
            return None;
        }
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
    // Fix the sign: the first non-zero entry is positive
    let flip = v.iter().find(|x| x.abs() > 1e-12).is_some_and(|x| *x < 0.0);
    if flip {
        for x in v.iter_mut() {
            *x = -*x;
        }
    }
    Some(v)
}

/// A power of two that brings the largest entry of `data` near 1 when it is
/// below 1e-100 or above 1e100. Otherwise the factor is 1. The eigenvalue
/// methods square the entries, and a square of a value out of this range can
/// underflow or overflow. A power of two makes no rounding error.
fn unit_factor(data: &[f64]) -> f64 {
    let max = data.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if max == 0.0 || (1e-100..=1e100).contains(&max) {
        return 1.0;
    }
    // 2^1023 is the largest power of two. It also brings a subnormal entry
    // into the range.
    2.0_f64.powi((-max.log2().floor() as i32).min(1023))
}

/// Wilkinson shift for QR iteration.
fn wilkinson_shift(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let delta = (a - d) / 2.0;
    let bc = b * c;
    if delta.abs() < 1e-14 {
        d - bc.abs().sqrt()
    } else {
        d - bc / (delta + delta.signum() * (delta * delta + bc).abs().sqrt())
    }
}

/// Maximum number of Jacobi sweeps that `svd` runs before it gives up.
const SVD_MAX_SWEEPS: usize = 60;

/// One-sided (Hestenes) Jacobi SVD for `rows >= cols`.
///
/// `data` is `rows × cols`, row-major. Returns `(u, s, v)`:
/// - `u`: thin U, `rows × cols`, row-major. A column with a zero singular
///   value is all zero; `complete_basis` fills it.
/// - `s`: the `cols` singular values, descending.
/// - `v`: `cols × cols`, row-major, orthogonal, columns in the order of `s`.
fn svd_tall(data: &[f64], rows: usize, cols: usize) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let m = rows;
    let n = cols;
    // Scale A so that its largest entry is 1. The sums of squares below then
    // neither overflow nor underflow. The singular values are scaled back at
    // the end. A zero or non-finite maximum leaves A as it is.
    let amax = data.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
    let scale = if amax > 0.0 && amax.is_finite() {
        amax
    } else {
        1.0
    };
    let mut w: Vec<f64> = data.iter().map(|x| x / scale).collect();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let frob2: f64 = w.iter().map(|x| x * x).sum();

    let mut converged = false;
    for _ in 0..SVD_MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0;
                let mut beta = 0.0;
                let mut gamma = 0.0;
                for i in 0..m {
                    let wp = w[i * n + p];
                    let wq = w[i * n + q];
                    alpha += wp * wp;
                    beta += wq * wq;
                    gamma += wp * wq;
                }
                // Skip a pair that is orthogonal already. Skip also a column
                // that is zero within rounding: its norm is below
                // 1e-15 * ||A||_F, so a relative test alone never settles it.
                if gamma == 0.0
                    || gamma.abs() <= 1e-15 * (alpha * beta).sqrt()
                    || alpha.min(beta) <= 1e-30 * frob2
                {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta == 0.0 {
                    1.0
                } else {
                    zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for i in 0..m {
                    let wp = w[i * n + p];
                    let wq = w[i * n + q];
                    w[i * n + p] = c * wp - s * wq;
                    w[i * n + q] = s * wp + c * wq;
                }
                for i in 0..n {
                    let vp = v[i * n + p];
                    let vq = v[i * n + q];
                    v[i * n + p] = c * vp - s * vq;
                    v[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(ArrayError::InvalidOperation("svd did not converge".into()));
    }

    // The column norms are the singular values. Sort them descending and
    // permute the columns of V in the same way.
    let norms: Vec<f64> = (0..n)
        .map(|j| {
            (0..m)
                .map(|i| w[i * n + j] * w[i * n + j])
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| norms[b].total_cmp(&norms[a]));
    let s0 = order.first().map_or(0.0, |&j| norms[j]);

    let mut u = vec![0.0; m * n];
    let mut v_sorted = vec![0.0; n * n];
    for (new_j, &old_j) in order.iter().enumerate() {
        let sj = norms[old_j];
        if s0 > 0.0 && sj > 1e-14 * s0 {
            for i in 0..m {
                u[i * n + new_j] = w[i * n + old_j] / sj;
            }
        }
        for i in 0..n {
            v_sorted[i * n + new_j] = v[i * n + old_j];
        }
    }
    let s: Vec<f64> = order.iter().map(|&j| norms[j] * scale).collect();
    Ok((u, s, v_sorted))
}

/// Completes `cols` to an orthonormal basis of R^d.
///
/// `cols` holds unit vectors of length `d`, in order. A zero vector is
/// dropped. The result has `d` orthonormal vectors; the kept vectors come
/// first, in their order.
fn complete_basis(cols: Vec<Vec<f64>>, d: usize) -> Result<Vec<Vec<f64>>> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(d);
    for col in cols {
        if col.iter().any(|&x| x != 0.0) {
            basis.push(col);
        }
    }
    for k in 0..d {
        if basis.len() == d {
            break;
        }
        let mut cand = vec![0.0; d];
        cand[k] = 1.0;
        // Gram-Schmidt, applied twice for stability.
        for _ in 0..2 {
            for b in &basis {
                let dot: f64 = cand.iter().zip(b).map(|(x, y)| x * y).sum();
                for (c, y) in cand.iter_mut().zip(b) {
                    *c -= dot * y;
                }
            }
        }
        let norm = cand.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-8 {
            for c in cand.iter_mut() {
                *c /= norm;
            }
            basis.push(cand);
        }
    }
    if basis.len() != d {
        return Err(svd_basis_incomplete());
    }
    Ok(basis)
}

/// The error for an SVD basis that has fewer vectors than needed.
fn svd_basis_incomplete() -> ArrayError {
    ArrayError::InvalidOperation("svd basis is incomplete".into())
}

/// Packs `cols` (each of length `d`) as the columns of a `d × d` row-major matrix.
fn to_row_major(cols: &[Vec<f64>], d: usize) -> Vec<f64> {
    let mut out = vec![0.0; d * d];
    for (j, col) in cols.iter().enumerate() {
        for (i, &x) in col.iter().enumerate() {
            out[i * d + j] = x;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qr_identity() {
        let a = NdArray::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
        let qr = a.qr().unwrap();
        // Q*R should reconstruct A (signs of Q/R may differ)
        let reconstructed = qr.q.matmul(&qr.r).unwrap();
        for i in 0..4 {
            assert!((reconstructed.data[i] - a.data[i]).abs() < 1e-10);
        }
        // Q should be orthogonal: Q^T * Q = I
        let qt = NdArray::new(
            vec![qr.q.data[0], qr.q.data[2], qr.q.data[1], qr.q.data[3]],
            vec![2, 2],
        )
        .unwrap();
        let qtq = qt.matmul(&qr.q).unwrap();
        for i in 0..2 {
            assert!((qtq.data[i * 2 + i] - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_qr_reconstruction() {
        let a = NdArray::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]).unwrap();
        let qr = a.qr().unwrap();
        let reconstructed = qr.q.matmul(&qr.r).unwrap();
        for i in 0..6 {
            assert!((reconstructed.data[i] - a.data[i]).abs() < 1e-10);
        }
    }

    #[test]
    fn test_cholesky() {
        // Symmetric positive definite: [[4, 2], [2, 3]]
        let a = NdArray::new(vec![4.0, 2.0, 2.0, 3.0], vec![2, 2]).unwrap();
        let l = a.cholesky().unwrap();
        // L * L^T should equal A
        let lt =
            NdArray::new(vec![l.data[0], l.data[2], l.data[1], l.data[3]], vec![2, 2]).unwrap();
        let result = l.matmul(&lt).unwrap();
        for i in 0..4 {
            assert!((result.data[i] - a.data[i]).abs() < 1e-10);
        }
    }

    #[test]
    fn test_cholesky_not_positive_definite() {
        let a = NdArray::new(vec![1.0, 2.0, 2.0, 1.0], vec![2, 2]).unwrap();
        assert!(a.cholesky().is_err());
    }

    #[test]
    fn test_eig_diagonal() {
        // Diagonal matrix: eigenvalues are diagonal elements
        let a = NdArray::new(vec![3.0, 0.0, 0.0, 5.0], vec![2, 2]).unwrap();
        let eig = a.eig().unwrap();
        let mut vals = eig.values.clone();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((vals[0] - 3.0).abs() < 1e-6);
        assert!((vals[1] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_eig_symmetric() {
        // Symmetric: [[2, 1], [1, 2]], eigenvalues = 1, 3
        let a = NdArray::new(vec![2.0, 1.0, 1.0, 2.0], vec![2, 2]).unwrap();
        let eig = a.eig().unwrap();
        let mut vals = eig.values.clone();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((vals[0] - 1.0).abs() < 1e-6);
        assert!((vals[1] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_svd_reconstruction() {
        let a = NdArray::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let svd = a.svd().unwrap();

        // Reconstruct: U * diag(S) * V^T
        let m = 2;
        let n = 2;
        let mut result = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut val = 0.0;
                for k in 0..svd.s.len() {
                    val += svd.u.data[i * m + k] * svd.s[k] * svd.vt.data[k * n + j];
                }
                result[i * n + j] = val;
            }
        }

        for (i, r) in result.iter().enumerate().take(4) {
            assert!((*r - a.data[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_lstsq_exact() {
        // Exact system: 2x2
        let a = NdArray::new(vec![1.0, 1.0, 1.0, -1.0], vec![2, 2]).unwrap();
        let b = NdArray::new(vec![3.0, 1.0], vec![2]).unwrap();
        let result = a.lstsq(&b).unwrap();
        assert!((result.x.data[0] - 2.0).abs() < 1e-6);
        assert!((result.x.data[1] - 1.0).abs() < 1e-6);
        assert!(result.residuals < 1e-10);
    }

    #[test]
    fn test_lstsq_overdetermined() {
        // Overdetermined: 3 equations, 2 unknowns
        // y ≈ x: points (1,1), (2,2), (3,3.1)
        let a = NdArray::new(vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0], vec![3, 2]).unwrap();
        let b = NdArray::new(vec![1.0, 2.0, 3.1], vec![3]).unwrap();
        let result = a.lstsq(&b).unwrap();
        // Solution should be close to the mean
        assert!(result.rank == 1 || result.rank == 2);
    }

    #[test]
    fn lstsq_of_a_wide_matrix_gives_the_minimum_norm_solution() {
        // x + y = 2: the minimum-norm solution is [1, 1]
        let a = NdArray::new(vec![1.0, 1.0], vec![1, 2]).unwrap();
        let b = NdArray::new(vec![2.0], vec![1]).unwrap();
        let result = a.lstsq(&b).unwrap();
        assert_eq!(result.rank, 1);
        assert!((result.x.data()[0] - 1.0).abs() < 1e-12);
        assert!((result.x.data()[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn t_rejects_non_2d() {
        let v = NdArray::new(vec![1.0, 2.0], vec![2]).unwrap();
        assert_eq!(
            v.t().err(),
            Some(ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![1]
            })
        );
    }

    #[test]
    fn solve_linear_singular_is_none() {
        assert!(solve_linear(&[0.0; 4], &[1.0, 1.0], 2).is_none());
    }

    #[test]
    fn svd_basis_incomplete_names_the_cause() {
        assert_eq!(
            svd_basis_incomplete(),
            ArrayError::InvalidOperation("svd basis is incomplete".into())
        );
    }

    #[test]
    fn eigenvector_for_a_wrong_eigenvalue_is_error() {
        // 100 is not an eigenvalue of diag(1, 2): no start vector passes the residual test
        let err =
            eigenvector_by_inverse_iteration(&[1.0, 0.0, 0.0, 2.0], 2, 100.0, &[]).unwrap_err();
        assert_eq!(
            err,
            ArrayError::InvalidOperation("eigenvector did not converge".into())
        );
    }

    #[test]
    fn wilkinson_shift_equal_diagonal() {
        // delta = 0, so the shift is d - sqrt(|b c|) = 2 - 3
        assert_eq!(wilkinson_shift(2.0, 3.0, 3.0, 2.0), -1.0);
    }

    // The tests below drive the remaining paths in this unit-test binary.
    // llvm-cov counts a function by its best copy, and the unit-test copy
    // is a different copy from the one the integration tests use.

    #[test]
    fn cholesky_rejects_non_2d_and_non_square_input() {
        let v = NdArray::new(vec![1.0, 2.0], vec![2]).unwrap();
        assert_eq!(
            v.cholesky().unwrap_err(),
            ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![1],
            }
        );
        let r = NdArray::new(vec![1.0; 6], vec![2, 3]).unwrap();
        assert_eq!(
            r.cholesky().unwrap_err(),
            ArrayError::ShapeMismatch {
                expected: vec![2, 2],
                got: vec![2, 3],
            }
        );
    }

    #[test]
    fn lstsq_rejects_bad_shapes() {
        let a = NdArray::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
        let b2 = NdArray::new(vec![1.0; 4], vec![2, 2]).unwrap();
        assert_eq!(
            a.lstsq(&b2).err().unwrap(),
            ArrayError::ShapeMismatch {
                expected: vec![2, 1],
                got: vec![2, 2],
            }
        );
        let b3 = NdArray::new(vec![1.0; 3], vec![3]).unwrap();
        assert_eq!(
            a.lstsq(&b3).err().unwrap(),
            ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![3],
            }
        );
    }

    #[test]
    fn eig_of_a_defective_matrix_uses_the_fallback_eigenvector() {
        // np.linalg.eig(np.array([[1.,1.,0.],[0.,1.,0.],[0.,0.,2.]])): values [1, 1, 2].
        // The repeated value 1 has one eigenvector, [1, 0, 0].
        let data = vec![1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0];
        let a = NdArray::new(data.clone(), vec![3, 3]).unwrap();
        let r = a.eig().unwrap();
        for (got, want) in r.values.iter().zip([1.0, 1.0, 2.0]) {
            assert!((got - want).abs() <= 1e-9, "value {got} != {want}");
        }
        for (k, &lambda) in r.values.iter().enumerate() {
            let v: Vec<f64> = (0..3).map(|i| r.vectors.data[i * 3 + k]).collect();
            assert!(residual(&data, 3, lambda, &v) <= 1e-9);
        }
    }

    #[test]
    fn wilkinson_shift_unequal_diagonal() {
        // delta = 1 and b c = 1: 2 - 1 / (1 + sqrt(2)) = 3 - sqrt(2)
        let got = wilkinson_shift(4.0, 1.0, 1.0, 2.0);
        assert!((got - (3.0 - 2.0_f64.sqrt())).abs() < 1e-15, "{got}");
    }

    /// The eigenvalues follow the unit of the data, and the vectors do not
    /// change (#1628).
    #[test]
    fn eig_and_eigh_do_not_depend_on_the_scale() {
        let base = [2.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 4.0];
        let at =
            |unit: f64| NdArray::new(base.iter().map(|x| x * unit).collect(), vec![3, 3]).unwrap();
        let (eig, eigh) = (at(1.0).eig().unwrap(), at(1.0).eigh().unwrap());
        for unit in [1e-300, 1e-160, 1e-13, 1e13, 1e160, 1e300] {
            let pairs = [(at(unit).eig(), &eig), (at(unit).eigh(), &eigh)];
            for (got, want) in pairs {
                let got = got.unwrap();
                for (x, y) in got.values.iter().zip(&want.values) {
                    assert!((x / unit - y).abs() < 1e-9, "{unit:e}: {x} {y}");
                }
                for (x, y) in got.vectors.data().iter().zip(want.vectors.data()) {
                    assert!((x.abs() - y.abs()).abs() < 1e-7, "{unit:e}: {x} {y}");
                }
            }
        }
        // The smallest subnormal value.
        let tiny = NdArray::new(vec![0.0, 5e-324, 5e-324, 0.0], vec![2, 2]).unwrap();
        assert_eq!(tiny.eigh().unwrap().values, [-5e-324, 5e-324]);
    }

    #[test]
    fn eigh_refuses_a_small_matrix_that_is_not_symmetric() {
        for unit in [1.0, 1e-13, 1e-200] {
            let a = NdArray::new(vec![unit, 2.0 * unit, 0.0, unit], vec![2, 2]).unwrap();
            let err = a.eigh().err().unwrap().to_string();
            assert!(err.contains("not symmetric"), "{unit:e}: {err}");
        }
    }
}
