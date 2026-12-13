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
    /// back substitution in the triangular Schur form for the eigenvectors.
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

        // Reduce a copy of A to Hessenberg form, then to the triangular Schur
        // form `t` with shifted QR steps. `q` holds the product of all steps.
        let factor = unit_factor(&self.data);
        let mut t: Vec<f64> = self.data.iter().map(|x| x * factor).collect();
        let (order, scale, cap) = balance(&mut t, n);
        let mut noise = Noise::new(n, cap);
        let mut q = hessenberg(&mut t, n, &mut noise);
        triangular_schur(&mut t, &mut q, n, &mut noise, 50 * n)?;
        let mut ranks: Vec<usize> = (0..n).collect();
        ranks.sort_by(|&i, &j| t[i * n + i].total_cmp(&t[j * n + j]));
        let mut values: Vec<f64> = ranks.iter().map(|&i| t[i * n + i]).collect();

        let mut v_data = vec![0.0; n * n];
        for (column, &k) in ranks.iter().enumerate() {
            // `v` is a vector of `t`, `q v` one of the balanced matrix, and
            // `d q v` in the old order one of the matrix.
            let v = triangular_eigenvector(&t, n, k, &noise);
            let mut col = vec![0.0; n];
            for (row, &i) in order.iter().enumerate() {
                let x: f64 = q[row * n..][..=k].iter().zip(&v).map(|(a, b)| a * b).sum();
                col[i] = x * scale[row];
            }
            let max = col.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            col.iter_mut().for_each(|x| *x /= max);
            let norm = col.iter().map(|x| x * x).sum::<f64>().sqrt();
            col.iter_mut().for_each(|x| *x /= norm);
            first_entry_positive(&mut col);
            for (row, &x) in col.iter().enumerate() {
                v_data[row * n + column] = x;
            }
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

        jacobi_sweeps(&mut a, &mut v, n, EIGH_MAX_SWEEPS)?;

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
            let (u_thin, s, v) = svd_tall(&self.data, m, n, SVD_MAX_SWEEPS)?;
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
            let (u_thin, s, v) = svd_tall(&at, n, m, SVD_MAX_SWEEPS)?;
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
            let (u, s, v) = svd_tall(&self.data, m, n, SVD_MAX_SWEEPS)?;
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
            let (u_thin, s, v) = svd_tall(&at.data, n, m, SVD_MAX_SWEEPS)?;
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

/// Balances the n x n row-major matrix `a`, as LAPACK `gebal` does. Rows and
/// columns in very different units then have the same weight.
///
/// The matrix becomes `D^-1 P^T a P D`. The permutation `P` moves each row or
/// column that holds an eigenvalue on its own to the end or to the start, so
/// only a block in the middle needs the QR iteration. The diagonal `D` holds
/// powers of two. It brings the sum of each row of the block near the sum of its
/// column, and makes the entries outside the block not larger than the rest.
///
/// Returns the old index of each row, the diagonal of `D`, and the rounding
/// error of the block.
fn balance(a: &mut [f64], n: usize) -> (Vec<usize>, Vec<f64>, f64) {
    let mut order: Vec<usize> = (0..n).collect();
    let (mut lo, mut hi) = (0, n);
    let zero = |order: &[usize], i: usize, row: bool| {
        order.iter().filter(|&&j| j != i).all(|&j| {
            let k = if row { i * n + j } else { j * n + i };
            a[k] == 0.0
        })
    };
    loop {
        let block = &order[lo..hi];
        if let Some(k) = block.iter().rposition(|&i| zero(block, i, true)) {
            hi -= 1;
            order[lo + k..=hi].rotate_left(1);
        } else if let Some(k) = block.iter().position(|&i| zero(block, i, false)) {
            order[lo..=lo + k].rotate_right(1);
            lo += 1;
        } else {
            break;
        }
    }
    let old = a.to_vec();
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = old[order[i] * n + order[j]];
        }
    }

    let mut d = vec![1.0_f64; n];
    let allowed = 1e-150..1e150;
    // Each step brings the sums nearer. The limit of 100 is only for safety.
    for _ in 0..100 {
        let mut changed = false;
        for i in lo..hi {
            let others = (lo..hi).filter(|&j| j != i);
            let col: f64 = others.clone().map(|j| a[j * n + i].abs()).sum();
            let row: f64 = others.map(|j| a[i * n + j].abs()).sum();
            let f = ((row / col).log2() / 2.0).round().exp2();
            if col * f + row / f < 0.95 * (col + row) && allowed.contains(&(d[i] * f)) {
                scale_index(a, n, i, f);
                d[i] *= f;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let block = (lo..hi).flat_map(|i| (lo..hi).map(move |j| i * n + j));
    let block_max = block.fold(0.0_f64, |m, k| m.max(a[k].abs()));
    let largest = (0..n).fold(block_max, |m, i| m.max(a[i * n + i].abs()));

    // Make each entry above the diagonal, outside the block, at most `largest`.
    // The rows of the block keep their balance, so they get one common factor.
    let mut start = 0;
    while start < n && largest > 0.0 {
        let end = if start == lo {
            hi.max(lo + 1)
        } else {
            start + 1
        };
        let above = (0..start).flat_map(|i| (start..end).map(move |j| i * n + j));
        let max = above.fold(0.0_f64, |m, k| m.max(a[k].abs()));
        let f = (largest / max).log2().floor().exp2();
        if max > largest && (start..end).all(|i| allowed.contains(&(d[i] * f))) {
            for (i, d) in d.iter_mut().enumerate().take(end).skip(start) {
                scale_index(a, n, i, f);
                *d *= f;
            }
        }
        start = end;
    }
    (order, d, f64::EPSILON * block_max)
}

/// Multiplies the column `i` of the n x n matrix `a` by `f` and divides the row `i` by it.
fn scale_index(a: &mut [f64], n: usize, i: usize, f: f64) {
    for j in (0..n).filter(|&j| j != i) {
        a[j * n + i] *= f;
        a[i * n + j] /= f;
    }
}

/// The rounding error in each row and column of the matrix of `eig`. It starts
/// at 0, and each step raises it for the rows that the step mixes. So a small
/// block next to a large entry keeps a small error, and a test for a complex
/// pair in that block stays exact (#1708). The error is never above `cap`, the
/// rounding error of the largest entry of the matrix.
struct Noise {
    rows: Vec<f64>,
    cap: f64,
}

impl Noise {
    fn new(n: usize, cap: f64) -> Self {
        Noise {
            rows: vec![0.0; n],
            cap,
        }
    }

    /// The error of the row `i`.
    fn at(&self, i: usize) -> f64 {
        self.rows[i]
    }

    /// Raises the error of each row in `rows` to `error`.
    fn raise(&mut self, rows: impl IntoIterator<Item = usize>, error: f64) {
        let error = error.min(self.cap);
        for i in rows {
            self.rows[i] = self.rows[i].max(error);
        }
    }
}

/// Reduces the n x n row-major matrix `a` to upper Hessenberg form with
/// Householder reflections. A reflection is a similarity transform, so the
/// eigenvalues do not change. Each reflection raises `noise` of the rows it mixes.
fn hessenberg(a: &mut [f64], n: usize, noise: &mut Noise) -> Vec<f64> {
    let mut q = vec![0.0; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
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
        // The reflection mixes the rows and the columns where `v` is not 0. Their
        // entries from `k` on get an error of the size of the largest one.
        let mut size = 0.0_f64;
        for i in k..n {
            for (j, x) in a[i * n..(i + 1) * n].iter().enumerate().skip(k) {
                if v[i] != 0.0 || v[j] != 0.0 {
                    size = size.max(x.abs());
                }
            }
        }
        noise.raise((k + 1..n).filter(|&i| v[i] != 0.0), f64::EPSILON * size);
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
        for m in [&mut *a, &mut q] {
            for row in m.chunks_exact_mut(n) {
                let s: f64 = (k + 1..n).map(|j| row[j] * v[j]).sum();
                let f = 2.0 * s / vv;
                for (j, vj) in v.iter().enumerate().skip(k + 1) {
                    row[j] -= f * vj;
                }
            }
        }
        for i in k + 2..n {
            a[i * n + k] = 0.0;
        }
    }
    q
}

/// True when the sub-diagonal entry `a[i][i-1]` (i >= 1) of the n x n row-major
/// matrix `a` is small next to its two neighbours on the diagonal.
fn small_sub(a: &[f64], n: usize, i: usize) -> bool {
    let sub = a[i * n + i - 1].abs();
    sub <= f64::EPSILON * (a[i * n + i].abs() + a[(i - 1) * n + i - 1].abs())
}

/// True when the sub-diagonal entry `a[i][i-1]` (i >= 1) of the n x n row-major
/// matrix `a` is negligible: small next to its neighbours, or not above the
/// rounding error `noise` of its row or of the row before.
fn negligible_sub(a: &[f64], n: usize, i: usize, noise: &Noise) -> bool {
    a[i * n + i - 1].abs() <= noise.at(i).max(noise.at(i - 1)) || small_sub(a, n, i)
}

/// Reduces the n x n row-major upper Hessenberg matrix `a` to upper triangular
/// form by shifted QR iteration, and multiplies `q` by each step. The diagonal
/// then holds the eigenvalues. The matrix is split at negligible sub-diagonal
/// entries, and each unreduced block is iterated until it is 1x1 or 2x2. A 2x2
/// block with two real roots is rotated to triangular form, and a complex 2x2
/// block is an error. A block that is complex only by the rounding error gives
/// two equal roots. A matrix of low rank has many such blocks near 0. Each step
/// raises `noise` of the rows of its block. It is an error when `max_iter` steps
/// are not enough for one block.
fn triangular_schur(
    a: &mut [f64],
    q: &mut [f64],
    n: usize,
    noise: &mut Noise,
    max_iter: usize,
) -> Result<()> {
    let mut hi = n - 1;
    let mut iter = 0;
    loop {
        // The unreduced block [lo..=hi]: the entry above its first row is negligible
        let mut lo = hi;
        while lo > 0 && !negligible_sub(a, n, lo, noise) {
            lo -= 1;
        }
        if lo > 0 {
            // An entry that is only below the noise couples the two blocks by
            // that noise, so both blocks get it. A small block keeps its own
            // noise when the entry is small next to its neighbours (#1708).
            if !small_sub(a, n, lo) {
                let shared = noise.at(lo).max(noise.at(lo - 1));
                noise.raise([lo - 1, lo], shared);
            }
            a[lo * n + lo - 1] = 0.0;
        }
        if lo + 1 == hi {
            let (p, u, r, s) = (
                a[lo * n + lo],
                a[lo * n + hi],
                a[hi * n + lo],
                a[hi * n + hi],
            );
            let half = (p - s) / 2.0;
            let disc = half.powi(2) + u * r;
            // A change of `r` or `u` by `-disc / max(|u|, |r|)` makes the roots real.
            // The steps can change them by the noise of the two rows. A change of
            // each entry by its own rounding error changes `disc` by the second term.
            let error = noise.at(lo).max(noise.at(hi)) * u.abs().max(r.abs())
                + f64::EPSILON * (half.abs() * (p.abs() + s.abs()) + 2.0 * (u * r).abs());
            if disc < -(n as f64 * error) {
                return Err(ArrayError::InvalidOperation(
                    "matrix has complex eigenvalues".into(),
                ));
            }
            // `(half + distance, r)` is a vector of the root that is farther from `s`.
            let distance = disc.max(0.0).sqrt().copysign(half);
            rotate_pair(a, q, n, lo, (half + distance, r));
            a[hi * n + lo] = 0.0;
            a[lo * n + lo] = s + half + distance;
            a[hi * n + hi] = s + half - distance;
        } else if lo < hi {
            if iter == max_iter {
                return Err(ArrayError::InvalidOperation("eig did not converge".into()));
            }
            iter += 1;
            if iter == 1 {
                // The steps on the block keep its Frobenius norm, so the norm is
                // larger than each entry of the block until it is triangular.
                let size = (lo..=hi)
                    .flat_map(|i| &a[i * n + lo..=i * n + hi])
                    .map(|x| x * x)
                    .sum::<f64>()
                    .sqrt();
                noise.raise(lo..=hi, f64::EPSILON * size);
            }
            qr_step(a, q, n, lo, hi, iter);
            continue;
        }
        if lo == 0 {
            return Ok(());
        }
        hi = lo - 1;
        iter = 0;
    }
}

/// Applies the rotation that turns the vector `(x, y)` to `(1, 0)` to the rows and
/// the columns `k` and `k + 1` of the n x n matrix `a`, and to the columns of `q`.
fn rotate_pair(a: &mut [f64], q: &mut [f64], n: usize, k: usize, (x, y): (f64, f64)) {
    let (c, s) = unit_rotation(x, y);
    rotate_rows(a, n, k, k, (c, s));
    for m in [a, q] {
        m.chunks_exact_mut(n)
            .for_each(|row| rotate_row_entries(row, k, (c, s)));
    }
}

/// The cosine and the sine of the rotation that turns `(x, y)` to `(norm, 0)`.
/// `y` is an entry that is not negligible, so it is not 0.
fn unit_rotation(x: f64, y: f64) -> (f64, f64) {
    let norm = x.hypot(y);
    (x / norm, y / norm)
}

/// Rotates the rows `k` and `k + 1` of the n x n matrix `a` from the column `first` on.
fn rotate_rows(a: &mut [f64], n: usize, k: usize, first: usize, (c, s): (f64, f64)) {
    let (up, down) = a[k * n..(k + 2) * n].split_at_mut(n);
    for (u, w) in up[first..].iter_mut().zip(&mut down[first..]) {
        (*u, *w) = (c * *u + s * *w, c * *w - s * *u);
    }
}

/// Rotates the entries `k` and `k + 1` of one row.
fn rotate_row_entries(row: &mut [f64], k: usize, (c, s): (f64, f64)) {
    let (u, w) = (row[k], row[k + 1]);
    row[k] = c * u + s * w;
    row[k + 1] = c * w - s * u;
}

/// Eigenvector of the n x n upper triangular matrix `t` for its diagonal entry `k`,
/// by back substitution. Returns the first `k + 1` entries; the others are 0.
///
/// For a repeated eigenvalue a pivot is 0 or only `noise`, the rounding error of
/// its row or of the row `k`. A pivot of that size takes the place of it. So a
/// defective matrix gives a vector near the one that it has, and any other matrix
/// gives independent vectors.
fn triangular_eigenvector(t: &[f64], n: usize, k: usize, noise: &Noise) -> Vec<f64> {
    let lambda = t[k * n + k];
    let largest = t.iter().fold(f64::MIN_POSITIVE, |m, x| m.max(x.abs()));
    let mut v = vec![0.0; k + 1];
    v[k] = 1.0;
    for i in (0..k).rev() {
        let row = &t[i * n..][..=k];
        let sum: f64 = row[i + 1..]
            .iter()
            .zip(&v[i + 1..])
            .map(|(a, b)| a * b)
            .sum();
        let local = f64::EPSILON * row[i].abs().max(lambda.abs());
        let small = match local.max(n as f64 * noise.at(i).max(noise.at(k))) {
            0.0 => f64::EPSILON * largest,
            x => x,
        };
        let pivot = row[i] - lambda;
        v[i] = -sum / if pivot.abs() < small { small } else { pivot };
        if v[i].abs() > 1e100 {
            let f = 1.0 / v[i].abs();
            v[i..].iter_mut().for_each(|x| *x *= f);
        }
    }
    v
}

/// One shifted QR step on the unreduced block [lo..=hi] of the Hessenberg matrix
/// `a`, written back in place, with the product in `q`. The shift is the Wilkinson shift of the bottom 2x2
/// of the block, or its corner entry when that 2x2 is complex. Every tenth step
/// of a block uses an exceptional shift, so a stall ends.
fn qr_step(a: &mut [f64], q: &mut [f64], n: usize, lo: usize, hi: usize, iter: usize) {
    let (p, u, r, s) = (
        a[(hi - 1) * n + hi - 1],
        a[(hi - 1) * n + hi],
        a[hi * n + hi - 1],
        a[hi * n + hi],
    );
    let shift = if iter.is_multiple_of(10) {
        s + r.abs()
    } else if ((p - s) / 2.0).powi(2) + u * r < 0.0 {
        s
    } else {
        wilkinson_shift(p, u, r, s)
    };
    for i in lo..=hi {
        a[i * n + i] -= shift;
    }
    // One rotation for each entry below the diagonal gives the triangle `r`.
    let mut rotations = Vec::with_capacity(hi - lo);
    for k in lo..hi {
        let turn = unit_rotation(a[k * n + k], a[(k + 1) * n + k]);
        rotate_rows(a, n, k, k, turn);
        rotations.push(turn);
    }
    // The next matrix is `r` times the same rotations.
    for (k, turn) in (lo..hi).zip(rotations) {
        for row in a.chunks_exact_mut(n).take(k + 2) {
            rotate_row_entries(row, k, turn);
        }
        for row in q.chunks_exact_mut(n) {
            rotate_row_entries(row, k, turn);
        }
    }
    for i in lo..=hi {
        a[i * n + i] += shift;
    }
}

/// Change the sign of `v` when its first entry that is not zero is negative.
fn first_entry_positive(v: &mut [f64]) {
    let negative = v.iter().find(|x| x.abs() > 1e-12).is_some_and(|x| *x < 0.0);
    if negative {
        for x in v.iter_mut() {
            *x = -*x;
        }
    }
}

/// True when the Jacobi sweeps of `eigh` are complete. `off` and `before` are
/// the sums of the squares off the diagonal now and one sweep before, and
/// `total` is the sum of all squares. The sums get small quickly until only the
/// rounding error is left. For a large matrix that is more than the first limit.
fn jacobi_settled(off: f64, before: f64, total: f64) -> bool {
    off == 0.0 || off < 1e-30 * total || (off < 1e-24 * total && off > 0.25 * before)
}

/// True when a Jacobi rotation for the entry `apq` changes no eigenvalue by more
/// than the rounding error. The test is relative to the two diagonal entries, so
/// a small block next to a large entry is also made diagonal (#1708). The two
/// roots do not underflow.
fn jacobi_negligible(apq: f64, app: f64, aqq: f64) -> bool {
    apq.abs() <= f64::EPSILON * app.abs().sqrt() * aqq.abs().sqrt()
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

/// Maximum number of Jacobi sweeps that `eigh` runs before it gives up.
const EIGH_MAX_SWEEPS: usize = 100;

/// Makes the n x n row-major symmetric matrix `a` diagonal with cyclic Jacobi sweeps,
/// and multiplies `v` by each rotation. It is an error when `max_sweeps` sweeps are not
/// enough.
#[allow(clippy::needless_range_loop)]
fn jacobi_sweeps(a: &mut [f64], v: &mut [f64], n: usize, max_sweeps: usize) -> Result<()> {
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
    let mut before = f64::INFINITY;
    for _ in 0..max_sweeps {
        before = off_sq(a);
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if jacobi_negligible(apq, a[p * n + p], a[q * n + q]) {
                    continue;
                }
                rotated = true;
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = if theta == 0.0 {
                    1.0
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;

                // The rotation makes `apq` 0 and moves `t * apq` between the two
                // diagonal entries. This form keeps the relative accuracy of a
                // small diagonal entry next to a large one (#1708).
                a[p * n + p] -= t * apq;
                a[q * n + q] += t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for k in (0..n).filter(|&k| k != p && k != q) {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    let (new_p, new_q) = (c * akp - s * akq, s * akp + c * akq);
                    a[k * n + p] = new_p;
                    a[k * n + q] = new_q;
                    a[p * n + k] = new_p;
                    a[q * n + k] = new_q;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if !rotated {
            converged = true;
            break;
        }
    }
    if !(converged || jacobi_settled(off_sq(a), before, total)) {
        return Err(ArrayError::InvalidOperation("eigh did not converge".into()));
    }
    Ok(())
}

/// Maximum number of Jacobi sweeps that `svd` runs before it gives up.
const SVD_MAX_SWEEPS: usize = 60;

/// Rotate the columns `p < q` of `cols`. Each column is `len` values in a row.
fn rotate_columns(cols: &mut [f64], len: usize, (p, q): (usize, usize), (c, s): (f64, f64)) {
    let (left, right) = cols.split_at_mut(q * len);
    for (x, y) in left[p * len..][..len].iter_mut().zip(&mut right[..len]) {
        (*x, *y) = (c * *x - s * *y, s * *x + c * *y);
    }
}

/// One-sided (Hestenes) Jacobi SVD for `rows >= cols`.
///
/// `data` is `rows × cols`, row-major. Returns `(u, s, v)`:
/// - `u`: thin U, `rows × cols`, row-major. A column with a zero singular
///   value is all zero; `complete_basis` fills it.
/// - `s`: the `cols` singular values, descending.
/// - `v`: `cols × cols`, row-major, orthogonal, columns in the order of `s`.
///
/// It is an error when `max_sweeps` sweeps are not enough.
fn svd_tall(
    data: &[f64],
    rows: usize,
    cols: usize,
    max_sweeps: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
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
    // One column after the other: each step below reads two whole columns.
    let mut w: Vec<f64> = Vec::with_capacity(data.len());
    for j in 0..n {
        w.extend((0..m).map(|i| data[i * n + j] / scale));
    }
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let frob2: f64 = w.iter().map(|x| x * x).sum();
    // A column with a square norm below `floor` is zero: its norm is below
    // eps^2 * ||A||_F, far below the rounding error of A. A column above it
    // takes part in the rotations, also when it is small next to the others,
    // so a small block next to a large entry keeps its values (#1708).
    let floor = f64::EPSILON.powi(4) * frob2;

    // The rounding error of the product of two columns grows with their length.
    let tol = (f64::EPSILON * (m as f64).sqrt()).max(1e-15);
    let mut converged = false;
    for _ in 0..max_sweeps {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0;
                let mut beta = 0.0;
                let mut gamma = 0.0;
                for (&wp, &wq) in w[p * m..][..m].iter().zip(&w[q * m..][..m]) {
                    alpha += wp * wp;
                    beta += wq * wq;
                    gamma += wp * wq;
                }
                // Skip a pair that is orthogonal already, and a zero column.
                if gamma == 0.0
                    || gamma.abs() <= tol * (alpha * beta).sqrt()
                    || alpha.min(beta) <= floor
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
                rotate_columns(&mut w, m, (p, q), (c, s));
                rotate_columns(&mut v, n, (p, q), (c, s));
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
                .map(|i| w[j * m + i] * w[j * m + i])
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| norms[b].total_cmp(&norms[a]));

    // A column above the floor is orthogonal to the others within `tol`, so it
    // gives a column of U. A zero column gets one from `complete_basis`.
    let mut u = vec![0.0; m * n];
    let mut v_sorted = vec![0.0; n * n];
    for (new_j, &old_j) in order.iter().enumerate() {
        let sj = norms[old_j];
        if sj * sj > floor {
            for i in 0..m {
                u[i * n + new_j] = w[old_j * m + i] / sj;
            }
        }
        for i in 0..n {
            v_sorted[i * n + new_j] = v[old_j * n + i];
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

    /// The rounding error of a large matrix stays above the first limit (#1665).
    #[test]
    fn jacobi_sweeps_end_at_the_rounding_error() {
        use super::jacobi_settled;
        assert!(jacobi_settled(0.0, f64::INFINITY, 0.0));
        assert!(jacobi_settled(1e-31, 1e-9, 1.0));
        // The sum does not get smaller, so a next sweep has no effect.
        assert!(jacobi_settled(3e-30, 4e-30, 1.0));
        // It still gets smaller, or it is too large for a rounding error.
        assert!(!jacobi_settled(3e-30, 1e-20, 1.0));
        assert!(!jacobi_settled(1e-3, 1e-3, 1.0));
    }

    /// The eigenvalues near 0 of a matrix of low rank are real. The rounding
    /// error must not make them a complex pair (#1665).
    #[test]
    fn eig_accepts_a_matrix_of_low_rank() {
        let n = 40;
        let a: Vec<f64> = (0..n * n)
            .map(|k| ((k / n) * (k % n)) as f64 + 1.0)
            .collect();
        let eig = NdArray::new(a, vec![n, n]).unwrap().eig().unwrap();
        // The sum of the two eigenvalues is the trace, 40 + the sum of i^2.
        let trace = 20_580.0;
        assert!((eig.values[n - 1] + eig.values[n - 2] - trace).abs() < 1e-7);
        assert!(eig.values[..n - 2].iter().all(|x| x.abs() < 1e-7));
        // A complex pair stays an error.
        let turn = NdArray::new(vec![0.0, -1.0, 1.0, 0.0], vec![2, 2]).unwrap();
        assert!(turn.eig().is_err());
    }

    /// The units of the rows and columns do not change the eigenvalues (#1665).
    #[test]
    fn eig_in_different_units_gives_the_same_values() {
        for unit in [1e3, 1e10, 1e17, 1e100, 1e-10, 1e-100] {
            let a = [1.0, unit, 1.0 / unit, 2.0];
            let eig = NdArray::new(a.to_vec(), vec![2, 2]).unwrap().eig().unwrap();
            let half = 1.25_f64.sqrt();
            for (k, value) in [1.5 - half, 1.5 + half].into_iter().enumerate() {
                assert!((eig.values[k] - value).abs() < 1e-12, "{unit:e}");
                // The second entry is `(value - 1) / unit` times the first one.
                let (x, y) = (eig.vectors.data()[k], eig.vectors.data()[2 + k]);
                assert!((x.hypot(y) - 1.0).abs() < 1e-12);
                assert!((y * unit - (value - 1.0) * x).abs() < 1e-9 * (y * unit).abs());
            }
            let complex = NdArray::new(vec![1.0, unit, -1.0 / unit, 1.0], vec![2, 2]).unwrap();
            assert!(complex.eig().is_err(), "{unit:e}");
        }
    }

    /// A repeated eigenvalue gives independent vectors (#1665).
    #[test]
    fn eig_of_the_identity_gives_an_orthogonal_basis() {
        let n = 30;
        let eye: Vec<f64> = (0..n * n).map(|k| f64::from(k / n == k % n)).collect();
        let eig = NdArray::new(eye.clone(), vec![n, n])
            .unwrap()
            .eig()
            .unwrap();
        assert!(eig.values.iter().all(|x| *x == 1.0));
        let gram = eig.vectors.transpose().matmul(&eig.vectors).unwrap();
        for (x, y) in gram.data().iter().zip(&eye) {
            assert!((x - y).abs() < 1e-12, "{x} {y}");
        }
    }

    /// A row or a column with only a diagonal entry holds an eigenvalue. The
    /// large entries next to it have no effect on the others (#1665).
    #[test]
    fn eig_separates_the_eigenvalues_that_stand_alone() {
        let a = vec![
            -0.5, 0.0, 0.0, 0.0, //
            4e12, 0.0, 1e3, -5e14, //
            3e8, 1e-3, 0.0, 5e11, //
            0.0, 0.0, 0.0, 1e10,
        ];
        let eig = NdArray::new(a.clone(), vec![4, 4]).unwrap().eig().unwrap();
        for (got, want) in eig.values.iter().zip([-1.0, -0.5, 1.0, 1e10]) {
            assert!((got - want).abs() < 1e-12 * want.abs(), "{got} {want}");
        }
        for k in 0..4 {
            let v: Vec<f64> = (0..4).map(|i| eig.vectors.data()[i * 4 + k]).collect();
            for row in a.chunks(4).enumerate() {
                let terms: Vec<f64> = row.1.iter().zip(&v).map(|(x, y)| x * y).collect();
                let size = terms.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let error = terms.iter().sum::<f64>() - eig.values[k] * v[row.0];
                assert!(
                    error.abs() <= 1e-8 * size + 1e-300,
                    "value {k} row {}",
                    row.0
                );
            }
        }
        // Here only the first column stands alone.
        let a = vec![5.0, 1e9, 1e9, 0.0, 2.0, 1.0, 0.0, 1.0, 2.0];
        let eig = NdArray::new(a, vec![3, 3]).unwrap().eig().unwrap();
        for (got, want) in eig.values.iter().zip([1.0, 3.0, 5.0]) {
            assert!((got - want).abs() < 1e-12, "{got} {want}");
        }
        // The vectors are (0, 1, -1), (-1e9, 1, 1) and (1, 0, 0).
        let v = eig.vectors.data();
        assert!((v[3] - 0.5_f64.sqrt()).abs() < 1e-12 && (v[3] + v[6]).abs() < 1e-12);
        assert!((v[4] / v[1] + 1e-9).abs() < 1e-20 && (v[7] / v[1] + 1e-9).abs() < 1e-20);
        assert_eq!([v[2], v[5], v[8]], [1.0, 0.0, 0.0]);
        // Next to a large value, a complex pair stays an error.
        let turn = vec![1e20, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0];
        assert!(NdArray::new(turn, vec![3, 3]).unwrap().eig().is_err());
    }

    /// `eig` takes each vector from the Hessenberg form back to the matrix (#1665).
    #[test]
    fn eig_vectors_of_a_dense_matrix_belong_to_it() {
        let n = 30;
        // D^-1 S D has real eigenvalues, because S is symmetric.
        let a: Vec<f64> = (0..n * n)
            .map(|k| {
                let (i, j) = ((k / n) as f64, (k % n) as f64);
                (i * j + i + j).sin() * (1.0 + j) / (1.0 + i)
            })
            .collect();
        let eig = NdArray::new(a.clone(), vec![n, n]).unwrap().eig().unwrap();
        let v = eig.vectors.data();
        for (k, value) in eig.values.iter().enumerate() {
            let first = (0..n).map(|i| v[i * n + k]).find(|x| x.abs() > 1e-12);
            assert!(first.unwrap() > 0.0);
            for i in 0..n {
                let av: f64 = (0..n).map(|j| a[i * n + j] * v[j * n + k]).sum();
                assert!((av - value * v[i * n + k]).abs() < 1e-7, "value {k}");
            }
        }
    }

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

    /// Each decomposition gives an error, not a wrong result, when its limit is too low.
    /// The same input has a result with the limit of the public function.
    #[test]
    fn a_decomposition_that_does_not_converge_is_an_error() {
        let error = |name: &str| {
            let text = format!("{name} did not converge");
            Err(ArrayError::InvalidOperation(text))
        };
        let identity = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let matrix = vec![4.0, 1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 5.0];

        let sweeps = |limit| jacobi_sweeps(&mut matrix.clone(), &mut identity.clone(), 3, limit);
        assert_eq!(sweeps(0), error("eigh"));
        assert_eq!(sweeps(1), error("eigh"));
        assert_eq!(sweeps(EIGH_MAX_SWEEPS), Ok(()));

        let schur = |limit| {
            let mut t = matrix.clone();
            let mut noise = Noise::new(3, 0.0);
            let mut q = hessenberg(&mut t, 3, &mut noise);
            triangular_schur(&mut t, &mut q, 3, &mut noise, limit)
        };
        assert_eq!(schur(0), error("eig"));
        assert_eq!(schur(1), error("eig"));
        assert_eq!(schur(150), Ok(()));

        let svd = |limit| svd_tall(&matrix, 3, 3, limit).map(|_| ());
        assert_eq!(svd(0), error("svd"));
        assert_eq!(svd(1), error("svd"));
        assert_eq!(svd(SVD_MAX_SWEEPS), Ok(()));
    }

    /// Equal diagonal entries need a turn of 45 degrees, and an entry that is 0 needs none.
    #[test]
    fn the_sweeps_accept_equal_diagonal_entries_and_zeros() {
        let close = |got: &[f64], want: &[f64]| {
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-14, "{got:?} {want:?}");
            }
        };
        // The blocks [2 1; 1 2] and [7].
        let a = [2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 7.0];
        let mut t = a;
        let mut v = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        jacobi_sweeps(&mut t, &mut v, 3, EIGH_MAX_SWEEPS).unwrap();
        let mut values = [t[0], t[4], t[8]];
        values.sort_by(f64::total_cmp);
        close(&values, &[1.0, 3.0, 7.0]);

        close(
            &svd_tall(&a, 3, 3, SVD_MAX_SWEEPS).unwrap().1,
            &[7.0, 3.0, 1.0],
        );
        close(
            &svd_tall(&[0.0; 4], 2, 2, SVD_MAX_SWEEPS).unwrap().1,
            &[0.0, 0.0],
        );
    }

    /// A basis of R^1 cannot have two vectors.
    #[test]
    fn complete_basis_refuses_more_vectors_than_dimensions() {
        assert_eq!(
            complete_basis(vec![vec![1.0], vec![1.0]], 1),
            Err(svd_basis_incomplete())
        );
        assert_eq!(complete_basis(vec![vec![0.0]], 1), Ok(vec![vec![1.0]]));
    }

    #[test]
    fn svd_basis_incomplete_names_the_cause() {
        assert_eq!(
            svd_basis_incomplete(),
            ArrayError::InvalidOperation("svd basis is incomplete".into())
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

    /// Largest `|(A v)_i - lambda v_i|` over the rows of the n x n matrix `a`.
    fn residual(a: &[f64], n: usize, lambda: f64, v: &[f64]) -> f64 {
        let row = |i: usize| a[i * n..][..n].iter().zip(v).map(|(x, y)| x * y);
        (0..n).fold(0.0, |m, i| {
            m.max((row(i).sum::<f64>() - lambda * v[i]).abs())
        })
    }

    /// A large eigenvalue has no effect on the vectors of the small ones (#1665).
    #[test]
    fn eig_vectors_of_small_eigenvalues_stay_exact_next_to_a_large_one() {
        // The columns (1, 1, 1), (1, 2, 0) and (0, 1, 3) with the values 1e10, 1 and 2.
        let p = NdArray::new(
            vec![1.0, 1.0, 0.0, 1.0, 2.0, 1.0, 1.0, 0.0, 3.0],
            vec![3, 3],
        )
        .unwrap();
        let mut d = NdArray::new(vec![0.0; 9], vec![3, 3]).unwrap();
        for (k, value) in [1e10, 1.0, 2.0].into_iter().enumerate() {
            d.data[k * 4] = value;
        }
        let a = p.matmul(&d).unwrap().matmul(&p.inv().unwrap()).unwrap();
        let v = a.eig().unwrap().vectors;
        for (k, want) in [[1.0, 2.0, 0.0], [0.0, 1.0, 3.0]].iter().enumerate() {
            let norm = want.iter().map(|x| x * x).sum::<f64>().sqrt();
            for (i, w) in want.iter().enumerate() {
                assert!((v.data[i * 3 + k] - w / norm).abs() < 1e-4, "{k} {i}");
            }
        }
    }

    /// Each pivot of a Jordan block is 0, so the substitution grows at each row.
    #[test]
    fn eig_of_a_long_jordan_block_stays_finite() {
        let n = 40;
        let a: Vec<f64> = (0..n * n)
            .map(|k| f64::from(k / n == k % n || k / n + 1 == k % n))
            .collect();
        let eig = NdArray::new(a, vec![n, n]).unwrap().eig().unwrap();
        for k in 0..n {
            assert_eq!(eig.values[k], 1.0);
            assert!((eig.vectors.data[k] - 1.0).abs() < 1e-12);
        }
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
