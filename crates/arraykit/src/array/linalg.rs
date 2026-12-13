//! Linear algebra operations for N-dimensional arrays.
//!
//! Implements matrix multiplication, dot product, and related operations.

use super::dtype::ArrayElement;
use super::error::{ArrayError, Result};
use super::ndarray::{try_zeros_vec, NdArray};
use super::ops::NumericOps;
use super::stats::{add_exact, exact_sum, settle, sum_of, sum_of_blocks, SUM_BLOCK};
use std::ops::{Add, Mul};

/// Trait for types that support linear algebra operations.
pub trait LinalgOps: ArrayElement + NumericOps + Add<Output = Self> + Mul<Output = Self> {}

impl LinalgOps for f32 {}
impl LinalgOps for f64 {}
impl LinalgOps for i32 {}
impl LinalgOps for i64 {}

/// The dot product of two slices of the same length.
fn dot_of<T: NumericOps>(a: &[T], b: &[T]) -> T {
    let blocks = a.chunks(SUM_BLOCK).zip(b.chunks(SUM_BLOCK));
    sum_of_blocks(blocks.map(|(a, b)| a.iter().zip(b).map(|(&x, &y)| x.elem_mul(y))))
}

impl<T: LinalgOps> NdArray<T> {
    /// Matrix multiplication for 2D arrays.
    ///
    /// The products of one cell are added in blocks of 128. The sum of a block is a plain sum.
    /// Only the additions of the block sums keep the part that they round away. So the rounding
    /// error of a cell is like that of a plain sum of at most 128 products, and it does not grow
    /// with more products, also for `f32`.
    ///
    /// A 1-D [`dot`](Self::dot) keeps the part that each addition rounds away, so the two can
    /// differ. For 1e16, then 98 ones, then -1e16, each times 1, `dot` gives 98 and `matmul`
    /// gives 0.
    ///
    /// # Example
    /// ```
    /// use arraykit::NdArray;
    /// let a = NdArray::new(vec![1, 2, 3, 4], vec![2, 2]).unwrap();
    /// let b = NdArray::new(vec![5, 6, 7, 8], vec![2, 2]).unwrap();
    /// let c = a.matmul(&b).unwrap();
    /// assert_eq!(c.data(), &[19, 22, 43, 50]);
    /// assert_eq!(c.dims(), &[2, 2]);
    /// ```
    pub fn matmul(&self, other: &NdArray<T>) -> Result<NdArray<T>> {
        if self.ndim() != 2 || other.ndim() != 2 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![self.ndim(), other.ndim()],
            });
        }

        let (m, k1) = (self.dims()[0], self.dims()[1]);
        let (k2, n) = (other.dims()[0], other.dims()[1]);

        if k1 != k2 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![m, k1],
                got: vec![k2, n],
            });
        }

        let k = k1;
        let mut result = try_zeros_vec::<T>(&[m, n])?;

        // Go over `other` row by row, so the memory access is sequential. The products of
        // one cell are added in the order of the definition. Each block is a plain sum, and the
        // sum of the blocks keeps the part that each addition rounds away (#1697).
        let is_long = k > SUM_BLOCK;
        let add_product = |out: &mut [T], i: usize, l: usize| {
            let a = self.data[i * k + l];
            for (sum, &b) in out.iter_mut().zip(&other.data[l * n..(l + 1) * n]) {
                *sum = sum.elem_add(a.elem_mul(b));
            }
        };
        let is_finite = |x: &T| x.elem_sub(*x) == T::zero();
        let mut totals = vec![(T::zero(), T::zero()); if is_long { n } else { 0 }];
        for i in 0..m {
            let out = &mut result[i * n..(i + 1) * n];
            totals.fill((T::zero(), T::zero()));
            for l in 0..k {
                add_product(out, i, l);
                if is_long && (l + 1) % SUM_BLOCK == 0 {
                    for (sum, total) in out.iter_mut().zip(&mut totals) {
                        let block = std::mem::replace(sum, T::zero());
                        *total = settle(add_exact(*total, block));
                    }
                }
            }
            for (sum, total) in out.iter_mut().zip(&totals) {
                *sum = exact_sum(add_exact(*total, *sum));
            }
            // The sum of a block can be infinite when the sum of the cell is not. Such a cell is
            // one plain sum (#1699).
            if is_long && !out.iter().all(is_finite) {
                let mut plain = vec![T::zero(); n];
                for l in 0..k {
                    add_product(&mut plain, i, l);
                }
                for (sum, plain) in out.iter_mut().zip(plain) {
                    if !is_finite(sum) {
                        *sum = plain;
                    }
                }
            }
        }

        NdArray::new(result, vec![m, n])
    }

    /// Dot product for 1D arrays, matrix multiplication for 2D.
    ///
    /// For two 1-D arrays, and for a matrix times a vector, the sum keeps the part that each
    /// addition rounds away, so the rounding error does not grow with the number of products.
    /// Two matrices go to [`matmul`](Self::matmul), which adds less exactly.
    pub fn dot(&self, other: &NdArray<T>) -> Result<NdArray<T>> {
        match (self.ndim(), other.ndim()) {
            (1, 1) => {
                // Vector dot product -> scalar (returned as 0D-like 1-element array)
                if self.size() != other.size() {
                    return Err(ArrayError::ShapeMismatch {
                        expected: self.dims().to_vec(),
                        got: other.dims().to_vec(),
                    });
                }
                NdArray::new(vec![dot_of(&self.data, &other.data)], vec![1])
            }
            (2, 2) => self.matmul(other),
            (2, 1) => {
                // Matrix-vector: (m, k) @ (k,) -> (m,)
                let (m, k) = (self.dims()[0], self.dims()[1]);
                if k != other.size() {
                    return Err(ArrayError::ShapeMismatch {
                        expected: vec![k],
                        got: other.dims().to_vec(),
                    });
                }
                let mut result = try_zeros_vec::<T>(&[m])?;
                for (i, out) in result.iter_mut().enumerate() {
                    *out = dot_of(&self.data[i * k..(i + 1) * k], &other.data);
                }
                NdArray::new(result, vec![m])
            }
            _ => Err(ArrayError::ShapeMismatch {
                expected: vec![1, 2],
                got: vec![self.ndim(), other.ndim()],
            }),
        }
    }

    /// Outer product of two 1D arrays.
    ///
    /// For vectors a and b, returns matrix where `out[i,j] = a[i] * b[j]`.
    pub fn outer(&self, other: &NdArray<T>) -> Result<NdArray<T>> {
        if self.ndim() != 1 || other.ndim() != 1 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![1],
                got: vec![self.ndim(), other.ndim()],
            });
        }

        let m = self.size();
        let n = other.size();
        let mut result = try_zeros_vec::<T>(&[m, n])?;

        for i in 0..m {
            for j in 0..n {
                result[i * n + j] = self.data[i].elem_mul(other.data[j]);
            }
        }

        NdArray::new(result, vec![m, n])
    }

    /// Inner product of two arrays.
    ///
    /// For 1D arrays, this is equivalent to dot product.
    pub fn inner(&self, other: &NdArray<T>) -> Result<NdArray<T>> {
        if self.ndim() == 1 && other.ndim() == 1 {
            self.dot(other)
        } else {
            // For higher dimensions, contract over last axis of self and other
            Err(ArrayError::ShapeMismatch {
                expected: vec![1],
                got: vec![self.ndim(), other.ndim()],
            })
        }
    }

    /// Trace of a matrix (sum of diagonal elements).
    pub fn trace(&self) -> Result<T> {
        if self.ndim() != 2 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![self.ndim()],
            });
        }

        let (m, n) = (self.dims()[0], self.dims()[1]);
        let min_dim = m.min(n);
        let diagonal: Vec<T> = (0..min_dim).map(|i| self.data[i * n + i]).collect();
        Ok(sum_of(&diagonal, |x| x))
    }
}

// Advanced linear algebra for f64
impl NdArray<f64> {
    /// Pivot thresholds for singularity: `eps * n * max |a_ik|` for column `k`.
    ///
    /// Each column has its own scale, so a badly scaled non-singular matrix
    /// such as `diag(1, 1e-17)` is not singular. A pivot that rounding left
    /// near zero in a column of normal size is singular.
    fn singular_tols(&self) -> Vec<f64> {
        let n = self.dims()[0];
        (0..n)
            .map(|k| {
                let col_max = (0..n).fold(0.0_f64, |a, i| a.max(self.data[i * n + k].abs()));
                f64::EPSILON * n as f64 * col_max
            })
            .collect()
    }

    /// Matrix determinant (for square matrices).
    ///
    /// For a size of 3 or more, the result is the product of the LU pivots, so
    /// a badly scaled non-singular matrix gives its small determinant, not 0.0.
    /// The result is 0.0 only when a pivot is exactly zero. A matrix that is
    /// singular up to rounding gives a value near zero.
    pub fn det(&self) -> Result<f64> {
        if self.ndim() != 2 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![self.ndim()],
            });
        }

        let (m, n) = (self.dims()[0], self.dims()[1]);
        if m != n {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![m, m],
                got: vec![m, n],
            });
        }

        if n == 1 {
            return Ok(self.data[0]);
        }

        if n == 2 {
            let [a, b, c, d] = [self.data[0], self.data[1], self.data[2], self.data[3]];
            // `mul_add` keeps the rounding error of each product, so two close
            // products do not cancel to noise (#1708).
            let bc = b * c;
            let det = a.mul_add(d, -bc) + (-b).mul_add(c, bc);
            // A product of finite values can overflow. Then the LU form gives
            // the result, as for larger matrices.
            if det.is_finite() || !self.data.iter().all(|x| x.is_finite()) {
                return Ok(det);
            }
        }

        // LU decomposition for larger matrices. Only an exactly zero pivot gives
        // zero: a tolerance relative to the largest entry would turn a badly
        // scaled non-singular matrix into 0.0.
        // A singular matrix has determinant 0.0. The decomposition fails only
        // for a singular matrix.
        let Ok((lu, _piv, sign)) = self.lu_decompose_with_tol(&vec![0.0; n]) else {
            return Ok(0.0);
        };
        let pivots: Vec<f64> = (0..n).map(|i| lu.data[i * n + i]).collect();
        Ok(sign as f64 * product(pivots))
    }

    /// LU decomposition with partial pivoting.
    /// Returns (LU matrix, pivot indices, sign of permutation).
    /// Returns an error when a pivot is not larger than its column threshold
    /// from `singular_tols`.
    fn lu_decompose(&self) -> Result<(NdArray<f64>, Vec<usize>, i32)> {
        self.lu_decompose_with_tol(&self.singular_tols())
    }

    /// LU decomposition that returns an error when the pivot of column `k` is
    /// not larger than `tols[k]`. With zero thresholds, only an exactly zero
    /// pivot is an error.
    fn lu_decompose_with_tol(&self, tols: &[f64]) -> Result<(NdArray<f64>, Vec<usize>, i32)> {
        let n = self.dims()[0];
        let mut lu = self.data.clone();
        let mut piv: Vec<usize> = (0..n).collect();
        let mut sign = 1i32;

        for k in 0..n {
            // Find pivot
            let mut max_val = lu[k * n + k].abs();
            let mut max_idx = k;
            for i in k + 1..n {
                let val = lu[i * n + k].abs();
                if val > max_val {
                    max_val = val;
                    max_idx = i;
                }
            }

            // Swap rows if needed
            if max_idx != k {
                for j in 0..n {
                    lu.swap(k * n + j, max_idx * n + j);
                }
                piv.swap(k, max_idx);
                sign = -sign;
            }

            if lu[k * n + k].abs() <= tols[k] {
                return Err(ArrayError::InvalidOperation("matrix is singular".into()));
            }

            // Eliminate
            for i in k + 1..n {
                lu[i * n + k] /= lu[k * n + k];
                for j in k + 1..n {
                    lu[i * n + j] -= lu[i * n + k] * lu[k * n + j];
                }
            }
        }

        Ok((NdArray::new(lu, vec![n, n])?, piv, sign))
    }

    /// Matrix inverse.
    pub fn inv(&self) -> Result<NdArray<f64>> {
        if self.ndim() != 2 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![self.ndim()],
            });
        }

        let (m, n) = (self.dims()[0], self.dims()[1]);
        if m != n {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![m, m],
                got: vec![m, n],
            });
        }

        // Create augmented matrix [A | I]
        let mut aug = vec![0.0; n * 2 * n];
        for i in 0..n {
            for j in 0..n {
                aug[i * 2 * n + j] = self.data[i * n + j];
            }
            aug[i * 2 * n + n + i] = 1.0;
        }

        let tols = self.singular_tols();

        // Gaussian elimination with partial pivoting
        for k in 0..n {
            // Find pivot
            let mut max_idx = k;
            let mut max_val = aug[k * 2 * n + k].abs();
            for i in k + 1..n {
                let val = aug[i * 2 * n + k].abs();
                if val > max_val {
                    max_val = val;
                    max_idx = i;
                }
            }

            if max_val <= tols[k] {
                return Err(ArrayError::InvalidOperation("matrix is singular".into()));
            }

            // Swap rows
            if max_idx != k {
                for j in 0..2 * n {
                    aug.swap(k * 2 * n + j, max_idx * 2 * n + j);
                }
            }

            // Scale pivot row
            let pivot = aug[k * 2 * n + k];
            for j in 0..2 * n {
                aug[k * 2 * n + j] /= pivot;
            }

            // Eliminate column
            for i in 0..n {
                if i != k {
                    let factor = aug[i * 2 * n + k];
                    for j in 0..2 * n {
                        aug[i * 2 * n + j] -= factor * aug[k * 2 * n + j];
                    }
                }
            }
        }

        // Extract inverse
        let mut result = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                result[i * n + j] = aug[i * 2 * n + n + j];
            }
        }

        NdArray::new(result, vec![n, n])
    }

    /// Solve `A x = b` by LU decomposition with partial pivoting.
    /// `b` is 1-D (length n) or 2-D (n x k).
    pub fn solve(&self, b: &NdArray<f64>) -> Result<NdArray<f64>> {
        if self.ndim() != 2 || (b.ndim() != 1 && b.ndim() != 2) {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2, 1],
                got: vec![self.ndim(), b.ndim()],
            });
        }

        let n = self.dims()[0];
        if self.dims()[1] != n {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![n, n],
                got: self.dims().to_vec(),
            });
        }
        if b.dims()[0] != n {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![n],
                got: vec![b.dims()[0]],
            });
        }

        let ncols = if b.ndim() == 2 { b.dims()[1] } else { 1 };
        let (lu, piv, _sign) = self.lu_decompose()?;
        let mut out = vec![0.0; n * ncols];

        for c in 0..ncols {
            // Apply the row permutation: y[i] = b[piv[i], c].
            let mut y: Vec<f64> = (0..n).map(|i| b.data[piv[i] * ncols + c]).collect();

            // Forward substitution (L has a unit diagonal).
            for i in 0..n {
                for j in 0..i {
                    y[i] -= lu.data[i * n + j] * y[j];
                }
            }

            // Back substitution.
            for i in (0..n).rev() {
                for j in i + 1..n {
                    y[i] -= lu.data[i * n + j] * y[j];
                }
                y[i] /= lu.data[i * n + i];
            }

            for (i, &yi) in y.iter().enumerate() {
                out[i * ncols + c] = yi;
            }
        }

        let shape = if b.ndim() == 2 {
            vec![n, ncols]
        } else {
            vec![n]
        };
        NdArray::new(out, shape)
    }

    /// Compute the vector norm of all elements, for an array of any number of dimensions.
    ///
    /// `None` is order 2. For a 2-D array that is the Frobenius norm, as in NumPy. Each other
    /// order is not the matrix norm that `numpy.linalg.norm` gives for a 2-D array.
    pub fn norm(&self, ord: Option<f64>) -> f64 {
        let ord = ord.unwrap_or(2.0);

        if ord == f64::INFINITY {
            self.data.iter().fold(0.0_f64, |a, &b| {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else {
                    a.max(b.abs())
                }
            })
        } else if ord == f64::NEG_INFINITY {
            self.data.iter().fold(f64::INFINITY, |a, &b| {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else {
                    a.min(b.abs())
                }
            })
        } else if ord == 0.0 {
            // Number of non-zero entries, as `numpy.linalg.norm(x, 0)` (issue #520).
            self.data.iter().filter(|&&x| x != 0.0).count() as f64
        } else if ord == 1.0 {
            self.data.iter().map(|&x| x.abs()).sum()
        } else if ord == 2.0 {
            self.data.iter().map(|&x| x * x).sum::<f64>().sqrt()
        } else {
            self.data
                .iter()
                .map(|&x| x.abs().powf(ord))
                .sum::<f64>()
                .powf(1.0 / ord)
        }
    }
}
/// Product of `factors`, none of which is 0. When a partial product is out of the
/// range of `f64`, the factors are taken in an order that keeps it near 1. So the
/// result is infinite or 0 only when the whole product is out of the range.
fn product(mut factors: Vec<f64>) -> f64 {
    let mut result = 1.0_f64;
    if factors.iter().all(|x| {
        result *= x;
        result.is_normal()
    }) {
        return result;
    }
    factors.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let mut rest = factors.as_slice();
    result = 1.0;
    while let [first, .., last] = rest {
        if result.abs() < 1.0 {
            result *= last;
            rest = &rest[..rest.len() - 1];
        } else {
            result *= first;
            rest = &rest[1..];
        }
    }
    rest.iter().fold(result, |p, x| p * x)
}
