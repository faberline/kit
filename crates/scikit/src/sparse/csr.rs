//! Compressed Sparse Row (CSR) matrix format.

use super::csc::CscMatrix;
use super::error::{check_compressed, dense_len, zeroed_indptr, Minor, SparseError};

/// A sparse matrix in Compressed Sparse Row (CSR) format.
///
/// Stores nonzero values row by row. Efficient for row slicing
/// and matrix-vector multiplication.
///
/// The fields are private, so the checks of [`new`](CsrMatrix::new) always hold.
/// Read them with the accessors.
///
/// ```compile_fail
/// use scikit::sparse::CsrMatrix;
///
/// let mut m = CsrMatrix::eye(2);
/// m.indices[0] = 3;
/// ```
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    /// Number of rows.
    pub(super) nrows: usize,
    /// Number of columns.
    pub(super) ncols: usize,
    /// Row pointers: `indptr[i]..indptr[i+1]` gives the range of
    /// nonzero entries in row `i`. Length = nrows + 1.
    pub(super) indptr: Vec<usize>,
    /// Column indices of nonzero entries. Length = nnz.
    pub(super) indices: Vec<usize>,
    /// Values of nonzero entries. Length = nnz.
    pub(super) data: Vec<f64>,
}

impl CsrMatrix {
    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// The shape as `(nrows, ncols)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// The pointer array. Its length is the number of rows plus 1.
    pub fn indptr(&self) -> &[usize] {
        &self.indptr
    }

    /// The column indices of the stored entries.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    /// The values of the stored entries.
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// Split the matrix into `(nrows, ncols, indptr, indices, data)`.
    ///
    /// Pass the parts to [`new`](Self::new) to build the matrix again.
    pub fn into_parts(self) -> (usize, usize, Vec<usize>, Vec<usize>, Vec<f64>) {
        (self.nrows, self.ncols, self.indptr, self.indices, self.data)
    }

    /// Create a CSR matrix from raw components.
    ///
    /// # Errors
    ///
    /// Returns [`SparseError::LengthMismatch`] if `indptr` does not have
    /// `nrows + 1` entries or `indices` and `data` differ in length,
    /// [`SparseError::InvalidIndptr`] if `indptr` does not start at 0,
    /// decreases or does not end at `indices.len()`, and
    /// [`SparseError::ColumnOutOfRange`] if a column index is not less than
    /// `ncols`.
    ///
    /// # Examples
    ///
    /// ```
    /// use scikit::sparse::{CsrMatrix, SparseError};
    ///
    /// let m = CsrMatrix::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![1.0, 2.0]).unwrap();
    /// assert_eq!(m.to_dense(), vec![1.0, 0.0, 0.0, 2.0]);
    ///
    /// let err = CsrMatrix::new(2, 2, vec![0, 1, 2], vec![0, 2], vec![1.0, 2.0]).unwrap_err();
    /// assert_eq!(err, SparseError::ColumnOutOfRange { index: 2, ncols: 2 });
    /// ```
    pub fn new(
        nrows: usize,
        ncols: usize,
        indptr: Vec<usize>,
        indices: Vec<usize>,
        data: Vec<f64>,
    ) -> Result<Self, SparseError> {
        check_compressed(nrows, ncols, Minor::Columns, &indptr, &indices, &data)?;
        Ok(Self {
            nrows,
            ncols,
            indptr,
            indices,
            data,
        })
    }

    /// Create a CSR matrix from dense row-major data.
    ///
    /// # Panics
    ///
    /// Panics if `dense.len()` is not `nrows * ncols`, if `nrows * ncols`
    /// overflows `usize`, or if the index pointer array of
    /// `nrows + 1` entries cannot be allocated.
    ///
    /// # Examples
    ///
    /// ```
    /// use scikit::sparse::CsrMatrix;
    ///
    /// let m = CsrMatrix::from_dense(&[1.0, 0.0, 0.0, 2.0], 2, 2);
    /// assert_eq!(m.nnz(), 2);
    /// assert_eq!(m.get(1, 1), 2.0);
    /// assert_eq!(m.dot(&[1.0, 1.0]), vec![1.0, 2.0]);
    /// ```
    pub fn from_dense(dense: &[f64], nrows: usize, ncols: usize) -> Self {
        assert_eq!(
            dense.len(),
            dense_len(nrows, ncols),
            "dense data size mismatch"
        );
        let mut indptr = zeroed_indptr(nrows).expect("indptr is too large");
        indptr.clear();
        indptr.push(0);
        let mut indices = Vec::new();
        let mut data = Vec::new();

        for i in 0..nrows {
            for j in 0..ncols {
                let val = dense[i * ncols + j];
                if val != 0.0 {
                    indices.push(j);
                    data.push(val);
                }
            }
            indptr.push(data.len());
        }

        Self {
            nrows,
            ncols,
            indptr,
            indices,
            data,
        }
    }

    /// Create a CSR matrix from coordinate (COO) triplets.
    ///
    /// The values of a duplicate `(row, col)` are summed, as in SciPy. An
    /// entry whose value is exactly `0.0` is not stored; NaN is stored.
    ///
    /// # Errors
    ///
    /// Returns [`SparseError::LengthMismatch`] if `rows`, `cols` and
    /// `values` differ in length, [`SparseError::RowOutOfRange`] if a row
    /// index is not less than `nrows`, and [`SparseError::ColumnOutOfRange`]
    /// if a column index is not less than `ncols`. It returns
    /// [`SparseError::LengthMismatch`] if the index pointer array of
    /// `nrows + 1` entries is too large to allocate.
    pub fn from_coo(
        nrows: usize,
        ncols: usize,
        rows: &[usize],
        cols: &[usize],
        values: &[f64],
    ) -> Result<Self, SparseError> {
        if rows.len() != cols.len() || rows.len() != values.len() {
            return Err(SparseError::LengthMismatch(format!(
                "rows has {} entries, cols has {} and values has {}",
                rows.len(),
                cols.len(),
                values.len()
            )));
        }
        if let Some(&index) = rows.iter().find(|&&r| r >= nrows) {
            return Err(SparseError::RowOutOfRange { index, nrows });
        }
        if let Some(&index) = cols.iter().find(|&&c| c >= ncols) {
            return Err(SparseError::ColumnOutOfRange { index, ncols });
        }

        // Sort by row then column
        let mut entries: Vec<(usize, usize, f64)> = rows
            .iter()
            .zip(cols.iter())
            .zip(values.iter())
            .map(|((&r, &c), &v)| (r, c, v))
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

        let mut indptr = zeroed_indptr(nrows)?;
        let mut indices = Vec::with_capacity(entries.len());
        let mut data = Vec::with_capacity(entries.len());

        // Sum the values of duplicate positions, as SciPy does (issue #549).
        let mut merged: Vec<(usize, usize, f64)> = Vec::with_capacity(entries.len());
        for (r, c, v) in entries {
            match merged.last_mut() {
                Some(last) if last.0 == r && last.1 == c => last.2 += v,
                _ => merged.push((r, c, v)),
            }
        }

        for (r, c, v) in merged {
            if v != 0.0 {
                indices.push(c);
                data.push(v);
                indptr[r + 1] += 1;
            }
        }

        // Cumulative sum
        for i in 1..=nrows {
            indptr[i] += indptr[i - 1];
        }

        Ok(Self {
            nrows,
            ncols,
            indptr,
            indices,
            data,
        })
    }

    /// Number of nonzero entries.
    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// Get value at (row, col). Returns 0.0 if not stored.
    ///
    /// The values of a duplicate position are added, as in SciPy.
    ///
    /// # Panics
    ///
    /// Panics if `row` or `col` is out of range, where SciPy raises `IndexError`.
    pub fn get(&self, row: usize, col: usize) -> f64 {
        assert!(
            row < self.nrows,
            "row {row} out of bounds for {} rows",
            self.nrows
        );
        assert!(
            col < self.ncols,
            "column {col} out of bounds for {} columns",
            self.ncols
        );
        (self.indptr[row]..self.indptr[row + 1])
            .filter(|&k| self.indices[k] == col)
            .map(|k| self.data[k])
            .sum()
    }

    /// Convert to dense row-major format.
    ///
    /// # Panics
    ///
    /// Panics if `nrows * ncols` overflows `usize`.
    pub fn to_dense(&self) -> Vec<f64> {
        let mut dense = vec![0.0; dense_len(self.nrows, self.ncols)];
        for i in 0..self.nrows {
            for k in self.indptr[i]..self.indptr[i + 1] {
                dense[i * self.ncols + self.indices[k]] += self.data[k];
            }
        }
        dense
    }

    /// Matrix-vector multiplication: y = A * x.
    ///
    /// # Panics
    ///
    /// Panics if `x.len()` is not the number of columns.
    pub fn dot(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.ncols, "vector length mismatch");
        let mut y = vec![0.0; self.nrows];
        for (i, yi) in y.iter_mut().enumerate() {
            for k in self.indptr[i]..self.indptr[i + 1] {
                *yi += self.data[k] * x[self.indices[k]];
            }
        }
        y
    }

    /// Sparse matrix addition: C = A + B.
    ///
    /// # Panics
    ///
    /// Panics if the two matrices differ in row count or in column count.
    pub fn add(&self, other: &CsrMatrix) -> CsrMatrix {
        assert_eq!(self.nrows, other.nrows, "row count mismatch");
        assert_eq!(self.ncols, other.ncols, "column count mismatch");

        let mut indptr = vec![0usize];
        let mut indices = Vec::new();
        let mut data = Vec::new();

        for i in 0..self.nrows {
            let mut row_entries = std::collections::BTreeMap::new();

            for k in self.indptr[i]..self.indptr[i + 1] {
                *row_entries.entry(self.indices[k]).or_insert(0.0) += self.data[k];
            }
            for k in other.indptr[i]..other.indptr[i + 1] {
                *row_entries.entry(other.indices[k]).or_insert(0.0) += other.data[k];
            }

            for (col, val) in row_entries {
                if val != 0.0 {
                    indices.push(col);
                    data.push(val);
                }
            }
            indptr.push(data.len());
        }

        CsrMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr,
            indices,
            data,
        }
    }

    /// Scalar multiplication: B = alpha * A.
    pub fn scale(&self, alpha: f64) -> CsrMatrix {
        let data: Vec<f64> = self.data.iter().map(|&v| v * alpha).collect();
        CsrMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr: self.indptr.clone(),
            indices: self.indices.clone(),
            data,
        }
    }

    /// Transpose the matrix (returns a new CSR matrix).
    pub fn transpose(&self) -> CsrMatrix {
        let csc = self.to_csc();
        // CSC of A is CSR of A^T
        CsrMatrix {
            nrows: csc.ncols,
            ncols: csc.nrows,
            indptr: csc.indptr,
            indices: csc.indices,
            data: csc.data,
        }
    }

    /// Convert to CSC format.
    ///
    /// # Panics
    ///
    /// Panics with `capacity overflow` if the count arrays of `ncols` and
    /// `ncols + 1` entries would be larger than `isize::MAX` bytes.
    pub fn to_csc(&self) -> CscMatrix {
        let mut col_counts = vec![0usize; self.ncols];
        for &c in &self.indices {
            col_counts[c] += 1;
        }

        let mut indptr = vec![0usize; self.ncols + 1];
        for j in 0..self.ncols {
            indptr[j + 1] = indptr[j] + col_counts[j];
        }

        let nnz = self.nnz();
        let mut indices = vec![0usize; nnz];
        let mut data = vec![0.0; nnz];
        let mut current = indptr.clone();

        for i in 0..self.nrows {
            for k in self.indptr[i]..self.indptr[i + 1] {
                let col = self.indices[k];
                let dest = current[col];
                indices[dest] = i;
                data[dest] = self.data[k];
                current[col] += 1;
            }
        }

        CscMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr,
            indices,
            data,
        }
    }

    /// Create an identity matrix of size n.
    ///
    /// # Panics
    ///
    /// Panics with `capacity overflow` if the matrix would be larger than
    /// `isize::MAX` bytes. If the matrix is smaller than that but the allocator
    /// cannot provide the memory, the process aborts instead of panicking.
    pub fn eye(n: usize) -> Self {
        let indptr: Vec<usize> = (0..=n).collect();
        let indices: Vec<usize> = (0..n).collect();
        let data = vec![1.0; n];
        Self {
            nrows: n,
            ncols: n,
            indptr,
            indices,
            data,
        }
    }

    /// Density: nnz / (nrows * ncols).
    pub fn density(&self) -> f64 {
        if self.nrows == 0 || self.ncols == 0 {
            return 0.0;
        }
        self.nnz() as f64 / (self.nrows as f64 * self.ncols as f64)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[should_panic(expected = "capacity overflow")]
    fn eye_panics_for_a_size_that_cannot_be_allocated() {
        CsrMatrix::eye(usize::MAX);
    }

    #[test]
    #[should_panic(expected = "vector length mismatch")]
    fn dot_panics_for_a_wrong_vector_length() {
        CsrMatrix::from_dense(&[1.0, 0.0, 0.0, 2.0], 2, 2).dot(&[1.0]);
    }

    #[test]
    #[should_panic(expected = "row count mismatch")]
    fn add_panics_for_a_different_row_count() {
        let a = CsrMatrix::from_dense(&[1.0, 0.0], 1, 2);
        let b = CsrMatrix::from_dense(&[1.0, 0.0, 0.0, 2.0], 2, 2);
        a.add(&b);
    }

    #[test]
    #[should_panic(expected = "column count mismatch")]
    fn add_panics_for_a_different_column_count() {
        let a = CsrMatrix::from_dense(&[1.0, 0.0], 2, 1);
        let b = CsrMatrix::from_dense(&[1.0, 0.0, 0.0, 2.0], 2, 2);
        a.add(&b);
    }

    #[test]
    fn duplicate_entries_are_summed_by_get_to_dense_and_dot() {
        // SciPy csr_matrix gives 3.0 for the three reads.
        let m = super::CsrMatrix::new(1, 2, vec![0, 2], vec![0, 0], vec![1.0, 2.0]).unwrap();
        assert_eq!(m.get(0, 0), 3.0);
        assert_eq!(m.to_dense(), vec![3.0, 0.0]);
        assert_eq!(m.dot(&[1.0, 1.0]), vec![3.0]);
    }

    #[test]
    #[should_panic(expected = "column 5 out of bounds")]
    fn get_panics_for_a_column_out_of_range() {
        super::CsrMatrix::eye(2).get(0, 5);
    }

    #[test]
    #[should_panic(expected = "row 5 out of bounds")]
    fn get_panics_for_a_row_out_of_range() {
        super::CsrMatrix::eye(2).get(5, 0);
    }

    #[test]
    fn from_coo_sums_duplicates() {
        let m = super::CsrMatrix::from_coo(2, 2, &[0, 1, 0], &[1, 0, 1], &[2.0, 5.0, 3.0]).unwrap();
        assert_eq!(m.nnz(), 2);
        assert_eq!(m.get(0, 1), 5.0);
        assert_eq!(m.to_dense(), vec![0.0, 5.0, 5.0, 0.0]);
    }

    #[test]
    fn small_values_and_nan_are_kept() {
        let m = super::CsrMatrix::from_dense(&[1e-20, 0.0, f64::NAN, -0.0], 2, 2);
        assert_eq!(m.nnz(), 2);
        assert_eq!(m.get(0, 0), 1e-20);
        assert!(m.get(1, 0).is_nan());

        let c = super::CsrMatrix::from_coo(1, 2, &[0, 0], &[0, 1], &[1e-300, f64::NAN]).unwrap();
        assert_eq!(c.get(0, 0), 1e-300);
        assert!(c.get(0, 1).is_nan());
    }

    #[test]
    fn add_drops_only_exact_zeros() {
        let a = super::CsrMatrix::from_dense(&[1.0, 1e-20], 1, 2);
        let b = super::CsrMatrix::from_dense(&[-1.0, 1e-20], 1, 2);
        let sum = a.add(&b);
        assert_eq!(sum.nnz(), 1);
        assert_eq!(sum.get(0, 1), 2e-20);
    }

    use super::*;

    #[test]
    fn from_coo_refuses_an_out_of_range_row() {
        let err = CsrMatrix::from_coo(2, 2, &[0, 2], &[0, 1], &[1.0, 2.0]).unwrap_err();
        assert_eq!(err, SparseError::RowOutOfRange { index: 2, nrows: 2 });
        assert_eq!(err.to_string(), "row index 2 is out of range for 2 rows");
    }

    #[test]
    fn from_coo_refuses_an_out_of_range_column() {
        // Before the check, column 2 of row 0 went into cell (1, 0).
        let err = CsrMatrix::from_coo(2, 2, &[0], &[2], &[1.0]).unwrap_err();
        assert_eq!(err, SparseError::ColumnOutOfRange { index: 2, ncols: 2 });
        assert_eq!(
            err.to_string(),
            "column index 2 is out of range for 2 columns"
        );
    }

    #[test]
    fn from_coo_refuses_arrays_of_different_lengths() {
        let err = CsrMatrix::from_coo(2, 2, &[0, 1], &[0], &[1.0, 2.0]).unwrap_err();
        assert!(matches!(err, crate::sparse::SparseError::LengthMismatch(_)));
        let err = CsrMatrix::from_coo(2, 2, &[0, 1], &[0, 1], &[1.0]).unwrap_err();
        assert!(matches!(err, crate::sparse::SparseError::LengthMismatch(_)));
        assert!(err.to_string().starts_with("length mismatch: "));
    }

    #[test]
    fn new_refuses_an_out_of_range_column() {
        // Before the check, to_dense put the value into cell (1, 0).
        let err = CsrMatrix::new(2, 2, vec![0, 1, 1], vec![2], vec![1.0]).unwrap_err();
        assert_eq!(err, SparseError::ColumnOutOfRange { index: 2, ncols: 2 });
    }

    #[test]
    fn new_refuses_a_bad_indptr_or_bad_lengths() {
        let err = CsrMatrix::new(2, 2, vec![0, 1], vec![0], vec![1.0]).unwrap_err();
        assert!(matches!(err, crate::sparse::SparseError::LengthMismatch(_)));
        let err = CsrMatrix::new(1, 2, vec![0, 1], vec![0], vec![]).unwrap_err();
        assert!(matches!(err, crate::sparse::SparseError::LengthMismatch(_)));
        let err = CsrMatrix::new(1, 2, vec![1, 1], vec![0], vec![1.0]).unwrap_err();
        assert!(matches!(err, crate::sparse::SparseError::InvalidIndptr(_)));
        let err = CsrMatrix::new(1, 2, vec![0, 2], vec![0], vec![1.0]).unwrap_err();
        assert!(matches!(err, crate::sparse::SparseError::InvalidIndptr(_)));
        let err = CsrMatrix::new(2, 2, vec![0, 2, 1], vec![0], vec![1.0]).unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid index pointer: indptr must not decrease"
        );
    }

    #[test]
    fn test_csr_from_dense() {
        let dense = vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0];
        let m = CsrMatrix::from_dense(&dense, 3, 3);
        assert_eq!(m.nnz(), 5);
        assert!((m.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((m.get(0, 1) - 0.0).abs() < 1e-10);
        assert!((m.get(0, 2) - 2.0).abs() < 1e-10);
        assert!((m.get(2, 2) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_csr_dot() {
        let dense = vec![1.0, 2.0, 0.0, 3.0, 0.0, 4.0];
        let m = CsrMatrix::from_dense(&dense, 2, 3);
        let x = vec![1.0, 2.0, 3.0];
        let y = m.dot(&x);
        assert!((y[0] - 5.0).abs() < 1e-10); // 1*1 + 2*2
        assert!((y[1] - 15.0).abs() < 1e-10); // 3*1 + 4*3
    }

    #[test]
    fn test_csr_add() {
        let a = CsrMatrix::from_dense(&[1.0, 0.0, 0.0, 2.0], 2, 2);
        let b = CsrMatrix::from_dense(&[0.0, 3.0, 4.0, 0.0], 2, 2);
        let c = a.add(&b);
        assert!((c.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((c.get(0, 1) - 3.0).abs() < 1e-10);
        assert!((c.get(1, 0) - 4.0).abs() < 1e-10);
        assert!((c.get(1, 1) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_csr_scale() {
        let a = CsrMatrix::from_dense(&[1.0, 2.0, 3.0, 4.0], 2, 2);
        let b = a.scale(2.0);
        assert!((b.get(0, 0) - 2.0).abs() < 1e-10);
        assert!((b.get(1, 1) - 8.0).abs() < 1e-10);
    }

    #[test]
    fn test_csr_to_dense_roundtrip() {
        let dense = vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0];
        let m = CsrMatrix::from_dense(&dense, 3, 3);
        let recovered = m.to_dense();
        for (a, b) in dense.iter().zip(recovered.iter()) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn test_csr_from_coo() {
        let rows = vec![0, 1, 2, 0];
        let cols = vec![0, 1, 2, 2];
        let values = vec![1.0, 2.0, 3.0, 4.0];
        let m = CsrMatrix::from_coo(3, 3, &rows, &cols, &values).unwrap();
        assert_eq!(m.nnz(), 4);
        assert!((m.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((m.get(0, 2) - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_csr_eye() {
        let m = CsrMatrix::eye(3);
        assert_eq!(m.nnz(), 3);
        assert!((m.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((m.get(1, 1) - 1.0).abs() < 1e-10);
        assert!((m.get(2, 2) - 1.0).abs() < 1e-10);
        assert!((m.get(0, 1) - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_csr_transpose() {
        let dense = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let m = CsrMatrix::from_dense(&dense, 2, 3);
        let mt = m.transpose();
        assert_eq!(mt.nrows, 3);
        assert_eq!(mt.ncols, 2);
        assert!((mt.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((mt.get(0, 1) - 4.0).abs() < 1e-10);
        assert!((mt.get(2, 0) - 3.0).abs() < 1e-10);
        assert!((mt.get(2, 1) - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_csr_density() {
        let m = CsrMatrix::from_dense(&[1.0, 0.0, 0.0, 2.0], 2, 2);
        assert!((m.density() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_csr_to_csc() {
        let dense = vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0];
        let csr = CsrMatrix::from_dense(&dense, 2, 3);
        let csc = csr.to_csc();
        assert_eq!(csc.nrows, 2);
        assert_eq!(csc.ncols, 3);
        assert!((csc.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((csc.get(0, 2) - 2.0).abs() < 1e-10);
        assert!((csc.get(1, 1) - 3.0).abs() < 1e-10);
    }

    #[test]
    fn new_returns_an_error_when_the_row_count_overflows() {
        let err = CsrMatrix::new(usize::MAX, 1, vec![], vec![], vec![]).unwrap_err();
        assert!(matches!(err, crate::sparse::SparseError::LengthMismatch(_)));
    }

    #[test]
    fn accessors_return_the_constructor_input() {
        let m = CsrMatrix::new(2, 3, vec![0, 1, 2], vec![2, 0], vec![1.0, 2.0]).unwrap();
        assert_eq!((m.nrows(), m.ncols(), m.shape()), (2, 3, (2, 3)));
        assert_eq!(m.indptr(), &[0, 1, 2]);
        assert_eq!(m.indices(), &[2, 0]);
        assert_eq!(m.data(), &[1.0, 2.0]);
        let (r, c, p, i, d) = m.into_parts();
        assert_eq!((r, c), (2, 3));
        assert_eq!((p, i, d), (vec![0, 1, 2], vec![2, 0], vec![1.0, 2.0]));
    }

    #[test]
    fn huge_dimensions_density_is_finite() {
        let m = CsrMatrix::new(2, 1usize << 63, vec![0, 1, 1], vec![5], vec![1.0]).unwrap();
        let d = m.density();
        assert!(d.is_finite() && d > 0.0 && d < 1e-19, "density {d}");
    }

    #[test]
    #[should_panic(expected = "overflows usize")]
    fn huge_dimensions_to_dense_panics_with_message() {
        let m = CsrMatrix::new(2, 1usize << 63, vec![0, 1, 1], vec![5], vec![1.0]).unwrap();
        let _ = m.to_dense();
    }

    #[test]
    #[should_panic(expected = "overflows usize")]
    fn from_dense_product_overflow_panics_with_message() {
        let _ = CsrMatrix::from_dense(&[], 2, 1usize << 63);
    }

    #[test]
    #[should_panic(expected = "indptr is too large")]
    fn from_dense_huge_zero_size_panics_at_once() {
        let _ = CsrMatrix::from_dense(&[], usize::MAX, 0);
    }

    #[test]
    fn from_coo_huge_nrows_is_an_error() {
        for nrows in [usize::MAX, 1usize << 61] {
            let err = CsrMatrix::from_coo(nrows, 1, &[], &[], &[]).unwrap_err();
            assert!(
                matches!(err, crate::sparse::SparseError::LengthMismatch(_)),
                "{err:?}"
            );
        }
    }
}
