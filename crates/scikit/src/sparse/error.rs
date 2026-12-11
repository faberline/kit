//! Errors of the sparse matrix constructors.

use thiserror::Error;

/// Errors of the sparse matrix constructors.
#[derive(Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum SparseError {
    /// Two input arrays do not have the lengths that they must have.
    #[error("length mismatch: {0}")]
    LengthMismatch(String),
    /// The index pointer array does not start at 0, decreases, or does not
    /// end at the number of stored entries.
    #[error("invalid index pointer: {0}")]
    InvalidIndptr(String),
    /// A row index is not less than the number of rows.
    #[error("row index {index} is out of range for {nrows} rows")]
    RowOutOfRange {
        /// The row index that was given.
        index: usize,
        /// The number of rows.
        nrows: usize,
    },
    /// A column index is not less than the number of columns.
    #[error("column index {index} is out of range for {ncols} columns")]
    ColumnOutOfRange {
        /// The column index that was given.
        index: usize,
        /// The number of columns.
        ncols: usize,
    },
}

/// The axis that the `indices` array of a compressed matrix holds.
#[derive(Clone, Copy)]
pub(super) enum Minor {
    /// CSR: `indices` holds column indices.
    Columns,
    /// CSC: `indices` holds row indices.
    Rows,
}

/// Checks the raw arrays of a compressed matrix with `n_major` rows (CSR)
/// or columns (CSC) and `n_minor` entries along the other axis.
pub(super) fn check_compressed(
    n_major: usize,
    n_minor: usize,
    minor: Minor,
    indptr: &[usize],
    indices: &[usize],
    data: &[f64],
) -> Result<(), SparseError> {
    if n_major.checked_add(1) != Some(indptr.len()) {
        return Err(SparseError::LengthMismatch(format!(
            "indptr has {} entries, expected {} plus 1",
            indptr.len(),
            n_major
        )));
    }
    if indices.len() != data.len() {
        return Err(SparseError::LengthMismatch(format!(
            "indices has {} entries and data has {}",
            indices.len(),
            data.len()
        )));
    }
    if indptr[0] != 0 || indptr[n_major] != indices.len() {
        return Err(SparseError::InvalidIndptr(format!(
            "indptr must start at 0 and end at {}",
            indices.len()
        )));
    }
    if indptr.windows(2).any(|w| w[0] > w[1]) {
        return Err(SparseError::InvalidIndptr(
            "indptr must not decrease".to_string(),
        ));
    }
    if let Some(&index) = indices.iter().find(|&&i| i >= n_minor) {
        return Err(match minor {
            Minor::Columns => SparseError::ColumnOutOfRange {
                index,
                ncols: n_minor,
            },
            Minor::Rows => SparseError::RowOutOfRange {
                index,
                nrows: n_minor,
            },
        });
    }
    Ok(())
}

/// Makes an index pointer array of `n_major + 1` zeros, or fails when the
/// length overflows `usize` or the memory cannot be reserved.
pub(super) fn zeroed_indptr(n_major: usize) -> Result<Vec<usize>, SparseError> {
    let too_large =
        || SparseError::LengthMismatch(format!("indptr of {n_major} plus 1 entries is too large"));
    let len = n_major.checked_add(1).ok_or_else(too_large)?;
    let mut indptr: Vec<usize> = Vec::new();
    indptr.try_reserve_exact(len).map_err(|_| too_large())?;
    indptr.resize(len, 0);
    Ok(indptr)
}

/// The number of entries of a dense `nrows` by `ncols` matrix.
///
/// # Panics
///
/// Panics if `nrows * ncols` overflows `usize`.
pub(super) fn dense_len(nrows: usize, ncols: usize) -> usize {
    nrows
        .checked_mul(ncols)
        .unwrap_or_else(|| panic!("dense size {nrows} * {ncols} overflows usize"))
}
