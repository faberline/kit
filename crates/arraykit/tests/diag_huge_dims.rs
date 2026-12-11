//! `diag` returns an error for a 1-D input whose `n * n` result is too large.

use arraykit::array::{ArrayError, NdArray};

#[test]
fn diag_returns_an_error_when_the_square_is_too_large() {
    // 100 MB input, 10 PB result.
    let arr = NdArray::<bool>::zeros(vec![100_000_000]);
    let r = NdArray::diag(&arr);
    assert!(matches!(r, Err(ArrayError::InvalidOperation(_))));
}
