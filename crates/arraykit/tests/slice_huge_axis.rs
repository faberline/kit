//! `slice` returns an error for an axis longer than `isize::MAX`.

use arraykit::array::{ArrayError, AxisSlice, NdArray, SliceInfo};

fn empty(dims: Vec<usize>) -> NdArray<f64> {
    NdArray::new(vec![], dims).unwrap()
}

#[test]
fn slice_of_an_axis_longer_than_isize_max_returns_an_error() {
    let a = empty(vec![0, usize::MAX]);
    let info = SliceInfo::new(vec![AxisSlice::Full, AxisSlice::range(0, 1)]);
    assert!(matches!(
        a.slice(&info),
        Err(ArrayError::InvalidOperation(_))
    ));
}

#[test]
fn slice_normalize_all_checks_the_axes_with_no_slice() {
    let a = empty(vec![0, usize::MAX]);
    let info = SliceInfo::new(vec![AxisSlice::Full]);
    assert!(info.normalize_all(a.dims()).is_err());
}

#[test]
fn slice_of_an_axis_of_isize_max_keeps_the_bounds() {
    let n = isize::MAX as usize;
    let norm = AxisSlice::Full.normalize(n).unwrap();
    assert_eq!(norm.output_len, n);
    let norm = AxisSlice::range(0, 1).normalize(n).unwrap();
    assert_eq!(norm.output_len, 1);
}
