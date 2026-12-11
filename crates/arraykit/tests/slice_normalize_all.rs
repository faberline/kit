//! `SliceInfo::normalize_all` rejects more slices than axes, like `output_shape`.

use arraykit::array::{ArrayError, AxisSlice, SliceInfo};

#[test]
fn normalize_all_with_too_many_slices_is_an_error() {
    let info = SliceInfo::new(vec![AxisSlice::Full, AxisSlice::Full]);
    assert!(matches!(
        info.output_shape(&[3]),
        Err(ArrayError::InvalidAxis { axis: 2, ndim: 1 })
    ));
    assert!(matches!(
        info.normalize_all(&[3]),
        Err(ArrayError::InvalidAxis { axis: 2, ndim: 1 })
    ));
}
