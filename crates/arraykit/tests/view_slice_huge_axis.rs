//! `ArrayView::slice` of an empty array with a huge axis does not overflow the offset or the stride.

use arraykit::array::{AxisSlice, SliceInfo};
use arraykit::NdArray;

fn empty() -> NdArray<f64> {
    NdArray::<f64>::new(vec![], vec![0, 4, isize::MAX as usize]).unwrap()
}

#[test]
fn index_on_a_huge_stride_gives_an_empty_view() {
    let a = empty();
    let info = SliceInfo::new(vec![AxisSlice::Full, AxisSlice::Index(3)]);
    let v = a.view().slice(&info).unwrap();
    assert_eq!(v.dims(), &[0, isize::MAX as usize]);
    assert_eq!(v.size(), 0);
}

#[test]
fn step_on_a_huge_stride_gives_an_empty_view() {
    let a = empty();
    let info = SliceInfo::new(vec![AxisSlice::Full, AxisSlice::range_step(0, 4, 3)]);
    let v = a.view().slice(&info).unwrap();
    assert_eq!(v.dims(), &[0, 2, isize::MAX as usize]);
}
