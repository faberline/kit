//! An empty array with a huge dim prints and slices in time that does not depend on that dim.

use arraykit::array::indexing::AxisIndex;
use arraykit::array::{AxisSlice, NdArray, SliceInfo};

#[test]
fn display_of_an_empty_array_with_a_huge_dim_is_fast() {
    let a = NdArray::<f64>::zeros(vec![1usize << 40, 0]);
    assert_eq!(format!("{a}"), "[]");
}

#[test]
fn slice_of_an_empty_array_with_huge_dims_is_fast() {
    let a = NdArray::<f64>::zeros(vec![1usize << 33, 1usize << 33, 0]);
    let info = SliceInfo::new(vec![AxisSlice::Full, AxisSlice::Full]);
    let s = a.slice(&info).unwrap();
    assert_eq!(s.dims(), &[1usize << 33, 1usize << 33, 0]);
    assert!(s.data().is_empty());
}

#[test]
fn slice_to_an_empty_range_returns_an_empty_array() {
    let a = NdArray::new(vec![1, 2, 3], vec![3]).unwrap();
    let info = SliceInfo::new(vec![AxisSlice::Slice {
        start: Some(2),
        stop: Some(2),
        step: None,
    }]);
    assert_eq!(a.slice(&info).unwrap().dims(), &[0]);
}

#[test]
fn advanced_index_of_an_empty_array_with_a_huge_dim_is_fast() {
    let a = NdArray::<f64>::zeros(vec![1usize << 40, 0]);
    let r = a.advanced_index(&[AxisIndex::Full]).unwrap();
    assert_eq!(r.dims(), &[1usize << 40, 0]);
    assert!(r.data().is_empty());
}

#[test]
fn rot90_of_an_empty_array_with_a_huge_dim_is_fast() {
    let a = NdArray::<f64>::zeros(vec![0, 1usize << 40]);
    let r = a.rot90(1).unwrap();
    assert_eq!(r.dims(), &[1usize << 40, 0]);
    assert!(r.data().is_empty());
}

#[test]
fn sort_axis_of_an_empty_array_with_a_huge_dim_is_fast() {
    let a = NdArray::<f64>::zeros(vec![1usize << 40, 0]);
    let r = a.sort_axis(1).unwrap();
    assert_eq!(r.dims(), &[1usize << 40, 0]);
    assert!(r.data().is_empty());
}

#[test]
fn argsort_axis_of_an_empty_array_with_a_huge_dim_is_fast() {
    let a = NdArray::<f64>::zeros(vec![1usize << 40, 0]);
    let r = a.argsort_axis(1).unwrap();
    assert_eq!(r.dims(), &[1usize << 40, 0]);
    assert!(r.data().is_empty());
}

#[test]
fn sort_axis_of_an_empty_array_with_huge_strides_does_not_overflow() {
    let a = NdArray::<f64>::zeros(vec![0, 1usize << 40, 1usize << 40]);
    assert!(a.sort_axis(0).unwrap().data().is_empty());
    assert!(a.argsort_axis(0).unwrap().data().is_empty());
}
