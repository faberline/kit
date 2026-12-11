//! `take`, `advanced_index` and `fancy_index` do not overflow on an empty array with huge dims.

use arraykit::array::indexing::AxisIndex;
use arraykit::array::NdArray;

fn empty() -> NdArray<f64> {
    NdArray::new(vec![], vec![2, 1usize << 62, 0]).unwrap()
}

#[test]
fn take_of_an_empty_array_with_huge_dims_gives_an_empty_array() {
    let r = empty().take(&[0, 1, 0, 1, 0], 0).unwrap();
    assert_eq!(r.dims(), &[5, 1usize << 62, 0]);
    assert!(r.data().is_empty());
}

#[test]
fn advanced_index_of_an_empty_array_with_huge_dims_gives_an_empty_array() {
    let r = empty()
        .advanced_index(&[AxisIndex::Fancy(vec![0, 0, 0, 0])])
        .unwrap();
    assert_eq!(r.dims(), &[4, 1usize << 62, 0]);
    assert!(r.data().is_empty());
}

#[test]
fn fancy_index_of_an_empty_array_with_huge_dims_gives_an_empty_array() {
    let a = NdArray::<f64>::new(vec![], vec![2, 1 << 33, 1 << 33, 0]).unwrap();
    let r = a.fancy_index(&[1, 0, 1]).unwrap();
    assert_eq!(r.dims(), &[3, 1 << 33, 1 << 33, 0]);
    assert!(r.data().is_empty());
}

#[test]
fn advanced_index_returns_an_error_for_an_outer_product_that_is_too_large() {
    let a = NdArray::<f64>::new(vec![1.0], vec![1, 1, 1, 1]).unwrap();
    let f = AxisIndex::Fancy(vec![0; 1 << 16]);
    let r = a.advanced_index(&[f.clone(), f.clone(), f.clone(), f]);
    assert!(matches!(
        r,
        Err(arraykit::array::ArrayError::InvalidOperation(_))
    ));
}
