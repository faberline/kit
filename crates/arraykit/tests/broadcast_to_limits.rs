//! `broadcast_to` returns an error for a target shape that is too large.

use arraykit::array::{ArrayError, NdArray, Shape};

#[test]
fn broadcast_to_a_saturating_shape_returns_an_error() {
    let a = NdArray::new(vec![1.0], vec![1]).unwrap();
    let r = a.broadcast_to(&Shape::new(vec![usize::MAX, 2]));
    assert!(matches!(r, Err(ArrayError::InvalidOperation(_))));
}
