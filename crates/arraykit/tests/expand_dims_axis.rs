//! `expand_dims` returns an error for an axis above the number of dimensions,
//! as `np.expand_dims` raises `AxisError`.

use arraykit::array::{ArrayError, NdArray};

#[test]
fn expand_dims_refuses_an_axis_above_ndim() {
    let a = NdArray::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
    assert!(matches!(
        a.expand_dims(5),
        Err(ArrayError::InvalidAxis { axis: 5, ndim: 2 })
    ));
    // The axis equal to ndim is the last position and is valid.
    assert_eq!(a.expand_dims(1).unwrap().dims(), &[3, 1]);
    assert_eq!(a.expand_dims(0).unwrap().dims(), &[1, 3]);
}
