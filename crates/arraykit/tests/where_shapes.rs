//! `where_select` and `where_cond` refuse arrays with the same size and another shape,
//! as `np.where` does (it raises "operands could not be broadcast together").

use arraykit::array::{ArrayError, NdArray};

fn f(shape: Vec<usize>) -> NdArray<f64> {
    let n: usize = shape.iter().product();
    NdArray::new((0..n).map(|i| i as f64).collect(), shape).unwrap()
}

#[test]
fn where_select_refuses_the_same_size_with_another_shape() {
    let cond = NdArray::new(vec![true, false, true, false, true, false], vec![2, 3]).unwrap();
    let x = f(vec![3, 2]);
    let y = f(vec![6]);
    assert!(matches!(
        NdArray::where_select(&cond, &x, &y),
        Err(ArrayError::ShapeMismatch { .. })
    ));
    // The shape of x is right and the shape of y is wrong.
    assert!(matches!(
        NdArray::where_select(&cond, &f(vec![2, 3]), &y),
        Err(ArrayError::ShapeMismatch { .. })
    ));
}

#[test]
fn where_select_keeps_working_for_equal_shapes() {
    let cond = NdArray::new(vec![true, false, true, false, true, false], vec![2, 3]).unwrap();
    let r = NdArray::where_select(&cond, &f(vec![2, 3]), &f(vec![2, 3])).unwrap();
    assert_eq!(r.dims(), &[2, 3]);
    assert_eq!(r.data(), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn where_cond_refuses_an_other_array_with_another_shape() {
    let a = f(vec![2, 3]);
    let b = f(vec![3, 2]);
    assert!(matches!(
        a.where_cond(&[true; 6], &b),
        Err(ArrayError::ShapeMismatch { .. })
    ));
    let r = a.where_cond(&[true; 6], &f(vec![2, 3])).unwrap();
    assert_eq!(r.dims(), &[2, 3]);
}
