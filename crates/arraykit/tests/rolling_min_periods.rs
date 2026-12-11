//! `Rolling::min_periods` refuses a value above the window, as pandas does
//! ("min_periods 3 must be <= window 2").

use arraykit::array::{ArrayError, NdArray};

#[test]
fn min_periods_above_the_window_is_an_error() {
    let a = NdArray::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![6]).unwrap();
    let r = a.rolling(2).unwrap().min_periods(3);
    assert!(matches!(r, Err(ArrayError::InvalidOperation(_))));
}

#[test]
fn min_periods_up_to_the_window_is_accepted() {
    let a = NdArray::new(vec![1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
    let r = a.rolling(2).unwrap().min_periods(2).unwrap();
    assert_eq!(r.sum().data(), &[0.0, 3.0, 5.0, 7.0]);
    let r = a.rolling(2).unwrap().min_periods(0).unwrap();
    assert_eq!(r.sum().data(), &[1.0, 3.0, 5.0, 7.0]);
}
