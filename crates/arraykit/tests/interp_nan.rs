//! `interp` of a NaN point gives NaN, as `np.interp(np.nan, ...)` does.

use arraykit::NdArray;

#[test]
fn interp_nan_with_one_point_xp_is_nan() {
    // np.interp(np.nan, [1.0], [2.0]) -> nan
    let r = NdArray::<f64>::interp(&[f64::NAN], &[1.0], &[2.0]);
    assert!(r.len() == 1 && r[0].is_nan());
}

#[test]
fn interp_nan_with_two_point_xp_is_nan() {
    // np.interp(np.nan, [0.0, 1.0], [0.0, 1.0]) -> nan
    let r = NdArray::<f64>::interp(&[f64::NAN, 0.5], &[0.0, 1.0], &[0.0, 1.0]);
    assert!(r[0].is_nan());
    assert_eq!(r[1], 0.5);
}

#[test]
fn interp_with_one_nan_knot_gives_its_value() {
    // np.interp([1.0, -1.0], [np.nan], [2.0]) -> [2.0, 2.0]. Before #1708 it panicked.
    let r = NdArray::<f64>::interp(&[1.0, -1.0], &[f64::NAN], &[2.0]);
    assert_eq!(r, [2.0, 2.0]);
}
