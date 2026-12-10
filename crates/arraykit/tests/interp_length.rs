//! `interp` with `xp` and `fp` of different lengths does not panic.

use arraykit::NdArray;

#[test]
fn interp_with_fp_shorter_than_xp_is_nan() {
    let r = NdArray::<f64>::interp(&[1.5], &[1.0, 2.0, 3.0], &[10.0]);
    assert!(r.len() == 1 && r[0].is_nan());
}

#[test]
fn interp_with_fp_longer_than_xp_is_nan() {
    let r = NdArray::<f64>::interp(&[1.5, 0.0], &[1.0, 2.0], &[10.0, 20.0, 30.0]);
    assert!(r.len() == 2 && r.iter().all(|v| v.is_nan()));
}
