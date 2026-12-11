//! `interp` between knots returns the NumPy value when a neighbouring `fp` value is infinite.

use arraykit::NdArray;

// Reference values from numpy.interp.
#[test]
fn interp_between_knots_with_an_infinite_neighbour_matches_numpy() {
    let r = NdArray::<f64>::interp(&[1.5], &[0.0, 1.0, 2.0], &[0.0, f64::INFINITY, 5.0]);
    assert_eq!(r, vec![f64::INFINITY]);
    let r = NdArray::<f64>::interp(&[0.5], &[0.0, 1.0], &[f64::INFINITY, f64::INFINITY]);
    assert_eq!(r, vec![f64::INFINITY]);
    let r = NdArray::<f64>::interp(&[0.5], &[0.0, 1.0], &[f64::NEG_INFINITY, f64::NEG_INFINITY]);
    assert_eq!(r, vec![f64::NEG_INFINITY]);
}
