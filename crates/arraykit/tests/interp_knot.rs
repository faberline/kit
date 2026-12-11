//! `NdArray::interp` at a knot returns the value of the knot, as `np.interp` does,
//! also when a neighbour value is infinite.

use arraykit::array::NdArray;

#[test]
fn interp_at_a_knot_with_an_infinite_left_neighbour_gives_the_knot_value() {
    // numpy.interp(1.0, [0, 1, 2], [inf, 5, 6]) == 5.0
    let r = NdArray::<f64>::interp(&[1.0], &[0.0, 1.0, 2.0], &[f64::INFINITY, 5.0, 6.0]);
    assert_eq!(r, vec![5.0]);
    // numpy.interp(1.0, [0, 1, 2], [-inf, 5, 6]) == 5.0
    let r = NdArray::<f64>::interp(&[1.0], &[0.0, 1.0, 2.0], &[f64::NEG_INFINITY, 5.0, 6.0]);
    assert_eq!(r, vec![5.0]);
}

#[test]
fn interp_at_a_knot_with_an_infinite_value_gives_infinity() {
    // numpy.interp(1.0, [0, 1, 2], [5, inf, 6]) == inf
    let r = NdArray::<f64>::interp(&[1.0], &[0.0, 1.0, 2.0], &[5.0, f64::INFINITY, 6.0]);
    assert_eq!(r, vec![f64::INFINITY]);
}

#[test]
fn interp_between_knots_still_interpolates() {
    let r = NdArray::<f64>::interp(&[0.5, 1.5], &[0.0, 1.0, 2.0], &[0.0, 10.0, 20.0]);
    assert_eq!(r, vec![5.0, 15.0]);
}
