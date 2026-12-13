//! `interp` at a repeated knot uses the last knot that is not above the point,
//! as `numpy.interp` does (#1708).

use arraykit::NdArray;

fn interp(x: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    NdArray::<f64>::interp(x, xp, fp)
}

#[test]
fn interp_at_a_repeated_knot_gives_the_value_of_the_last_one() {
    // numpy.interp(1, [0, 1, 1, 2], [0, 10, 20, 30]) == 20
    assert_eq!(
        interp(&[1.0], &[0.0, 1.0, 1.0, 2.0], &[0.0, 10.0, 20.0, 30.0]),
        [20.0]
    );
    // numpy.interp(1, [0, 1, 1, 1, 2], [0, 1, 2, 3, 4]) == 3
    let xp = [0.0, 1.0, 1.0, 1.0, 2.0];
    assert_eq!(interp(&[1.0], &xp, &[0.0, 1.0, 2.0, 3.0, 4.0]), [3.0]);
}

#[test]
fn interp_at_repeated_end_knots_matches_numpy() {
    // numpy.interp([0, 1], [0, 0, 1, 1], [5, 10, 20, 30]) == [10, 30]
    let (xp, fp) = ([0.0, 0.0, 1.0, 1.0], [5.0, 10.0, 20.0, 30.0]);
    assert_eq!(interp(&[0.0, 1.0], &xp, &fp), [10.0, 30.0]);
    // Between the two pairs the line goes from the last 0 to the first 1.
    assert_eq!(interp(&[0.5], &xp, &fp), [15.0]);
    // numpy.interp([-1, 0, 3], [0, 0, 1], [5, 10, 20]) == [5, 10, 20]
    let r = interp(&[-1.0, 0.0, 3.0], &[0.0, 0.0, 1.0], &[5.0, 10.0, 20.0]);
    assert_eq!(r, [5.0, 10.0, 20.0]);
    // numpy.interp([3, 1], [0, 1, 1], [5, 10, 20]) == [20, 20]
    assert_eq!(
        interp(&[3.0, 1.0], &[0.0, 1.0, 1.0], &[5.0, 10.0, 20.0]),
        [20.0, 20.0]
    );
    // numpy.interp([0, 2], [0, 0, 0], [1, 2, 3]) == [3, 3]
    assert_eq!(interp(&[0.0, 2.0], &[0.0; 3], &[1.0, 2.0, 3.0]), [3.0, 3.0]);
    // numpy.interp([0, 0.5, 1, 2, 3], [0, 0, 1, 1, 2, 2], [1, 2, 3, 4, 5, 6])
    let xp = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0];
    let r = interp(
        &[0.0, 0.5, 1.0, 2.0, 3.0],
        &xp,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    );
    assert_eq!(r, [2.0, 2.5, 4.0, 6.0, 6.0]);
}

#[test]
fn interp_at_a_repeated_knot_skips_an_infinite_value_before_it() {
    // numpy.interp(1, [0, 1, 1, 2], [0, inf, 5, 6]) == 5
    let fp = [0.0, f64::INFINITY, 5.0, 6.0];
    assert_eq!(interp(&[1.0], &[0.0, 1.0, 1.0, 2.0], &fp), [5.0]);
    // numpy.interp(1.5, [0, 1, 1, 2], [0, inf, 5, 7]) == 6
    let fp = [0.0, f64::INFINITY, 5.0, 7.0];
    assert_eq!(interp(&[1.5], &[0.0, 1.0, 1.0, 2.0], &fp), [6.0]);
}
