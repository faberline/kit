//! `arange` returns an error, as `numpy.arange` raises, for a non-finite bound or a length that is too large.

use arraykit::NdArray;

#[test]
fn arange_with_a_huge_length_returns_an_error() {
    assert!(NdArray::<f64>::arange(0.0, 1.0, 1e-300).is_err());
    assert!(NdArray::<f32>::arange(0.0, 1.0, 1e-30).is_err());
    assert!(NdArray::<i64>::arange(i64::MIN, i64::MAX, 1).is_err());
}

#[test]
fn arange_with_a_non_finite_value_returns_an_error() {
    assert!(NdArray::<f64>::arange(0.0, f64::INFINITY, 1.0).is_err());
    assert!(NdArray::<f64>::arange(f64::NAN, 1.0, 1.0).is_err());
    assert!(NdArray::<f64>::arange(0.0, 1.0, f64::NAN).is_err());
    assert!(NdArray::<f32>::arange(f32::NEG_INFINITY, 1.0, 1.0).is_err());
}

#[test]
fn arange_with_a_normal_range_still_works() {
    assert_eq!(
        NdArray::<f64>::arange(0.0, 1.0, 0.25).unwrap().data(),
        &[0.0, 0.25, 0.5, 0.75]
    );
}

#[test]
fn arange_of_i32_checks_bounds_too() {
    assert_eq!(NdArray::<i32>::arange(0, 5, 2).unwrap().data(), &[0, 2, 4]);
    assert!(NdArray::<i32>::arange(0, 5, 0).is_err());
}

#[test]
fn arange_of_f32_works() {
    assert_eq!(
        NdArray::<f32>::arange(0.0, 1.0, 0.5).unwrap().data(),
        &[0.0, 0.5]
    );
}

#[test]
fn arange_with_an_overflowing_length_returns_an_error() {
    // The quotient (stop - start) / step is infinity. NumPy raises ValueError.
    assert!(NdArray::<f64>::arange(0.0, 1e10, 1e-300).is_err());
    assert!(NdArray::<f64>::arange(-1e308, 1e308, 1e308).is_err());
    // An empty range is still an empty array.
    assert!(NdArray::<f64>::arange(1.0, 0.0, 1.0)
        .unwrap()
        .data()
        .is_empty());
    assert!(NdArray::<f64>::arange(-1e308, 1e308, -1e308)
        .unwrap()
        .data()
        .is_empty());
}
