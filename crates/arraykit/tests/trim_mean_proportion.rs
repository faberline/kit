//! `trim_mean` does not overflow for a huge proportion.

use arraykit::NdArray;

#[test]
fn trim_mean_of_an_infinite_proportion_is_the_median() {
    let a = NdArray::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
    assert_eq!(a.trim_mean(f64::INFINITY), 2.0);
    assert_eq!(a.trim_mean(1e300), 2.0);
    assert!(a.trim_mean(f64::NAN).is_nan());
}
