//! `skew`, `kurtosis` and `zscore` of near-constant data give NaN, as SciPy.

use arraykit::array::NdArray;

fn arr(data: Vec<f64>) -> NdArray<f64> {
    let n = data.len();
    NdArray::new(data, vec![n]).unwrap()
}

#[test]
fn near_constant_data_gives_nan() {
    // The mean of three 0.1 is 0.10000000000000002, so m2 is 1.9e-34, not 0.
    // SciPy gives nan for each of these.
    assert!(arr(vec![0.1, 0.1, 0.1]).skew().is_nan());
    assert!(arr(vec![0.1; 6]).kurtosis().is_nan());
    assert!(arr(vec![0.1, 0.1, 0.1])
        .zscore()
        .data()
        .iter()
        .all(|v| v.is_nan()));
}

#[test]
fn data_with_spread_stay_finite() {
    assert!(arr(vec![1.0, 2.0, 3.0, 10.0]).skew().is_finite());
    assert!(arr(vec![1.0, 2.0, 3.0, 10.0, 4.0]).kurtosis().is_finite());
    assert!(arr(vec![1.0, 2.0, 3.0])
        .zscore()
        .data()
        .iter()
        .all(|v| v.is_finite()));
}
