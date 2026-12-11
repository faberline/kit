//! Window functions for spectral analysis.

use std::f64::consts::PI;

/// Hann (Hanning) window.
///
/// # Panics
///
/// Panics with `capacity overflow` if the output would be larger than
/// `isize::MAX` bytes. If the output is smaller than that but the allocator
/// cannot provide the memory, the process aborts instead of panicking.
pub fn hann(n: usize) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / (n - 1) as f64).cos()))
        .collect()
}

/// Hamming window.
///
/// # Panics
///
/// Panics with `capacity overflow` if the output would be larger than
/// `isize::MAX` bytes. If the output is smaller than that but the allocator
/// cannot provide the memory, the process aborts instead of panicking.
pub fn hamming(n: usize) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f64 / (n - 1) as f64).cos())
        .collect()
}

/// Blackman window.
///
/// # Panics
///
/// Panics with `capacity overflow` if the output would be larger than
/// `isize::MAX` bytes. If the output is smaller than that but the allocator
/// cannot provide the memory, the process aborts instead of panicking.
pub fn blackman(n: usize) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|i| {
            let x = 2.0 * PI * i as f64 / (n - 1) as f64;
            0.42 - 0.5 * x.cos() + 0.08 * (2.0 * x).cos()
        })
        .collect()
}

/// Kaiser window.
///
/// `beta` controls the tradeoff between main-lobe width and side-lobe level.
///
/// # Panics
///
/// Panics with `capacity overflow` if the output would be larger than
/// `isize::MAX` bytes. If the output is smaller than that but the allocator
/// cannot provide the memory, the process aborts instead of panicking.
pub fn kaiser(n: usize, beta: f64) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![1.0];
    }
    let i0_beta = bessel_i0(beta);
    (0..n)
        .map(|i| {
            let x = 2.0 * i as f64 / (n - 1) as f64 - 1.0;
            bessel_i0(beta * (1.0 - x * x).sqrt()) / i0_beta
        })
        .collect()
}

/// Modified Bessel function of the first kind, order 0 (series expansion).
///
/// The result is infinite when it overflows `f64`, for |x| above about 713.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let x2 = x * x / 4.0;
    // The terms grow until k is about |x| / 2 and then fall. Sum until a term
    // is below the rounding error. A sum that overflows ends the loop too.
    for k in 1..100_000 {
        term *= x2 / (k as f64 * k as f64);
        sum += term;
        if !sum.is_finite() || term < 1e-17 * sum {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "capacity overflow")]
    fn hann_panics_for_a_length_that_cannot_be_allocated() {
        hann(usize::MAX);
    }

    #[test]
    #[should_panic(expected = "capacity overflow")]
    fn hamming_panics_for_a_length_that_cannot_be_allocated() {
        hamming(usize::MAX);
    }

    #[test]
    #[should_panic(expected = "capacity overflow")]
    fn blackman_panics_for_a_length_that_cannot_be_allocated() {
        blackman(usize::MAX);
    }

    #[test]
    #[should_panic(expected = "capacity overflow")]
    fn kaiser_panics_for_a_length_that_cannot_be_allocated() {
        kaiser(usize::MAX, 5.0);
    }

    #[test]
    fn kaiser_large_beta_matches_exact_series() {
        // Reference: the I0 series summed with 80 decimal places. It agrees
        // with scipy.signal.windows.kaiser(9, beta).
        let cases: [(f64, [f64; 5]); 2] = [
            (
                80.0,
                [
                    4.040112818732364e-34,
                    2.124485461881146e-12,
                    2.380054368310523e-05,
                    0.08012666866498504,
                    1.0,
                ],
            ),
            (
                100.0,
                [
                    9.31314002444635e-43,
                    2.4348297524131967e-15,
                    1.6325887570331622e-06,
                    0.04245798430408745,
                    1.0,
                ],
            ),
        ];
        for (beta, half) in cases {
            let w = kaiser(9, beta);
            for (i, want) in half.iter().enumerate() {
                for got in [w[i], w[8 - i]] {
                    assert!(
                        ((got - want) / want).abs() < 1e-9,
                        "beta {beta} index {i}: got {got}, want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn kaiser_beta_too_large_for_f64_gives_nan_not_a_hang() {
        // I0(1000) overflows, so the window has no finite value.
        assert!(kaiser(5, 1000.0).iter().any(|v| v.is_nan()));
    }

    #[test]
    fn test_hann_symmetry() {
        let w = hann(8);
        assert_eq!(w.len(), 8);
        assert!((w[0] - 0.0).abs() < 1e-10);
        assert!((w[7] - 0.0).abs() < 1e-10);
        // Symmetric
        for i in 0..4 {
            assert!((w[i] - w[7 - i]).abs() < 1e-10);
        }
        // Odd-length: exact peak at center
        let w9 = hann(9);
        assert!((w9[4] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_hamming_bounds() {
        let w = hamming(16);
        for &v in &w {
            assert!((0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn test_blackman_endpoints() {
        let w = blackman(16);
        assert!(w[0].abs() < 1e-10);
        assert!(w[15].abs() < 1e-10);
    }

    #[test]
    fn test_kaiser_unity_center() {
        let w = kaiser(16, 5.0);
        // Kaiser window peaks near center
        let mid = w.len() / 2;
        assert!(w[mid] > 0.9);
    }

    #[test]
    fn empty_window_has_no_samples() {
        assert!(hann(0).is_empty());
        assert!(hamming(0).is_empty());
        assert!(blackman(0).is_empty());
        assert!(kaiser(0, 5.0).is_empty());
    }

    #[test]
    fn one_sample_window_is_one() {
        // numpy.hanning(1), hamming(1), blackman(1) and kaiser(1, beta) are [1.0].
        assert_eq!(hann(1), vec![1.0]);
        assert_eq!(hamming(1), vec![1.0]);
        assert_eq!(blackman(1), vec![1.0]);
        assert_eq!(kaiser(1, 5.0), vec![1.0]);
    }
}
