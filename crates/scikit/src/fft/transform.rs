//! FFT implementation: radix-2 for powers of two, mixed radix for a length with small odd
//! factors, and Bluestein for the other lengths.

use std::f64::consts::PI;

/// A complex number (re, im).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// Creates a complex number from a real part and an imaginary part.
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    /// Returns the complex number `0 + 0i`.
    pub fn zero() -> Self {
        Self { re: 0.0, im: 0.0 }
    }
    /// Returns the magnitude `sqrt(re^2 + im^2)`, as `numpy.abs`.
    ///
    /// The squares do not overflow or underflow, so `1e200 + 0i` has norm `1e200`.
    pub fn norm(&self) -> f64 {
        self.re.hypot(self.im)
    }
    /// Returns the complex conjugate (the imaginary part changes sign).
    pub fn conj(&self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
}

impl std::ops::Add for Complex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl std::ops::Sub for Complex {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl std::ops::Mul for Complex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl std::ops::Mul<f64> for Complex {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}

/// Compute the FFT of a complex signal.
///
/// Powers of two use radix-2 Cooley-Tukey. Other lengths use the exact
/// length-n DFT, so the output has the same length as the input. The time is
/// O(n log n) for each length.
///
/// # Examples
///
/// ```
/// use scikit::fft::{fft, Complex};
///
/// let x: Vec<Complex> = [1.0, 0.0, 0.0, 0.0]
///     .iter()
///     .map(|&v| Complex::new(v, 0.0))
///     .collect();
/// let spectrum = fft(&x);
/// // The transform of a unit impulse is flat.
/// assert_eq!(spectrum.len(), 4);
/// for c in &spectrum {
///     assert!((c.re - 1.0).abs() < 1e-12);
///     assert!(c.im.abs() < 1e-12);
/// }
/// ```
pub fn fft(input: &[Complex]) -> Vec<Complex> {
    let n = input.len();
    if n == 0 {
        return vec![];
    }
    if n.is_power_of_two() {
        let mut data: Vec<Complex> = input.to_vec();
        fft_radix2(&mut data, false);
        data
    } else {
        dft(input, false)
    }
}

/// Compute the inverse FFT. The result is scaled by `1/n`, where `n` is the input length.
pub fn ifft(input: &[Complex]) -> Vec<Complex> {
    let n = input.len();
    if n == 0 {
        return vec![];
    }
    let mut data = if n.is_power_of_two() {
        let mut d: Vec<Complex> = input.to_vec();
        fft_radix2(&mut d, true);
        d
    } else {
        dft(input, true)
    };
    let scale = 1.0 / n as f64;
    data.iter_mut().for_each(|c| {
        c.re *= scale;
        c.im *= scale;
    });
    data
}

/// DFT of exact length `n = input.len()`, not a power of two. No scaling.
///
/// `X[k] = sum_j x[j] * exp(-+2 pi i (j k mod n) / n)`; `inverse` picks `+`. A small odd
/// prime factor `p` splits the sum into `p` transforms of length `n / p`. A length with no
/// such factor takes `bluestein`.
fn dft(input: &[Complex], inverse: bool) -> Vec<Complex> {
    let n = input.len();
    let Some(p) = (3..64).step_by(2).find(|p| n.is_multiple_of(*p)) else {
        return bluestein(input, inverse);
    };
    let m = n / p;
    // parts[r] is the transform of x[r], x[r + p], x[r + 2p], ...
    let parts: Vec<Vec<Complex>> = (0..p)
        .map(|r| {
            let mut part: Vec<Complex> = input.iter().skip(r).step_by(p).copied().collect();
            if m.is_power_of_two() {
                fft_radix2(&mut part, inverse);
                part
            } else {
                dft(&part, inverse)
            }
        })
        .collect();
    let roots: Vec<Complex> = (0..n).map(|k| root_of_unity(k, n, inverse)).collect();
    (0..n)
        .map(|k| {
            let mut root = 0;
            let mut acc = Complex::zero();
            for part in &parts {
                acc = acc + part[k % m] * roots[root];
                root = (root + k) % n;
            }
            acc
        })
        .collect()
}

/// FFT of a real-valued signal. Returns N/2+1 complex values.
pub fn rfft(input: &[f64]) -> Vec<Complex> {
    if input.is_empty() {
        return vec![];
    }
    let complex_input: Vec<Complex> = input.iter().map(|&v| Complex::new(v, 0.0)).collect();
    let full = fft(&complex_input);
    let n = input.len();
    full[..n / 2 + 1].to_vec()
}

/// Inverse FFT for real-valued signals (from rfft output).
///
/// `n` is the original signal length.
///
/// # Panics
///
/// Panics with `capacity overflow` if the output or a working buffer would be
/// larger than `isize::MAX` bytes. If all buffers are smaller than that but
/// the allocator cannot provide the memory, the process aborts instead of
/// panicking.
pub fn irfft(input: &[Complex], n: usize) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    // Bins 0..=n/2 come from input (zero when missing); the rest mirror them.
    let half = n / 2 + 1;
    let mut full = vec![Complex::zero(); n];
    let m = half.min(input.len()).min(n);
    full[..m].copy_from_slice(&input[..m]);
    for k in half..n {
        // n - k < half, so this bin is already set.
        full[k] = full[n - k].conj();
    }
    ifft(&full).iter().map(|c| c.re).collect()
}

/// Return the DFT sample frequencies.
///
/// `n` = window length, `d` = sample spacing.
///
/// # Panics
///
/// Panics with `capacity overflow` if the output would be larger than
/// `isize::MAX` bytes. If the output is smaller than that but the allocator
/// cannot provide the memory, the process aborts instead of panicking.
pub fn fftfreq(n: usize, d: f64) -> Vec<f64> {
    let mut freqs = Vec::with_capacity(n);
    let val = 1.0 / (n as f64 * d);
    let half = n.div_ceil(2);
    for i in 0..half {
        freqs.push(i as f64 * val);
    }
    for i in half..n {
        freqs.push((i as f64 - n as f64) * val);
    }
    freqs
}

/// Return the positive DFT sample frequencies (for rfft).
///
/// `n = 0` gives an empty vector, as `rfft(&[])` does.
///
/// # Panics
///
/// Panics with `capacity overflow` if the output would be larger than
/// `isize::MAX` bytes. If the output is smaller than that but the allocator
/// cannot provide the memory, the process aborts instead of panicking.
pub fn rfftfreq(n: usize, d: f64) -> Vec<f64> {
    let val = 1.0 / (n as f64 * d);
    (0..n.min(n / 2 + 1)).map(|i| i as f64 * val).collect()
}

/// In-place radix-2 FFT (Cooley-Tukey). Length must be a power of 2.
fn fft_radix2(data: &mut [Complex], inverse: bool) {
    let n = data.len();
    if n <= 1 {
        return;
    }
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            data.swap(i, j);
        }
    }

    // The roots of unity come from one table. A product of `w` in a loop would add a
    // rounding error in each step.
    let roots: Vec<Complex> = (0..n / 2).map(|k| root_of_unity(k, n, inverse)).collect();

    // Butterfly passes
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let stride = n / len;
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let u = data[start + k];
                let t = roots[k * stride] * data[start + k + half];
                data[start + k] = u + t;
                data[start + k + half] = u - t;
            }
        }
        len <<= 1;
    }
}

/// `exp(-2 pi i k / n)` for `k < n`, or its conjugate for the inverse transform.
fn root_of_unity(k: usize, n: usize, inverse: bool) -> Complex {
    let sign = if inverse { 1.0 } else { -1.0 };
    let angle = sign * 2.0 * PI * k as f64 / n as f64;
    Complex::new(angle.cos(), angle.sin())
}

/// DFT of any length `n >= 1` in O(n log n), as a convolution (Bluestein). No scaling.
///
/// `j * k = (j^2 + k^2 - (k - j)^2) / 2`, so with `w[j] = exp(-+pi i j^2 / n)` the sum is
/// `X[k] = w[k] * sum_j (x[j] * w[j]) * conj(w[k - j])`.
fn bluestein(input: &[Complex], inverse: bool) -> Vec<Complex> {
    let n = input.len();
    // j^2 modulo 2n, one step at a time, so the square does not overflow.
    let mut square = 0;
    let chirp: Vec<Complex> = (0..n)
        .map(|j| {
            let w = root_of_unity(square, 2 * n, inverse);
            square = (square + 2 * j + 1) % (2 * n);
            w
        })
        .collect();

    let m = (2 * n - 1).next_power_of_two();
    let mut a = vec![Complex::zero(); m];
    let mut b = vec![Complex::zero(); m];
    for (j, (&x, &w)) in input.iter().zip(&chirp).enumerate() {
        a[j] = x * w;
        b[j] = w.conj();
        // The index k - j can be negative: it wraps to the end.
        b[(m - j) % m] = w.conj();
    }
    fft_radix2(&mut a, false);
    fft_radix2(&mut b, false);
    for (x, y) in a.iter_mut().zip(&b) {
        *x = *x * *y;
    }
    fft_radix2(&mut a, true);
    let scale = 1.0 / m as f64;
    let mut out: Vec<Complex> = a.iter().zip(&chirp).map(|(&x, &w)| x * w * scale).collect();
    if input.iter().all(|x| x.im == 0.0) {
        // The transform of a real signal is symmetric, and bin 0 is real. Remove the rounding.
        out[0].im = 0.0;
        for k in 1..=n / 2 {
            out[k] = (out[k] + out[n - k].conj()) * 0.5;
            out[n - k] = out[k].conj();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "capacity overflow")]
    fn irfft_panics_for_a_length_that_cannot_be_allocated() {
        irfft(&[], usize::MAX);
    }

    #[test]
    #[should_panic(expected = "capacity overflow")]
    fn fftfreq_panics_for_a_length_that_cannot_be_allocated() {
        fftfreq(usize::MAX, 1.0);
    }

    #[test]
    #[should_panic(expected = "capacity overflow")]
    fn rfftfreq_panics_for_a_length_that_cannot_be_allocated() {
        rfftfreq(usize::MAX, 1.0);
    }

    #[test]
    fn norm_does_not_overflow_or_underflow() {
        assert_eq!(Complex::new(1e200, 0.0).norm(), 1e200);
        assert_eq!(Complex::new(0.0, 1e-200).norm(), 1e-200);
        assert_eq!(Complex::new(3.0, 4.0).norm(), 5.0);
    }

    #[test]
    fn test_fft_ifft_roundtrip() {
        let signal: Vec<Complex> = (0..8)
            .map(|i| Complex::new((i as f64 * 0.5).sin(), 0.0))
            .collect();
        let spectrum = fft(&signal);
        let recovered = ifft(&spectrum);
        for (a, b) in signal.iter().zip(recovered.iter()) {
            assert!((a.re - b.re).abs() < 1e-10);
            assert!((a.im - b.im).abs() < 1e-10);
        }
    }

    #[test]
    fn test_fft_dc_signal() {
        // Constant signal: FFT should have DC component = N, rest zero
        let signal: Vec<Complex> = vec![Complex::new(3.0, 0.0); 4];
        let spectrum = fft(&signal);
        assert!((spectrum[0].re - 12.0).abs() < 1e-10); // 3*4 = 12
        for c in &spectrum[1..] {
            assert!(c.norm() < 1e-10);
        }
    }

    #[test]
    fn test_rfft_sine() {
        let n = 16;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * i as f64 / n as f64).sin())
            .collect();
        let spectrum = rfft(&signal);
        // Fundamental frequency at bin 1 should be dominant
        let magnitudes: Vec<f64> = spectrum.iter().map(|c| c.norm()).collect();
        assert!(magnitudes[1] > magnitudes[0]);
        assert!(magnitudes[1] > magnitudes[2]);
    }

    #[test]
    fn test_fftfreq() {
        let freqs = fftfreq(8, 1.0);
        assert_eq!(freqs.len(), 8);
        assert!((freqs[0] - 0.0).abs() < 1e-10);
        assert!((freqs[1] - 0.125).abs() < 1e-10);
    }

    #[test]
    fn test_rfftfreq() {
        let freqs = rfftfreq(8, 1.0);
        assert_eq!(freqs.len(), 5); // N/2+1
        assert!((freqs[0] - 0.0).abs() < 1e-10);
        assert!((freqs[4] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_rfft_irfft_roundtrip() {
        let signal: Vec<f64> = (0..16)
            .map(|i| (0.3 * i as f64).sin() + 0.5 * (0.7 * i as f64).cos())
            .collect();
        let spectrum = rfft(&signal);
        let recovered = irfft(&spectrum, signal.len());
        for (a, b) in signal.iter().zip(recovered.iter()) {
            assert!((a - b).abs() < 1e-8, "diff: {}", (a - b).abs());
        }
    }

    #[test]
    fn test_fft_empty() {
        assert!(fft(&[]).is_empty());
        assert!(ifft(&[]).is_empty());
    }

    #[test]
    fn test_complex_scalar_multiplication_scales_both_parts() {
        let z = Complex::new(1.5, -2.0) * 2.0;
        assert_eq!(z.re, 3.0);
        assert_eq!(z.im, -4.0);
    }

    #[test]
    fn rfft_of_an_empty_slice_is_empty() {
        assert!(rfft(&[]).is_empty());
    }

    #[test]
    fn test_rfftfreq_zero_length_is_empty() {
        assert!(rfftfreq(0, 1.0).is_empty());
        assert_eq!(rfftfreq(0, 1.0).len(), rfft(&[]).len());
        assert_eq!(rfftfreq(1, 1.0), vec![0.0]);
    }

    /// The largest error of the transform of `exp(2 pi i f j / n)`, which is `n` in bin `f`
    /// and 0 in the other bins, relative to `n`.
    fn tone_error(n: usize, f: usize) -> f64 {
        let tone: Vec<Complex> = (0..n).map(|j| root_of_unity(j * f % n, n, true)).collect();
        let spectrum = fft(&tone);
        assert_eq!(spectrum.len(), n);
        let error = |(k, c): (usize, &Complex)| {
            let want = if k == f { n as f64 } else { 0.0 };
            (*c - Complex::new(want, 0.0)).norm() / n as f64
        };
        spectrum.iter().enumerate().map(error).fold(0.0, f64::max)
    }

    /// The error does not grow with the length, for each kind of length (#1651).
    #[test]
    fn a_tone_is_one_bin_for_each_length() {
        for n in [
            1,
            2,
            3,
            63,
            64,
            65,
            97,
            100,
            1000,
            1009,
            44_100,
            1 << 16,
            100_003,
        ] {
            let error = tone_error(n, n / 3);
            assert!(error < 4e-15, "{n}: {error:e}");
        }
    }

    /// Bin 0 of a real signal is real, and the spectrum is symmetric, for each algorithm.
    #[test]
    fn the_spectrum_of_a_real_signal_is_symmetric() {
        for n in [67, 134, 1009] {
            let x: Vec<Complex> = (0..n)
                .map(|j| Complex::new((j as f64 * 1.3).sin() * 1e3 + 5.0, 0.0))
                .collect();
            let y = fft(&x);
            assert_eq!(y[0].im, 0.0, "{n}");
            for k in 1..n {
                assert_eq!(y[k], y[n - k].conj(), "{n} {k}");
            }
        }
    }

    #[test]
    fn a_length_that_is_not_a_power_of_two_round_trips() {
        for n in [3, 64, 65, 77, 1001, 50_021] {
            let x: Vec<Complex> = (0..n)
                .map(|j| Complex::new((j as f64).sin(), (j as f64 * 0.7).cos()))
                .collect();
            let back = ifft(&fft(&x));
            let error = back.iter().zip(&x).map(|(a, b)| (*a - *b).norm());
            assert!(error.fold(0.0, f64::max) < 1e-13, "{n}");
        }
    }
}
