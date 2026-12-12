//! Random number generation with a small PCG-style generator.
//!
//! Provides random distributions: uniform, normal, binomial, poisson.
//! Its streams differ from NumPy's. Supports seed-based reproducibility.

use super::error::{ArrayError, Result};
use super::ndarray::{try_vec_with_capacity, NdArray};
use super::shape::Shape;
use std::f64::consts::PI;

/// A small PCG-style generator. Its streams are not the same as NumPy `PCG64`.
///
/// The generator is a linear congruential generator with a 128-bit state and
/// the 64-bit PCG multiplier. Its output is the XSH-RR function of PCG32 on
/// the state, which gives 32 bits. Two calls make one 64-bit value. It is not
/// PCG32 and it does not reproduce the PCG32 reference streams.
#[derive(Debug, Clone)]
pub struct KitRng {
    state: u128,
    inc: u128,
}

/// Natural log of the gamma function for `x >= 1`: a Stirling series, with
/// a shift up for `x < 7` (the method of NumPy `loggam`). Only the tests use it, as
/// the reference for `stirling_tail`.
#[cfg(test)]
fn ln_gamma(x: f64) -> f64 {
    const A: [f64; 10] = [
        8.333333333333333e-02,
        -2.777777777777778e-03,
        7.936507936507937e-04,
        -5.952380952380952e-04,
        8.417508417508418e-04,
        -1.917526917526918e-03,
        6.410_256_410_256_41e-3,
        -2.955065359477124e-02,
        1.796443723688307e-01,
        -1.39243221690590e+00,
    ];
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    let n = if x < 7.0 { (7.0 - x).floor() } else { 0.0 };
    let mut x0 = x + n;
    let x2 = 1.0 / (x0 * x0);
    let mut series = A[9];
    for &c in A[..9].iter().rev() {
        series = series * x2 + c;
    }
    let mut gl = series / x0 + 0.5 * (2.0 * PI).ln() + (x0 - 0.5) * x0.ln() - x0;
    let mut i = 0.0;
    while i < n {
        gl -= (x0 - 1.0).ln();
        x0 -= 1.0;
        i += 1.0;
    }
    gl
}

/// The tail of Stirling's formula: `ln(x!)` minus
/// `(x + 0.5) * ln(x + 1) - (x + 1) + 0.5 * ln(2 * pi)`, for an integer `x >= 0`.
fn stirling_tail(x: f64) -> f64 {
    const TABLE: [f64; 10] = [
        0.081_061_466_795_327_26,
        0.041_340_695_955_409_29,
        0.027_677_925_684_998_34,
        0.020_790_672_103_765_09,
        0.016_644_691_189_821_19,
        0.013_876_128_823_070_75,
        0.011_896_709_945_891_77,
        0.010_411_265_261_972_09,
        0.009_255_462_182_712_733,
        0.008_330_563_433_362_87,
    ];
    if x <= 9.0 {
        return TABLE[x as usize];
    }
    let t = 1.0 / (x + 1.0);
    let t2 = t * t;
    (1.0 / 12.0 - (1.0 / 360.0 - t2 / 1260.0) * t2) * t
}

/// The output function of SplitMix64: a bijection that changes about half of the bits
/// of the result when one bit of `x` changes.
fn mix64(x: u64) -> u64 {
    let x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl KitRng {
    /// Default multiplier for PCG.
    const MULTIPLIER: u128 = 6364136223846793005;

    /// Create a new generator with the given seed. It is stream 0 of [`Self::with_stream`].
    pub fn new(seed: u64) -> Self {
        Self::with_stream(seed, 0)
    }

    /// Create with both seed and stream (increment).
    ///
    /// Each pair of a seed and a stream gives its own sequence. The seed and the stream
    /// go through a mixing function first, so near values, such as 1 and 2, do not give
    /// related sequences.
    pub fn with_stream(seed: u64, stream: u64) -> Self {
        let high = mix64(seed);
        // Not symmetric: (seed 0, stream 3) and (seed 3, stream 0) need other low bits.
        let low = mix64(high.wrapping_add(stream));
        KitRng {
            state: (high as u128) << 64 | low as u128,
            inc: (mix64(stream) as u128) << 1 | 1, // Must be odd
        }
    }

    /// Advance internal state.
    fn advance(&mut self) {
        self.state = self
            .state
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(self.inc);
    }

    /// Generate a raw 32-bit random value.
    fn next_u32(&mut self) -> u32 {
        let old_state = self.state;
        self.advance();

        // XSH-RR output function
        let xorshifted = (((old_state >> 18) ^ old_state) >> 27) as u32;
        let rot = (old_state >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Generate a 64-bit random value.
    pub fn next_u64(&mut self) -> u64 {
        let hi = self.next_u32() as u64;
        let lo = self.next_u32() as u64;
        (hi << 32) | lo
    }

    /// Generate a uniform f64 in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        let val = self.next_u64();
        // Use 53 bits of randomness for full f64 precision
        (val >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Generate a uniform f64 in [low, high).
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }

    /// Generate a standard normal (Gaussian) random value using Box-Muller.
    pub fn normal_standard(&mut self) -> f64 {
        loop {
            let u1 = self.next_f64();
            let u2 = self.next_f64();
            if u1 > 0.0 {
                let r = (-2.0 * u1.ln()).sqrt();
                return r * (2.0 * PI * u2).cos();
            }
        }
    }

    /// Generate a normal (Gaussian) random value.
    pub fn normal(&mut self, mean: f64, std: f64) -> f64 {
        mean + std * self.normal_standard()
    }

    /// A value in `0..range`, each with the same probability. `range` is not 0.
    fn below(&mut self, range: u64) -> u64 {
        // The last `2^64 % range` values would make the first ones more likely.
        let excess = (u64::MAX % range + 1) % range;
        loop {
            let value = self.next_u64();
            if value <= u64::MAX - excess {
                return value % range;
            }
        }
    }

    /// Generate a random integer in [low, high).
    ///
    /// An empty range (`low >= high`) is not an error, unlike in NumPy: the result is `low`,
    /// which is not less than `high`. Check the range first when it comes from data.
    pub fn randint(&mut self, low: i64, high: i64) -> i64 {
        if low >= high {
            return low;
        }
        // Wrapping math keeps ranges wider than i64::MAX in bounds.
        let range = high.wrapping_sub(low) as u64;
        low.wrapping_add(self.below(range) as i64)
    }

    /// Generate a Bernoulli trial (true with probability p).
    pub fn bernoulli(&mut self, p: f64) -> bool {
        self.next_f64() < p
    }

    /// Generate a binomial random variable: number of successes in n trials.
    ///
    /// A `p` that is NaN or at most 0 gives 0. A `p` of 1 or more gives `n`.
    ///
    /// The cost does not depend on `n`: a small mean `n * min(p, 1 - p)` takes a
    /// short waiting-time loop, and a large mean takes BTRS (Hormann 1993). The
    /// draw uses `f64` arithmetic and is exact for `n` up to 2^53, up to the
    /// rounding of the Stirling series. The acceptance step has no large terms that
    /// cancel, so the moments hold for a huge `n` too. A larger `n` does not fit an
    /// `f64`: the draw is then
    /// approximate, and it never exceeds `n`.
    pub fn binomial(&mut self, n: u64, p: f64) -> u64 {
        if p.is_nan() || p <= 0.0 {
            return 0;
        }
        if p >= 1.0 {
            return n;
        }

        // For small n, direct simulation
        if n <= 30 {
            let mut count = 0u64;
            for _ in 0..n {
                if self.bernoulli(p) {
                    count += 1;
                }
            }
            return count;
        }

        // Work with q = min(p, 1 - p) so that the count is the smaller side.
        let flip = p > 0.5;
        let q = if flip { 1.0 - p } else { p };
        let n_f = n as f64;
        let successes = if n_f * q >= 10.0 {
            // A large mean: BTRS, a draw in constant time.
            self.binomial_btrs(n, q)
        } else {
            // A small mean: count the successes with geometric gaps (the
            // waiting-time method). Cost: O(n * q), under 10 steps.
            let log_fail = (-q).ln_1p(); // ln(1 - q), negative
            let mut position = 0.0_f64;
            let mut successes = 0u64;
            loop {
                let mut u = self.next_f64();
                while u <= 0.0 {
                    u = self.next_f64();
                }
                position += (u.ln() / log_fail).floor() + 1.0;
                if position > n_f {
                    break;
                }
                successes += 1;
            }
            successes
        };
        if flip {
            n - successes
        } else {
            successes
        }
    }

    /// BTRS, the transformed rejection method of Hormann (1993), for
    /// `n * q >= 10` and `q <= 0.5`. The cost does not depend on `n`.
    fn binomial_btrs(&mut self, n: u64, q: f64) -> u64 {
        let n_f = n as f64;
        let spq = (n_f * q * (1.0 - q)).sqrt();
        let b = 1.15 + 2.53 * spq;
        let a = -0.0873 + 0.0248 * b + 0.01 * q;
        let c = n_f * q + 0.5;
        let vr = 0.92 - 4.2 / b;
        let alpha = (2.83 + 5.1 / b) * spq;
        let m = ((n_f + 1.0) * q).floor();
        // q * (n + 2) as a sum of two parts, so that `j - q * (n + 2)` is exact enough.
        let n2 = n_f + 2.0;
        let q_n2 = q * n2;
        let q_n2_err = q.mul_add(n2, -q_n2);
        let offset = |j: f64| (j - q_n2) - q_n2_err;
        let tail_m = stirling_tail(m) + stirling_tail(n_f - m);
        loop {
            let u = self.next_f64() - 0.5;
            let v = self.next_f64();
            let us = 0.5 - u.abs();
            let k = ((2.0 * a / us + b) * u + c).floor();
            if k < 0.0 || k > n_f {
                continue;
            }
            if us >= 0.07 && v <= vr {
                // n as f64 can round up above n when n is above 2^53.
                return (k as u64).min(n);
            }
            let v = (v * alpha / (a / (us * us) + b)).ln();
            // ln(p(k) / p(m)) in a form with no large terms that cancel (as in
            // TensorFlow Probability and JAX): Stirling's formula with its tail,
            // and `ln_1p` for the ratios that are close to 1.
            let n_m = n_f - m + 1.0;
            let n_k = n_f - k + 1.0;
            let bound = (m + 0.5) * (offset(m + 1.0) / (q * n_m)).ln_1p()
                + (n_f + 1.0) * ((k - m) / n_k).ln_1p()
                + (k + 0.5) * (-offset(k + 1.0) / ((1.0 - q) * (k + 1.0))).ln_1p()
                + tail_m
                - stirling_tail(k)
                - stirling_tail(n_f - k);
            if v <= bound {
                return (k as u64).min(n);
            }
        }
    }

    /// Generate a Poisson random variable with given mean (lambda).
    ///
    /// A `lambda` that is NaN or at most 0 gives 0. An infinite `lambda` gives `u64::MAX`.
    /// The draw is exact for a `lambda` up to 2^53 (PTRS, as in NumPy). For a larger finite
    /// `lambda` the draw is approximate and stays near `lambda`. A draw above `u64::MAX`
    /// saturates to `u64::MAX`.
    pub fn poisson(&mut self, lambda: f64) -> u64 {
        if lambda.is_nan() || lambda <= 0.0 {
            return 0;
        }

        // For small lambda, use Knuth's algorithm
        if lambda < 30.0 {
            let l = (-lambda).exp();
            let mut k = 0u64;
            let mut p = 1.0;
            loop {
                k += 1;
                p *= self.next_f64();
                if p <= l {
                    return k - 1;
                }
            }
        }

        if lambda.is_infinite() {
            return u64::MAX;
        }

        // For larger lambda, use the PTRS algorithm (Hormann 1993), which is
        // exact and is the algorithm of NumPy.
        let slam = lambda.sqrt();
        let b = 0.931 + 2.53 * slam;
        let a = -0.059 + 0.02483 * b;
        let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
        let vr = 0.9277 - 3.6224 / (b - 2.0);
        loop {
            let u = self.next_f64() - 0.5;
            let v = self.next_f64();
            let us = 0.5 - u.abs();
            let k = ((2.0 * a / us + b) * u + lambda + 0.43).floor();
            if us >= 0.07 && v <= vr {
                return k as u64;
            }
            if k < 0.0 || (us < 0.013 && v > us) {
                continue;
            }
            // ln p(k) as a sum of small terms: `-lambda + k * ln(lambda) - ln(k!)` loses
            // all digits for a huge lambda, where each term is near 1e17.
            let d = k + 1.0 - lambda;
            let ln_pmf = k * (-d / (k + 1.0)).ln_1p() + d
                - 0.5 * (k + 1.0).ln()
                - 0.5 * (2.0 * PI).ln()
                - stirling_tail(k);
            if v.ln() + inv_alpha.ln() - (a / (us * us) + b).ln() <= ln_pmf {
                return k as u64;
            }
        }
    }

    /// Choose a random element index from 0..n.
    pub fn choice(&mut self, n: usize) -> Result<usize> {
        if n == 0 {
            return Err(ArrayError::InvalidOperation(
                "choice from an empty range".into(),
            ));
        }
        Ok(self.below(n as u64) as usize)
    }

    /// Shuffle a mutable slice in-place (Fisher-Yates).
    pub fn shuffle<T>(&mut self, data: &mut [T]) {
        let n = data.len();
        for i in (1..n).rev() {
            let j = self.choice(i + 1).expect("i + 1 is never 0");
            data.swap(i, j);
        }
    }
}

/// Extension trait for generating random arrays.
///
/// # Panics
///
/// Each method panics, with a message that starts with its name, if the shape
/// is too large to allocate.
pub trait RandomExt {
    /// Create an array of uniform random values in [0, 1).
    fn rand_uniform(rng: &mut KitRng, shape: impl Into<Shape>) -> NdArray<f64>;

    /// Create an array of normal random values.
    fn rand_normal(rng: &mut KitRng, mean: f64, std: f64, shape: impl Into<Shape>) -> NdArray<f64>;

    /// Create an array of random integers in [low, high). If `low >= high`, each value is
    /// `low`, as for [`KitRng::randint`].
    fn rand_int(rng: &mut KitRng, low: i64, high: i64, shape: impl Into<Shape>) -> NdArray<f64>;

    /// Create an array of random binomial samples.
    fn rand_binomial(rng: &mut KitRng, n: u64, p: f64, shape: impl Into<Shape>) -> NdArray<f64>;

    /// Create an array of random Poisson samples.
    fn rand_poisson(rng: &mut KitRng, lambda: f64, shape: impl Into<Shape>) -> NdArray<f64>;
}

/// Fill a new array of the given shape with values from `next`.
///
/// Panics with `"<name>: ..."` if the shape is too large to allocate.
fn rand_fill(name: &str, shape: Shape, mut next: impl FnMut() -> f64) -> NdArray<f64> {
    let size = shape.size();
    let mut data =
        try_vec_with_capacity::<f64>(shape.dims()).unwrap_or_else(|e| panic!("{name}: {e}"));
    data.extend((0..size).map(|_| next()));
    NdArray { data, shape }
}

impl RandomExt for NdArray<f64> {
    fn rand_uniform(rng: &mut KitRng, shape: impl Into<Shape>) -> NdArray<f64> {
        rand_fill("rand_uniform", shape.into(), || rng.next_f64())
    }

    fn rand_normal(rng: &mut KitRng, mean: f64, std: f64, shape: impl Into<Shape>) -> NdArray<f64> {
        rand_fill("rand_normal", shape.into(), || rng.normal(mean, std))
    }

    fn rand_int(rng: &mut KitRng, low: i64, high: i64, shape: impl Into<Shape>) -> NdArray<f64> {
        rand_fill("rand_int", shape.into(), || rng.randint(low, high) as f64)
    }

    fn rand_binomial(rng: &mut KitRng, n: u64, p: f64, shape: impl Into<Shape>) -> NdArray<f64> {
        rand_fill("rand_binomial", shape.into(), || rng.binomial(n, p) as f64)
    }

    fn rand_poisson(rng: &mut KitRng, lambda: f64, shape: impl Into<Shape>) -> NdArray<f64> {
        rand_fill("rand_poisson", shape.into(), || rng.poisson(lambda) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The correlation of two sequences of uniform values, in standard errors.
    fn z_score(a: &[f64], b: &[f64]) -> f64 {
        let sum: f64 = a.iter().zip(b).map(|(x, y)| (x - 0.5) * (y - 0.5)).sum();
        12.0 * sum / (a.len() as f64).sqrt()
    }

    fn draws(mut rng: KitRng) -> Vec<f64> {
        (0..20_000).map(|_| rng.next_f64()).collect()
    }

    #[test]
    fn the_first_value_depends_on_the_seed_and_on_the_stream() {
        let first = |seed, stream| KitRng::with_stream(seed, stream).next_f64();
        for make in [|k| (42, k), |k| (k, 0), |k| (k, k), |k| (0, k)] {
            let mut values: Vec<f64> = (0..1000).map(make).map(|(s, t)| first(s, t)).collect();
            let mean = values.iter().sum::<f64>() / 1000.0;
            assert!((mean - 0.5).abs() < 0.04, "mean {mean}");
            values.sort_by(f64::total_cmp);
            // 1000 uniform values: the chance of a gap under 1e-9 is 0.1 %.
            assert!(values.windows(2).all(|w| w[1] - w[0] > 1e-9));
        }
        for k in 1..1000 {
            assert!((first(0, k) - first(k, 0)).abs() > 1e-5, "{k}");
        }
        assert_eq!(first(7, 0), KitRng::new(7).next_f64());
    }

    #[test]
    fn seeds_and_streams_that_differ_in_one_bit_are_not_related() {
        let base = draws(KitRng::with_stream(1, 1));
        for bit in 0..64 {
            let seed = draws(KitRng::with_stream(1 ^ (1 << bit), 1));
            let stream = draws(KitRng::with_stream(1, 1 ^ (1 << bit)));
            for other in [seed, stream] {
                let z = z_score(&base, &other);
                assert!(z.abs() < 4.5, "bit {bit}: {z}");
            }
        }
    }

    #[test]
    fn randint_is_uniform_for_a_range_that_does_not_divide_2_pow_64() {
        // 3 * 2^62 values. Without a rejection, the first quarter of 2^64 comes twice as often:
        // half of the draws in place of a third.
        let mut rng = KitRng::new(5);
        let low = i64::MIN;
        let third = low + (1 << 62);
        let n = 30_000;
        let count = (0..n).filter(|_| rng.randint(low, 1 << 62) < third).count();
        let share = count as f64 / n as f64;
        assert!((share - 1.0 / 3.0).abs() < 0.015, "{share}");
        // Each value of a small range, and a range of one value.
        let seen: std::collections::BTreeSet<i64> = (0..200).map(|_| rng.randint(-2, 3)).collect();
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), [-2, -1, 0, 1, 2]);
        assert_eq!(rng.randint(9, 10), 9);
    }

    #[test]
    fn test_kitrng_reproducibility() {
        let mut rng1 = KitRng::new(42);
        let mut rng2 = KitRng::new(42);

        for _ in 0..100 {
            assert_eq!(rng1.next_u64(), rng2.next_u64());
        }
    }

    #[test]
    fn test_kitrng_different_seeds() {
        let mut rng1 = KitRng::new(42);
        let mut rng2 = KitRng::new(123);

        let differs = (0..10).any(|_| rng1.next_u64() != rng2.next_u64());
        assert!(
            differs,
            "different seeds should produce different sequences"
        );
    }

    #[test]
    fn normal_standard_retries_when_first_uniform_is_zero() {
        // With state 0 and inc 1 the first output of next_f64 is exactly 0.0.
        let mut rng = KitRng { state: 0, inc: 1 };
        assert_eq!(rng.next_f64(), 0.0);

        let mut rng = KitRng { state: 0, inc: 1 };
        let value = rng.normal_standard();
        assert!(value.is_finite());
    }

    #[test]
    fn binomial_retries_when_waiting_time_uniform_is_zero() {
        // n above 30 with a mean under 10 takes the waiting-time method; its first
        // uniform is 0.0.
        let mut rng = KitRng { state: 0, inc: 1 };
        let value = rng.binomial(40, 0.2);
        assert!(value <= 40);
    }

    #[test]
    fn test_uniform_range() {
        let mut rng = KitRng::new(42);
        for _ in 0..1000 {
            let val = rng.next_f64();
            assert!((0.0..1.0).contains(&val), "out of range: {}", val);
        }
    }

    #[test]
    fn test_uniform_custom_range() {
        let mut rng = KitRng::new(42);
        for _ in 0..1000 {
            let val = rng.uniform(5.0, 10.0);
            assert!((5.0..10.0).contains(&val), "out of range: {}", val);
        }
    }

    #[test]
    fn test_normal_distribution() {
        let mut rng = KitRng::new(42);
        let n = 10000;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;

        for _ in 0..n {
            let val = rng.normal_standard();
            sum += val;
            sum_sq += val * val;
        }

        let mean = sum / n as f64;
        let variance = sum_sq / n as f64 - mean * mean;

        assert!(mean.abs() < 0.1, "mean should be near 0, got {}", mean);
        assert!(
            (variance - 1.0).abs() < 0.2,
            "variance should be near 1, got {}",
            variance
        );
    }

    #[test]
    fn test_randint() {
        let mut rng = KitRng::new(42);
        for _ in 0..1000 {
            let val = rng.randint(0, 10);
            assert!((0..10).contains(&val), "out of range: {}", val);
        }
    }

    #[test]
    fn test_binomial() {
        let mut rng = KitRng::new(42);
        let n = 10u64;
        for _ in 0..100 {
            let val = rng.binomial(n, 0.5);
            assert!(val <= n, "binomial result {} > n {}", val, n);
        }
    }

    #[test]
    fn test_poisson() {
        let mut rng = KitRng::new(42);
        let n = 10000;
        let lambda = 5.0;
        let mut sum = 0u64;

        for _ in 0..n {
            sum += rng.poisson(lambda);
        }

        let mean = sum as f64 / n as f64;
        assert!(
            (mean - lambda).abs() < 0.5,
            "poisson mean {} far from {}",
            mean,
            lambda
        );
    }

    #[test]
    fn test_rand_uniform_array() {
        let mut rng = KitRng::new(42);
        let arr = NdArray::rand_uniform(&mut rng, vec![3, 4]);
        assert_eq!(arr.dims(), &[3, 4]);
        assert_eq!(arr.size(), 12);
        for &val in arr.data() {
            assert!((0.0..1.0).contains(&val));
        }
    }

    #[test]
    fn test_rand_normal_array() {
        let mut rng = KitRng::new(42);
        let arr = NdArray::rand_normal(&mut rng, 0.0, 1.0, vec![100]);
        assert_eq!(arr.size(), 100);
    }

    #[test]
    fn test_shuffle() {
        let mut rng = KitRng::new(42);
        let mut data = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let original = data.clone();
        rng.shuffle(&mut data);
        // Very unlikely to remain the same
        assert_ne!(data, original, "shuffle should change order");
        // But must contain same elements
        let mut sorted = data.clone();
        sorted.sort();
        assert_eq!(sorted, original);
    }

    #[test]
    fn stirling_tail_matches_ln_gamma() {
        for x in 0..60 {
            let x = x as f64;
            let stirling = (x + 0.5) * (x + 1.0).ln() - (x + 1.0) + 0.5 * (2.0 * PI).ln();
            let want = ln_gamma(x + 1.0) - stirling;
            assert!((stirling_tail(x) - want).abs() < 1e-10);
        }
    }

    #[test]
    fn binomial_covers_the_edge_probabilities_and_the_flip() {
        let mut rng = KitRng::new(7);
        assert_eq!(rng.binomial(40, 0.0), 0);
        assert_eq!(rng.binomial(40, 1.0), 40);
        // p above 0.5 counts the failures and returns n minus them
        let value = rng.binomial(1000, 0.99);
        assert!((950..=1000).contains(&value), "{value}");
    }

    #[test]
    fn ln_gamma_matches_known_values() {
        // ln Gamma(n) = ln((n-1)!)
        assert_eq!(ln_gamma(1.0), 0.0);
        assert_eq!(ln_gamma(2.0), 0.0);
        assert!((ln_gamma(5.0) - 24.0_f64.ln()).abs() < 1e-12);
        assert!((ln_gamma(10.0) - 362880.0_f64.ln()).abs() < 1e-12);
        assert!((ln_gamma(31.0) - 2.6525285981219107e32_f64.ln()).abs() < 1e-12);
    }
}
