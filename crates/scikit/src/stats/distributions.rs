//! Probability distributions (scipy.stats equivalent).
//!
//! Implements continuous and discrete distributions with PDF, CDF, and sampling.

use std::f64::consts::PI;

/// Trait for continuous probability distributions.
pub trait ContinuousDistribution {
    /// Probability density function at x.
    fn pdf(&self, x: f64) -> f64;

    /// Cumulative distribution function at x.
    fn cdf(&self, x: f64) -> f64;

    /// Mean of the distribution.
    fn mean(&self) -> f64;

    /// Variance of the distribution.
    fn variance(&self) -> f64;

    /// Standard deviation.
    fn std(&self) -> f64 {
        self.variance().sqrt()
    }
}

/// Trait for discrete probability distributions.
pub trait DiscreteDistribution {
    /// Probability mass function at k.
    fn pmf(&self, k: u64) -> f64;

    /// Cumulative distribution function at k.
    fn cdf(&self, k: u64) -> f64;

    /// Mean of the distribution.
    fn mean(&self) -> f64;

    /// Variance of the distribution.
    fn variance(&self) -> f64;
}

// ============================================================================
// Continuous Distributions
// ============================================================================

/// Normal (Gaussian) distribution.
#[derive(Debug, Clone, Copy)]
pub struct Normal {
    /// Mean (μ).
    pub mu: f64,
    /// Standard deviation (σ).
    pub sigma: f64,
}

impl Normal {
    /// Create a new normal distribution.
    ///
    /// # Panics
    ///
    /// Panics if `sigma` is not positive (this includes NaN).
    pub fn new(mu: f64, sigma: f64) -> Self {
        assert!(sigma > 0.0, "sigma must be positive");
        Self { mu, sigma }
    }

    /// Standard normal distribution N(0, 1).
    pub fn standard() -> Self {
        Self {
            mu: 0.0,
            sigma: 1.0,
        }
    }
}

impl ContinuousDistribution for Normal {
    fn pdf(&self, x: f64) -> f64 {
        let z = (x - self.mu) / self.sigma;
        (-0.5 * z * z).exp() / (self.sigma * (2.0 * PI).sqrt())
    }

    fn cdf(&self, x: f64) -> f64 {
        // CDF(x) = 0.5 * erfc(-(x - μ) / (σ * sqrt(2))). The form 1 + erf cancels in
        // the lower tail, so a small probability had no correct digit.
        let z = (x - self.mu) / (self.sigma * std::f64::consts::SQRT_2);
        0.5 * erfc(-z)
    }

    fn mean(&self) -> f64 {
        self.mu
    }

    fn variance(&self) -> f64 {
        self.sigma * self.sigma
    }
}

/// Uniform distribution on [a, b].
#[derive(Debug, Clone, Copy)]
pub struct Uniform {
    /// Lower bound.
    pub a: f64,
    /// Upper bound.
    pub b: f64,
}

impl Uniform {
    /// Create a new uniform distribution.
    ///
    /// # Panics
    ///
    /// Panics if `a` is not less than `b` (this includes NaN).
    pub fn new(a: f64, b: f64) -> Self {
        assert!(a < b, "a must be less than b");
        Self { a, b }
    }
}

impl ContinuousDistribution for Uniform {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if x >= self.a && x <= self.b {
            1.0 / (self.b - self.a)
        } else {
            0.0
        }
    }

    fn cdf(&self, x: f64) -> f64 {
        if x < self.a {
            0.0
        } else if x > self.b {
            1.0
        } else {
            (x - self.a) / (self.b - self.a)
        }
    }

    fn mean(&self) -> f64 {
        (self.a + self.b) / 2.0
    }

    fn variance(&self) -> f64 {
        (self.b - self.a).powi(2) / 12.0
    }
}

/// Exponential distribution.
#[derive(Debug, Clone, Copy)]
pub struct Exponential {
    /// Rate parameter (λ).
    pub lambda: f64,
}

impl Exponential {
    /// Create a new exponential distribution.
    ///
    /// # Panics
    ///
    /// Panics if `lambda` is not positive (this includes NaN).
    pub fn new(lambda: f64) -> Self {
        assert!(lambda > 0.0, "lambda must be positive");
        Self { lambda }
    }
}

impl ContinuousDistribution for Exponential {
    fn pdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            0.0
        } else {
            self.lambda * (-self.lambda * x).exp()
        }
    }

    fn cdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            0.0
        } else {
            -(-self.lambda * x).exp_m1()
        }
    }

    fn mean(&self) -> f64 {
        1.0 / self.lambda
    }

    fn variance(&self) -> f64 {
        1.0 / (self.lambda * self.lambda)
    }
}

/// Gamma distribution.
#[derive(Debug, Clone, Copy)]
pub struct Gamma {
    /// Shape parameter (k or α).
    pub shape: f64,
    /// Scale parameter (θ).
    pub scale: f64,
}

impl Gamma {
    /// Create a new gamma distribution.
    ///
    /// # Panics
    ///
    /// Panics if `shape` or `scale` is not positive (this includes NaN).
    pub fn new(shape: f64, scale: f64) -> Self {
        assert!(shape > 0.0, "shape must be positive");
        assert!(scale > 0.0, "scale must be positive");
        Self { shape, scale }
    }
}

impl ContinuousDistribution for Gamma {
    fn pdf(&self, x: f64) -> f64 {
        let k = self.shape;
        if x < 0.0 || x == f64::INFINITY {
            return 0.0;
        }
        if x == 0.0 {
            return at_zero(k, 1.0 / self.scale);
        }
        let z = x / self.scale;
        if k < 1.0 {
            poisson_raw(k, z) * k / x
        } else {
            poisson_raw(k - 1.0, z) / self.scale
        }
    }

    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        regularized_gamma_p(self.shape, x / self.scale)
    }

    fn mean(&self) -> f64 {
        self.shape * self.scale
    }

    fn variance(&self) -> f64 {
        self.shape * self.scale * self.scale
    }
}

/// Beta distribution.
#[derive(Debug, Clone, Copy)]
pub struct Beta {
    /// First shape parameter (α).
    pub alpha: f64,
    /// Second shape parameter (β).
    pub beta: f64,
}

impl Beta {
    /// Create a new beta distribution.
    ///
    /// # Panics
    ///
    /// Panics if `alpha` or `beta` is not positive (this includes NaN).
    pub fn new(alpha: f64, beta: f64) -> Self {
        assert!(alpha > 0.0, "alpha must be positive");
        assert!(beta > 0.0, "beta must be positive");
        Self { alpha, beta }
    }
}

impl ContinuousDistribution for Beta {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if !(0.0..=1.0).contains(&x) {
            return 0.0;
        }
        let (a, b) = (self.alpha, self.beta);
        if x == 0.0 {
            return at_zero(a, b);
        }
        if x == 1.0 {
            return at_zero(b, a);
        }
        if a >= 1.0 && x < SMALL {
            return binomial_raw(a - 1.0, b, x, 1.0 - x) * b / (1.0 - x);
        }
        binomial_raw(a, b, x, 1.0 - x) * (a / x) * (b / (1.0 - x)) / (a + b)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        if x >= 1.0 {
            return 1.0;
        }
        incomplete_beta(self.alpha, self.beta, x)
    }

    fn mean(&self) -> f64 {
        self.alpha / (self.alpha + self.beta)
    }

    fn variance(&self) -> f64 {
        let ab = self.alpha + self.beta;
        (self.alpha * self.beta) / (ab * ab * (ab + 1.0))
    }
}

/// Student's t-distribution.
#[derive(Debug, Clone, Copy)]
pub struct StudentT {
    /// Degrees of freedom (ν).
    pub df: f64,
}

impl StudentT {
    /// Create a new Student's t-distribution.
    ///
    /// # Panics
    ///
    /// Panics if `df` is not positive (this includes NaN).
    pub fn new(df: f64) -> Self {
        assert!(df > 0.0, "df must be positive");
        Self { df }
    }
}

impl ContinuousDistribution for StudentT {
    fn pdf(&self, x: f64) -> f64 {
        let v = self.df;
        (ln_gamma_ratio(0.5, v / 2.0) - 0.5 * (v * PI).ln() - (v + 1.0) / 2.0 * (x * x / v).ln_1p())
            .exp()
    }

    fn cdf(&self, x: f64) -> f64 {
        let v = self.df;
        let tail = 0.5 * student_t_two_sided_p(v, x);
        if x >= 0.0 {
            1.0 - tail
        } else {
            tail
        }
    }

    fn mean(&self) -> f64 {
        if self.df > 1.0 {
            0.0
        } else {
            f64::NAN
        }
    }

    fn variance(&self) -> f64 {
        if self.df > 2.0 {
            self.df / (self.df - 2.0)
        } else if self.df > 1.0 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    }
}

/// Chi-squared distribution.
#[derive(Debug, Clone, Copy)]
pub struct ChiSquared {
    /// Degrees of freedom (k).
    pub df: f64,
}

impl ChiSquared {
    /// Create a new chi-squared distribution.
    ///
    /// # Panics
    ///
    /// Panics if `df` is not positive (this includes NaN).
    pub fn new(df: f64) -> Self {
        assert!(df > 0.0, "df must be positive");
        Self { df }
    }
}

impl ContinuousDistribution for ChiSquared {
    fn pdf(&self, x: f64) -> f64 {
        let (shape, scale) = (self.df / 2.0, 2.0);
        Gamma { shape, scale }.pdf(x)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        regularized_gamma_p(self.df / 2.0, x / 2.0)
    }

    fn mean(&self) -> f64 {
        self.df
    }

    fn variance(&self) -> f64 {
        2.0 * self.df
    }
}

/// F-distribution.
#[derive(Debug, Clone, Copy)]
pub struct FDistribution {
    /// First degrees of freedom (d1).
    pub d1: f64,
    /// Second degrees of freedom (d2).
    pub d2: f64,
}

impl FDistribution {
    /// Create a new F-distribution.
    ///
    /// # Panics
    ///
    /// Panics if `d1` or `d2` is not positive (this includes NaN).
    pub fn new(d1: f64, d2: f64) -> Self {
        assert!(d1 > 0.0, "d1 must be positive");
        assert!(d2 > 0.0, "d2 must be positive");
        Self { d1, d2 }
    }
}

impl ContinuousDistribution for FDistribution {
    fn pdf(&self, x: f64) -> f64 {
        if x < 0.0 || x == f64::INFINITY {
            return 0.0;
        }
        let (a, b) = (self.d1 / 2.0, self.d2 / 2.0);
        if x == 0.0 {
            return at_zero(a, 1.0);
        }
        // `p` is the Beta(a, b) variable that belongs to `x`.
        let ratio = a * x / b;
        let p = if ratio < 1.0 {
            ratio / (1.0 + ratio)
        } else {
            1.0 / (1.0 + 1.0 / ratio)
        };
        let q = 1.0 / (1.0 + ratio);
        if a >= 1.0 && p < SMALL {
            return binomial_raw(a - 1.0, b, p, q) * a * q;
        }
        binomial_raw(a, b, p, q) * (a / x) * (b / (a + b))
    }

    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let d1 = self.d1;
        let d2 = self.d2;
        let sum = d1 * x + d2;
        if sum == f64::INFINITY {
            return 1.0;
        }
        incomplete_beta_xy(d1 / 2.0, d2 / 2.0, d1 * x / sum, d2 / sum)
    }

    /// Infinite for a `d2` of 2 or less, as in SciPy.
    fn mean(&self) -> f64 {
        if self.d2 > 2.0 {
            self.d2 / (self.d2 - 2.0)
        } else {
            f64::INFINITY
        }
    }

    /// Infinite for a `d2` of 4 or less, as in SciPy.
    fn variance(&self) -> f64 {
        if self.d2 > 4.0 {
            let d1 = self.d1;
            let d2 = self.d2;
            (2.0 * d2 * d2 * (d1 + d2 - 2.0)) / (d1 * (d2 - 2.0).powi(2) * (d2 - 4.0))
        } else {
            f64::INFINITY
        }
    }
}

// ============================================================================
// Discrete Distributions
// ============================================================================

/// Binomial distribution.
///
/// The cdf is approximate for `n` above 2^53, because an `f64` cannot hold every `n`.
#[derive(Debug, Clone, Copy)]
pub struct Binomial {
    /// Number of trials.
    pub n: u64,
    /// Probability of success.
    pub p: f64,
}

impl Binomial {
    /// Create a new binomial distribution.
    ///
    /// # Panics
    ///
    /// Panics if `p` is not in the range 0 to 1 (this includes NaN).
    pub fn new(n: u64, p: f64) -> Self {
        assert!((0.0..=1.0).contains(&p), "p must be between 0 and 1");
        Self { n, p }
    }
}

impl DiscreteDistribution for Binomial {
    fn pmf(&self, k: u64) -> f64 {
        if k > self.n {
            return 0.0;
        }
        if self.p == 0.0 || self.p == 1.0 {
            let only = if self.p == 0.0 { 0 } else { self.n };
            return if k == only { 1.0 } else { 0.0 };
        }
        binomial_raw(k as f64, (self.n - k) as f64, self.p, 1.0 - self.p)
    }

    fn cdf(&self, k: u64) -> f64 {
        if !(0.0..=1.0).contains(&self.p) {
            return f64::NAN;
        }
        if k >= self.n || self.p == 0.0 {
            return 1.0;
        }
        if self.p == 1.0 {
            return 0.0;
        }
        let (n, p, q) = (self.n as f64, self.p, 1.0 - self.p);
        if n * p * q >= LARGE_VARIANCE {
            // The result is the beta probability I_q(a, b).
            let (a, b, r) = ((self.n - k) as f64, k as f64 + 1.0, n + 1.0);
            let sd = (a * (b / r)).sqrt();
            let half_square = bd0(a, r * q) + bd0(b, r * p);
            return saddle_point_cdf(half_square, (r * q - a) / sd, (b - a) / (3.0 * r * sd));
        }
        let start = binomial_raw(k as f64, (self.n - k) as f64, p, q);
        let mut term = start;
        if k as f64 <= n * p {
            // Lower tail: the terms fall as i goes down from k.
            let mut sum = start;
            for i in (1..=k).rev() {
                term *= i as f64 / (n - i as f64 + 1.0) * q / p;
                sum += term;
                if term <= 1e-17 * sum {
                    break;
                }
            }
            return sum.min(1.0);
        }
        // Upper tail: the terms fall as i goes up from k + 1.
        let mut upper = 0.0;
        for i in k..self.n {
            term *= (n - i as f64) / (i as f64 + 1.0) * p / q;
            upper += term;
            if term <= 1e-17 * upper {
                break;
            }
        }
        (1.0 - upper).max(0.0)
    }

    fn mean(&self) -> f64 {
        self.n as f64 * self.p
    }

    fn variance(&self) -> f64 {
        self.n as f64 * self.p * (1.0 - self.p)
    }
}

/// Poisson distribution.
///
/// The cdf is approximate for a count above 2^53, because an `f64` cannot hold every count.
#[derive(Debug, Clone, Copy)]
pub struct Poisson {
    /// Rate parameter (λ).
    pub lambda: f64,
}

impl Poisson {
    /// Create a new Poisson distribution.
    ///
    /// # Panics
    ///
    /// Panics if `lambda` is not positive (this includes NaN).
    pub fn new(lambda: f64) -> Self {
        assert!(lambda > 0.0, "lambda must be positive");
        Self { lambda }
    }
}

impl DiscreteDistribution for Poisson {
    fn pmf(&self, k: u64) -> f64 {
        poisson_raw(k as f64, self.lambda)
    }

    fn cdf(&self, k: u64) -> f64 {
        let lambda = self.lambda;
        if !(lambda > 0.0 && lambda.is_finite()) {
            return f64::NAN;
        }
        if lambda >= LARGE_VARIANCE {
            // The result is the upper gamma probability Q(a, lambda).
            let a = k as f64 + 1.0;
            let sd = a.sqrt();
            return saddle_point_cdf(bd0(a, lambda), (a - lambda) / sd, -1.0 / (3.0 * sd));
        }
        let start = poisson_raw(k as f64, lambda);
        let mut term = start;
        if k as f64 <= lambda {
            // Lower tail: the terms fall as i goes down from k.
            let mut sum = start;
            for i in (1..=k).rev() {
                term *= i as f64 / lambda;
                sum += term;
                if term <= 1e-17 * sum {
                    break;
                }
            }
            return sum.min(1.0);
        }
        // Upper tail: the terms fall as i goes up from k + 1.
        let mut upper = 0.0;
        let mut i = k as f64;
        loop {
            term *= lambda / (i + 1.0);
            upper += term;
            if term <= 1e-17 * upper {
                break;
            }
            i += 1.0;
        }
        (1.0 - upper).max(0.0)
    }

    fn mean(&self) -> f64 {
        self.lambda
    }

    fn variance(&self) -> f64 {
        self.lambda
    }
}

/// Geometric distribution (number of trials until first success).
#[derive(Debug, Clone, Copy)]
pub struct Geometric {
    /// Probability of success.
    pub p: f64,
}

impl Geometric {
    /// Create a new geometric distribution.
    ///
    /// # Panics
    ///
    /// Panics if `p` is not in the range above 0 up to 1 (this includes NaN).
    pub fn new(p: f64) -> Self {
        assert!(
            (0.0..=1.0).contains(&p) && p > 0.0,
            "p must be between 0 and 1"
        );
        Self { p }
    }
}

impl DiscreteDistribution for Geometric {
    fn pmf(&self, k: u64) -> f64 {
        if k == 0 {
            return 0.0;
        }
        if k == 1 {
            return self.p;
        }
        // `1 - p` loses the digits of a small `p`.
        ((k - 1) as f64 * (-self.p).ln_1p()).exp() * self.p
    }

    fn cdf(&self, k: u64) -> f64 {
        if k == 0 {
            return 0.0;
        }
        -(k as f64 * (-self.p).ln_1p()).exp_m1()
    }

    fn mean(&self) -> f64 {
        1.0 / self.p
    }

    fn variance(&self) -> f64 {
        (1.0 - self.p) / (self.p * self.p)
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Lanczos parameter g, shared by `gamma_fn` and `ln_gamma`.
const LANCZOS_G: f64 = 7.0;

/// Lanczos coefficients for g = 7 (nine terms), shared by `gamma_fn` and `ln_gamma`.
const LANCZOS_C: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.5203681218851,
    -1259.1392167224028,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507343278686905,
    -0.13857109526572012,
    9.984_369_578_019_572e-6,
    1.5056327351493116e-7,
];

/// Error function (erf), accurate to about 1e-12.
///
/// Uses the Maclaurin series for |x| < 2 and 1 - erfc(x) above it.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    let sign = x.signum();
    let ax = x.abs();
    if ax < 2.0 {
        // erf(x) = 2/sqrt(pi) * sum_n (-1)^n x^(2n+1) / (n! (2n+1))
        let mut term = ax;
        let mut sum = ax;
        for n in 1..200 {
            term *= -ax * ax / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        return sign * 2.0 / PI.sqrt() * sum;
    }
    if ax > 6.0 {
        return sign;
    }
    sign * (1.0 - erfc_cf(ax))
}

/// erfc(x) = 1 - erf(x), with a small relative error for a large positive `x`.
fn erfc(x: f64) -> f64 {
    if x >= 2.0 {
        erfc_cf(x)
    } else {
        1.0 - erf(x)
    }
}

/// erfc(x) for x >= 2 from a continued fraction (backward evaluation, 100 terms).
fn erfc_cf(x: f64) -> f64 {
    let mut f = x;
    for k in (1..=100).rev() {
        f = x + (k as f64 / 2.0) / f;
    }
    (-x * x).exp() / (PI.sqrt() * f)
}

/// Gamma function using Lanczos approximation.
pub fn gamma_fn(x: f64) -> f64 {
    // Above 171.7 the result does not fit in an `f64`.
    if x > 172.0 || (x <= 0.0 && x == x.floor()) {
        return f64::INFINITY;
    }

    // Use reflection formula for negative values
    if x < 0.5 {
        return PI / ((PI * x).sin() * gamma_fn(1.0 - x));
    }

    let x = x - 1.0;

    let mut sum = LANCZOS_C[0];
    for (i, &ci) in LANCZOS_C.iter().enumerate().skip(1) {
        sum += ci / (x + i as f64);
    }

    let t = x + LANCZOS_G + 0.5;
    // Split the power so that t^(x + 0.5) does not overflow before exp(-t) scales it.
    let tp = t.powf((x + 0.5) / 2.0);
    (2.0 * PI).sqrt() * tp * ((-t).exp() * tp) * sum
}

/// ln Γ(2 + z) for a `z` from -0.25 to 0.25: the Taylor series with the Euler constant and the
/// values ζ(k) - 1 of the zeta function (DLMF 5.7.3).
fn ln_gamma_near_two(z: f64) -> f64 {
    const ONE_MINUS_EULER: f64 = 0.422_784_335_098_467_1;
    const ZETA_MINUS_ONE: [f64; 18] = [
        0.6449340668482264,
        0.2020569031595943,
        0.08232323371113819,
        0.03692775514336993,
        0.01734306198444914,
        0.008349277381922827,
        0.00407735619794434,
        0.0020083928260822143,
        0.0009945751278180853,
        0.0004941886041194645,
        0.0002460865533080483,
        0.00012271334757848915,
        6.124813505870483e-5,
        3.058823630702049e-5,
        1.528225940865187e-5,
        7.637197637899763e-6,
        3.81729326499984e-6,
        1.908212716553939e-6,
    ];
    // Horner's rule, from the last term to the first.
    let mut sum = 0.0;
    for (i, zeta) in ZETA_MINUS_ONE.iter().enumerate().rev() {
        sum = zeta / (i + 2) as f64 - z * sum;
    }
    z * (ONE_MINUS_EULER + z * sum)
}

/// Log gamma function ln Γ(x), finite for large x. Poles return +infinity.
pub fn ln_gamma(x: f64) -> f64 {
    if x == f64::INFINITY || (x <= 0.0 && x == x.floor()) {
        return f64::INFINITY;
    }
    // The function is 0 at 1 and at 2. A series gives a small relative error near them.
    if (x - 1.0).abs() <= 0.25 {
        return ln_gamma_near_two(x - 1.0) - (x - 1.0).ln_1p();
    }
    if (x - 2.0).abs() <= 0.25 {
        return ln_gamma_near_two(x - 2.0);
    }

    // Reflection: Γ(x) Γ(1 - x) = π / sin(π x)
    if x < 0.5 {
        return (PI / (PI * x).sin().abs()).ln() - ln_gamma(1.0 - x);
    }

    let x = x - 1.0;

    let mut sum = LANCZOS_C[0];
    for (i, &ci) in LANCZOS_C.iter().enumerate().skip(1) {
        sum += ci / (x + i as f64);
    }

    let t = x + LANCZOS_G + 0.5;
    0.5 * (2.0 * PI).ln() + (x + 0.5) * t.ln() - t + sum.ln()
}

/// Beta function B(a, b) = Γ(a)Γ(b)/Γ(a+b), computed in log form.
pub fn beta_fn(a: f64, b: f64) -> f64 {
    (ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)).exp()
}

/// Lower incomplete gamma function γ(s, x).
///
/// For `x < s + 1` it uses a series with at most 10_000 terms, and returns NaN when that does
/// not converge. For a larger `x` it uses the upper tail. The result is NaN for a negative `s`
/// or `x`, as in SciPy. For `s = 0`, where Γ(s) has a pole, it is infinite.
pub fn lower_incomplete_gamma(s: f64, x: f64) -> f64 {
    if s < 0.0 || x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if s == 0.0 {
        return f64::INFINITY;
    }
    if x >= s + 1.0 {
        // The terms of the series overflow for a large `x`.
        return regularized_gamma_p(s, x) * ln_gamma(s).exp();
    }

    // Series expansion
    let mut sum = 0.0;
    let mut term = 1.0 / s;
    sum += term;

    let mut converged = false;
    for n in 1..10_000 {
        term *= x / (s + n as f64);
        sum += term;
        if term.abs() < 1e-15 * sum.abs() {
            converged = true;
            break;
        }
    }
    if !converged {
        return f64::NAN;
    }

    let power = x.powf(s);
    if power == f64::INFINITY {
        // The power can overflow when the result does not.
        return (s * x.ln() - x).exp() * sum;
    }
    power * (-x).exp() * sum
}

/// Regularized lower incomplete gamma function P(s, x) = γ(s, x) / Γ(s).
///
/// The prefactor is computed in log space, so large `s` and `x` do not overflow.
/// It uses the series for `x < s + 1` and the continued fraction for the upper
/// tail otherwise. The caller passes `x > 0`. Returns NaN when the series does not converge.
fn regularized_gamma_p(s: f64, x: f64) -> f64 {
    if x == f64::INFINITY {
        return 1.0;
    }
    let pre = poisson_raw(s, x) * s;
    if x < s + 1.0 {
        let mut term = 1.0 / s;
        let mut sum = term;
        for n in 1..1_000_000 {
            term *= x / (s + n as f64);
            sum += term;
            if term < 1e-16 * sum {
                return pre * sum;
            }
        }
        return f64::NAN;
    }
    1.0 - pre * gamma_cf(s, x)
}

/// Continued fraction for Q(s, x) without the prefactor (modified Lentz).
/// NaN when it does not converge.
fn gamma_cf(s: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let mut b = x + 1.0 - s;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..1_000_000 {
        let an = -(i as f64) * (i as f64 - s);
        b += 2.0;
        d = an * d + b;
        d = d.abs().max(TINY).copysign(d);
        c = b + an / c;
        c = c.abs().max(TINY).copysign(c);
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < 1e-15 {
            return h;
        }
    }
    f64::NAN
}

/// Regularized upper incomplete gamma function Q(s, x) = 1 - P(s, x).
///
/// For the upper tail it uses the continued fraction directly, so a small
/// tail does not round to zero as `1 - P` does.
fn regularized_gamma_q(s: f64, x: f64) -> f64 {
    if x == f64::INFINITY {
        return 0.0;
    }
    if x < s + 1.0 {
        return 1.0 - regularized_gamma_p(s, x);
    }
    poisson_raw(s, x) * s * gamma_cf(s, x)
}

/// Chi-squared survival function P(X > x) for `df` degrees of freedom.
///
/// The upper tail is exact down to the smallest f64, as `scipy.stats.chi2.sf`.
pub(crate) fn chi2_sf(df: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    regularized_gamma_q(df / 2.0, x / 2.0)
}

/// Two-sided p-value P(|T| > t) of a Student t variable with `df` degrees of
/// freedom. It is `I_x(df / 2, 1 / 2)` with `x = df / (df + t^2)`, so a small
/// tail does not round to zero.
pub(crate) fn student_t_two_sided_p(df: f64, t: f64) -> f64 {
    let t2 = t * t;
    if t2 == f64::INFINITY {
        return 0.0;
    }
    if df >= 1.0e8 {
        // The continued fraction loses the digits of `t2 / df`. The transform of Wallace to a
        // normal variable has an error below 1 / df.
        let z = (df * (t2 / df).ln_1p()).sqrt() * ((8.0 * df + 1.0) / (8.0 * df + 3.0));
        return erfc(z / std::f64::consts::SQRT_2);
    }
    incomplete_beta_xy(df / 2.0, 0.5, df / (df + t2), t2 / (df + t2))
}

/// F survival function P(X > x) for `d1` and `d2` degrees of freedom. It is
/// `I_y(d2 / 2, d1 / 2)` with `y = d2 / (d2 + d1 x)`.
pub(crate) fn f_sf(d1: f64, d2: f64, x: f64) -> f64 {
    let sum = d2 + d1 * x;
    if sum == f64::INFINITY {
        return 0.0;
    }
    incomplete_beta_xy(d2 / 2.0, d1 / 2.0, d2 / sum, d1 * x / sum)
}

/// ln Γ(a + b) − ln Γ(b).
///
/// For `b >= 1e3` it uses the Stirling series in `b + a`, so the two large
/// terms do not cancel in f64.
fn ln_gamma_ratio(a: f64, b: f64) -> f64 {
    if b >= 1.0e3 {
        let z1 = b + a;
        return a * b.ln() + (z1 - 0.5) * (a / b).ln_1p() - a + 1.0 / (12.0 * z1)
            - 1.0 / (12.0 * b)
            - 1.0 / (360.0 * z1.powi(3))
            + 1.0 / (360.0 * b.powi(3));
    }
    ln_gamma(a + b) - ln_gamma(b)
}

/// Power series of I_x(a, b), used for a huge `b` with `x * (a + b) <= 500`.
fn beta_series(a: f64, b: f64, x: f64) -> f64 {
    let ln_pre = ln_gamma_ratio(a, b) - ln_gamma(a + 1.0) + a * x.ln() + (-x).ln_1p() * b;
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 0..200_000 {
        let n = n as f64;
        term *= (a + b + n) / (a + 1.0 + n) * x;
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    ln_pre.exp() * sum
}

/// Regularized incomplete beta function I_x(a, b).
///
/// For a huge `b` (at least 1e3, above `a`) with `x * (a + b) <= 500`, it
/// uses a power series instead of the continued fraction.
///
/// The result is NaN when the continued fraction does not converge. That needs an `a` or a `b`
/// above about 1e16. The result is also NaN for a negative `a` or `b` and for an `x` outside 0
/// to 1, as in SciPy. For an `x` between 0 and 1, an infinite `a` gives 0 and an infinite `b`
/// gives 1. When both are infinite or both are 0, the result is NaN.
pub fn incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if a < 0.0 || b < 0.0 || !(0.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if a == b && (a == 0.0 || a == f64::INFINITY) {
        return f64::NAN;
    }
    if x > 0.0 && x < 1.0 && a.max(b) == f64::INFINITY {
        return if a > b { 0.0 } else { 1.0 };
    }
    incomplete_beta_xy(a, b, x, 1.0 - x)
}

/// [`incomplete_beta`] with `y = 1 - x` from the caller. `1 - x` loses the digits of a small `y`.
fn incomplete_beta_xy(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if y <= 0.0 {
        return 1.0;
    }
    if b >= 1.0e3 && b > a && x * (a + b) <= 500.0 {
        return beta_series(a, b, x);
    }

    // Use continued fraction expansion
    let pre = binomial_raw(a, b, x, y);

    if x < (a + 1.0) / (a + b + 2.0) {
        pre * beta_cf(a, b, x) * (b / (a + b))
    } else {
        1.0 - pre * beta_cf(b, a, y) * (a / (a + b))
    }
}

/// Continued fraction for incomplete beta. NaN when it does not converge.
fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < 1e-30 {
        d = 1e-30;
    }
    d = 1.0 / d;
    let mut h = d;

    // The fraction needs about sqrt(max(a, b)) steps to converge.
    let max_iter = 100 + (10.0 * a.max(b).sqrt()).min(1.0e6) as u32;
    for m in 1..=max_iter {
        let m = m as f64;
        let m2 = 2.0 * m;

        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        c = 1.0 + aa / c;
        d = 1.0 / d;
        h *= d * c;

        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        c = 1.0 + aa / c;
        if c.abs() < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;

        if (del - 1.0).abs() < 1e-10 {
            return h;
        }
    }

    f64::NAN
}

/// The density at 0 of a distribution with the factor `x^(shape - 1)`: infinite below
/// shape 1, `value` at shape 1 and 0 above it.
fn at_zero(shape: f64, value: f64) -> f64 {
    if shape < 1.0 {
        f64::INFINITY
    } else if shape == 1.0 {
        value
    } else {
        0.0
    }
}

/// Stirling error ln Gamma(n + 1) - ((n + 1/2) ln n - n + ln sqrt(2 pi)) for `n > 0`.
fn stirling_error(n: f64) -> f64 {
    if n <= 15.0 {
        return ln_gamma(n + 1.0) - (n + 0.5) * n.ln() + n - 0.5 * (2.0 * PI).ln();
    }
    let n2 = n * n;
    (1.0 / 12.0
        - (1.0 / 360.0 - (1.0 / 1260.0 - (1.0 / 1680.0 - 1.0 / (1188.0 * n2)) / n2) / n2) / n2)
        / n
}

/// Deviance term x ln(x / np) + np - x without cancellation near `x = np`.
fn bd0(x: f64, np: f64) -> f64 {
    if (x - np).abs() >= 0.1 * (x + np) {
        return x * (x / np).ln() + np - x;
    }
    let v = (x - np) / (x + np);
    let mut s = (x - np) * v;
    let mut ej = 2.0 * x * v;
    let v2 = v * v;
    for j in 1..1000 {
        ej *= v2;
        let next = s + ej / (2 * j + 1) as f64;
        if next == s {
            break;
        }
        s = next;
    }
    s
}

/// Below this `p`, the density of Beta and F comes from `p^(a - 1)`: `p^a` can be too small for
/// an `f64` when the density is not.
const SMALL: f64 = 1e-10;

/// `C(x + y, x) p^x q^y` for real `x, y >= 0` and `q = 1 - p`, with `0 < p < 1`.
///
/// This is the saddle-point form of Loader. The log gamma terms of the plain form cancel,
/// so it has no correct digit for a huge `x + y`.
fn binomial_raw(x: f64, y: f64, p: f64, q: f64) -> f64 {
    if x == 0.0 {
        return (y * (-p).ln_1p()).exp();
    }
    if y == 0.0 {
        return (x * p.ln()).exp();
    }
    let n = x + y;
    let ln =
        stirling_error(n) - stirling_error(x) - stirling_error(y) - bd0(x, n * p) - bd0(y, n * q);
    ln.exp() * (n / x / y / (2.0 * PI)).sqrt()
}

/// From this variance on, the cdf of a discrete distribution has a closed form.
///
/// A sum of terms needs about 9 standard deviations of steps.
const LARGE_VARIANCE: f64 = 1.0e12;

/// The uniform expansion of Temme for an incomplete gamma or beta function.
///
/// `half_square` is half the square of the normal score, `u` the distance from the mean in
/// standard deviations, and `at_mean` the correction for `u` near 0. The relative error is
/// about 1 / variance.
fn saddle_point_cdf(half_square: f64, u: f64, at_mean: f64) -> f64 {
    let z = half_square.sqrt().copysign(u);
    let correction = if u.abs() < 1e-3 {
        at_mean
    } else {
        1.0 / (z * std::f64::consts::SQRT_2) - 1.0 / u
    };
    0.5 * erfc(-z) + (-half_square).exp() / (2.0 * PI).sqrt() * correction
}

/// `lambda^k e^-lambda / Gamma(k + 1)` for a real `k >= 0`, by the saddle-point form.
fn poisson_raw(k: f64, lambda: f64) -> f64 {
    if k == 0.0 {
        return (-lambda).exp();
    }
    (-stirling_error(k) - bd0(k, lambda)).exp() / (2.0 * PI * k).sqrt()
}

/// Factorial n!
///
/// Returns infinity for `n` above 170, where the result does not fit in an `f64`.
pub fn factorial(n: u64) -> f64 {
    if n <= 1 {
        return 1.0;
    }
    if n > 170 {
        return f64::INFINITY;
    }
    (2..=n).fold(1.0, |acc, x| acc * x as f64)
}

/// Binomial coefficient C(n, k).
pub fn binomial_coef(n: u64, k: u64) -> f64 {
    if k > n {
        return 0.0;
    }
    if k == 0 || k == n {
        return 1.0;
    }

    let k = k.min(n - k);
    let mut result = 1.0_f64;
    // The partial products only grow, so an infinite result stays infinite.
    let mut i = 0;
    while i < k && result.is_finite() {
        result *= (n - i) as f64 / (i + 1) as f64;
        i += 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    type Dist<'a> = &'a dyn ContinuousDistribution;

    /// The density at the ends of the support, as in SciPy (#1649).
    #[test]
    fn the_pdf_at_zero_at_infinity_and_at_nan() {
        let inf = f64::INFINITY;
        let at_zero: [(Dist, f64); 13] = [
            (&Gamma::new(0.5, 2.0), inf),
            (&Gamma::new(1.0, 2.0), 0.5),
            (&Gamma::new(2.5, 2.0), 0.0),
            (&ChiSquared::new(1.0), inf),
            (&ChiSquared::new(2.0), 0.5),
            (&ChiSquared::new(3.0), 0.0),
            (&FDistribution::new(1.0, 7.0), inf),
            (&FDistribution::new(2.0, 7.0), 1.0),
            (&FDistribution::new(3.0, 7.0), 0.0),
            (&Beta::new(0.5, 3.0), inf),
            (&Beta::new(1.0, 3.0), 3.0),
            (&Beta::new(1000.0, 1000.0), 0.0),
            (&Exponential::new(3.0), 3.0),
        ];
        for (i, (d, want)) in at_zero.iter().enumerate() {
            assert_eq!(d.pdf(0.0), *want, "{i}");
            assert_eq!((d.pdf(-1.0), d.pdf(inf)), (0.0, 0.0), "{i}");
            assert_eq!((d.cdf(0.0), d.cdf(inf)), (0.0, 1.0), "{i}");
            assert!(d.pdf(f64::NAN).is_nan() && d.cdf(f64::NAN).is_nan(), "{i}");
        }
        for (a, b, want) in [(3.0, 0.5, inf), (3.0, 1.0, 3.0), (900.0, 900.0, 0.0)] {
            assert_eq!(Beta::new(a, b).pdf(1.0), want);
        }
        let d = Uniform::new(0.0, 2.0);
        assert!(d.pdf(f64::NAN).is_nan());
        assert_eq!(
            [d.pdf(-1.0), d.pdf(0.0), d.pdf(2.0), d.pdf(3.0)],
            [0.0, 0.5, 0.5, 0.0]
        );
    }

    #[test]
    fn the_binomial_pmf_for_each_kind_of_probability() {
        let pmf = |p: f64| [0, 1, 2, 3].map(|k| Binomial::new(2, p).pmf(k));
        assert_eq!(pmf(0.0), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(pmf(1.0), [0.0, 0.0, 1.0, 0.0]);
        for (got, want) in pmf(0.25).iter().zip([0.5625, 0.375, 0.0625, 0.0]) {
            assert!((got - want).abs() < 1e-15, "{got} {want}");
        }
    }

    /// A density of a huge parameter is near the one of the normal limit (#1649).
    #[test]
    fn the_densities_keep_their_digits_for_a_huge_parameter() {
        for n in [1_000_000_000u64, 1_000_000_000_000, 1_000_000_000_000_000] {
            let l = n as f64;
            let peak = |variance: f64| 1.0 / (2.0 * PI * variance).sqrt();
            let cases = [
                ("binomial", Binomial::new(n, 0.5).pmf(n / 2), peak(l / 4.0)),
                ("poisson", Poisson::new(l).pmf(n), peak(l)),
                ("gamma", Gamma::new(l, 1.0).pdf(l), peak(l)),
                ("chi2", ChiSquared::new(l).pdf(l), peak(2.0 * l)),
                ("t", StudentT::new(l).pdf(0.0), peak(1.0)),
                ("beta", Beta::new(l, l).pdf(0.5), peak(1.0 / (8.0 * l))),
                ("f", FDistribution::new(l, l).pdf(1.0), peak(4.0 / l)),
                (
                    "geometric",
                    Geometric::new(1.0 / l).pmf(n),
                    (-1.0_f64).exp() / l,
                ),
            ];
            for (name, got, want) in cases {
                assert!((got / want - 1.0).abs() < 1e-8, "{name} {n}: {got} {want}");
            }
            let normal = Normal::standard();
            for t in [-8.0, -1.0, 0.0, 1.0, 2.5] {
                let (got, want) = (StudentT::new(l).cdf(t), normal.cdf(t));
                assert!((got / want - 1.0).abs() < 1e-5, "{n} {t}: {got} {want}");
            }
        }
    }

    /// The density is the slope of the cdf, for small and for large shapes (#1649).
    #[test]
    fn the_pdf_is_the_slope_of_the_cdf() {
        let check = |name: &str, d: Dist, x: f64| {
            let end = if name == "beta" { 1.0 } else { f64::INFINITY };
            let h = x.min(end - x) * 1e-5;
            let slope = (d.cdf(x + h) - d.cdf(x - h)) / (2.0 * h);
            let p = d.pdf(x);
            assert!(
                (slope - p).abs() < 1e-4 * p + 1e-6 / x,
                "{name} {x}: {p} {slope}"
            );
        };
        let shapes = [0.01, 0.3, 1.0, 1.7, 14.9, 15.1, 80.0, 900.0];
        for a in shapes {
            for q in [0.2, 0.9, 1.1, 3.0] {
                check("gamma", &Gamma::new(a, 3.0), a * 3.0 * q);
                check("chi2", &ChiSquared::new(a), a * q);
                check("t", &StudentT::new(a), q);
                for b in shapes {
                    check("f", &FDistribution::new(a, b), q);
                    check("beta", &Beta::new(a, b), a / (a + b) * q.min(1.0));
                }
            }
        }
    }

    #[test]
    fn the_special_functions_at_their_limits() {
        assert_eq!(gamma_fn(1e10), f64::INFINITY);
        assert_eq!(gamma_fn(f64::INFINITY), f64::INFINITY);
        assert_eq!(ln_gamma(f64::INFINITY), f64::INFINITY);
        // Too many steps: no result instead of a wrong one.
        assert!(incomplete_beta(1e19, 1e19, 0.5).is_nan());
        assert!(gamma_cf(1e19, 1e19).is_nan());
        assert_eq!(f_sf(2.0, 3.0, f64::INFINITY), 0.0);
        assert_eq!(student_t_two_sided_p(3.0, 1e200), 0.0);
        // The two forms agree where the method changes.
        for t in [0.5, 3.0, 8.0, 20.0] {
            let (below, above) = (9.99e7, 1e8);
            let ratio = student_t_two_sided_p(below, t) / student_t_two_sided_p(above, t);
            assert!((ratio - 1.0).abs() < 1e-6, "{t} {ratio}");
        }
        assert!(student_t_two_sided_p(3.0, f64::NAN).is_nan());
    }

    #[test]
    fn binomial_coef_is_infinite_for_a_huge_n() {
        assert_eq!(binomial_coef(u64::MAX, u64::MAX / 2), f64::INFINITY);
        assert_eq!(binomial_coef(10, 3), 120.0);
    }

    #[test]
    fn factorial_is_infinite_for_a_huge_n() {
        assert_eq!(factorial(u64::MAX), f64::INFINITY);
        assert_eq!(factorial(171), f64::INFINITY);
        assert!(factorial(170).is_finite());
    }

    #[test]
    fn beta_cdf_is_symmetric_for_large_equal_shapes() {
        for shape in [1e3, 1e5, 1e6] {
            let cdf = Beta::new(shape, shape).cdf(0.5);
            assert!((cdf - 0.5).abs() < 1e-6, "shape = {shape}, cdf = {cdf}");
            let inc = incomplete_beta(shape, shape, 0.5);
            assert!((inc - 0.5).abs() < 1e-6, "shape = {shape}, inc = {inc}");
        }
    }

    #[test]
    fn binomial_cdf_is_nan_for_an_invalid_p_field() {
        for p in [f64::NAN, f64::INFINITY, -0.5, 1.5] {
            assert!(Binomial { n: u64::MAX, p }.cdf(0).is_nan(), "p = {p}");
            assert!(Binomial { n: 10, p }.cdf(20).is_nan(), "p = {p}");
        }
    }

    #[test]
    fn poisson_cdf_is_nan_for_an_invalid_lambda_field() {
        for lambda in [f64::NAN, -1.0, 0.0, f64::INFINITY] {
            assert!(Poisson { lambda }.cdf(0).is_nan(), "lambda = {lambda}");
        }
    }

    #[test]
    #[should_panic(expected = "sigma must be positive")]
    fn normal_new_panics_for_zero_sigma() {
        Normal::new(0.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "sigma must be positive")]
    fn normal_new_panics_for_nan_sigma() {
        Normal::new(0.0, f64::NAN);
    }

    #[test]
    #[should_panic(expected = "a must be less than b")]
    fn uniform_new_panics_for_a_equal_to_b() {
        Uniform::new(1.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "lambda must be positive")]
    fn exponential_new_panics_for_zero_lambda() {
        Exponential::new(0.0);
    }

    #[test]
    #[should_panic(expected = "shape must be positive")]
    fn gamma_new_panics_for_zero_shape() {
        Gamma::new(0.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "scale must be positive")]
    fn gamma_new_panics_for_zero_scale() {
        Gamma::new(1.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "alpha must be positive")]
    fn beta_new_panics_for_zero_alpha() {
        Beta::new(0.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "beta must be positive")]
    fn beta_new_panics_for_zero_beta() {
        Beta::new(1.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "df must be positive")]
    fn student_t_new_panics_for_zero_df() {
        StudentT::new(0.0);
    }

    #[test]
    #[should_panic(expected = "df must be positive")]
    fn chi_squared_new_panics_for_zero_df() {
        ChiSquared::new(0.0);
    }

    #[test]
    #[should_panic(expected = "d1 must be positive")]
    fn f_distribution_new_panics_for_zero_d1() {
        FDistribution::new(0.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "d2 must be positive")]
    fn f_distribution_new_panics_for_zero_d2() {
        FDistribution::new(1.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "p must be between 0 and 1")]
    fn binomial_new_panics_for_p_above_one() {
        Binomial::new(10, 1.5);
    }

    #[test]
    #[should_panic(expected = "lambda must be positive")]
    fn poisson_new_panics_for_zero_lambda() {
        Poisson::new(0.0);
    }

    #[test]
    #[should_panic(expected = "p must be between 0 and 1")]
    fn geometric_new_panics_for_zero_p() {
        Geometric::new(0.0);
    }

    #[test]
    fn beta_pdf_large_shapes_match_scipy() {
        // scipy.stats.beta(540, 540).pdf(0.5) and beta(2000, 2000).pdf(0.5)
        let a = Beta::new(540.0, 540.0).pdf(0.5);
        assert!((a - 26.21509332401468).abs() / a < 1e-9, "{a}");
        let b = Beta::new(2000.0, 2000.0).pdf(0.5);
        assert!((b - 50.45949662317638).abs() / b < 1e-9, "{b}");
        // End points keep their closed-form values: Beta(1, 2) has pdf 2 at 0 and 0 at 1.
        assert!((Beta::new(1.0, 2.0).pdf(0.0) - 2.0).abs() < 1e-12);
        assert_eq!(Beta::new(1.0, 2.0).pdf(1.0), 0.0);
    }

    #[test]
    fn beta_pdf_nan_is_nan() {
        assert!(Beta::new(2.0, 3.0).pdf(f64::NAN).is_nan());
    }

    /// `x^a` is too small for an `f64` here, and the density is not (#1690).
    #[test]
    fn the_density_of_beta_and_f_at_a_tiny_x_is_not_zero() {
        for (a, b, x, want) in [
            (2.0, 3.0, 1e-200, 1.2e-199),
            (1.0, 3.0, 1e-200, 3.0),
            (3.5, 2.0, 1e-100, 1.575e-249),
            (2.0, 3.0, 1e-11, 1.199_999_999_976e-10),
        ] {
            let got = Beta::new(a, b).pdf(x);
            assert!((got / want - 1.0).abs() < 1e-12, "{a} {b} {x}: {got}");
        }
        for (d1, d2, x, want) in [
            (4.0, 6.0, 1e-200, 16.0 / 3.0 * 1e-200),
            (2.0, 6.0, 1e-200, 1.0),
            (4.0, 6.0, 1e-12, 5.333_333_333_315_556e-12),
        ] {
            let got = FDistribution::new(d1, d2).pdf(x);
            assert!((got / want - 1.0).abs() < 1e-12, "{d1} {d2} {x}: {got}");
        }
    }

    #[test]
    fn beta_pdf_outside_the_support_is_zero() {
        // scipy.stats.beta(2, 3).pdf([-0.5, 1.5]) -> [0, 0]
        assert_eq!(Beta::new(2.0, 3.0).pdf(-0.5), 0.0);
        assert_eq!(Beta::new(2.0, 3.0).pdf(1.5), 0.0);
    }

    #[test]
    fn beta_pdf_reference() {
        assert!((Beta::new(2.0, 3.0).pdf(0.5) - 1.5).abs() < 1e-12);
    }

    #[test]
    fn test_normal_pdf() {
        let n = Normal::standard();
        assert!((n.pdf(0.0) - 0.3989422804014327).abs() < 1e-10);
    }

    #[test]
    fn test_normal_cdf() {
        let n = Normal::standard();
        // Use reasonable tolerance for numerical approximation
        assert!((n.cdf(0.0) - 0.5).abs() < 1e-8);
        assert!((n.cdf(1.96) - 0.975).abs() < 0.01);
    }

    #[test]
    fn normal_cdf_keeps_the_lower_tail() {
        // scipy.stats.norm.cdf
        let n = Normal::standard();
        for (x, want) in [
            (-37.0, 5.725571222523923e-300),
            (-20.0, 2.753624118606155e-89),
            (-8.5, 9.479534822203251e-18),
            (-6.0, 9.865876450376944e-10),
            (-4.0, 3.167124183311986e-05),
            (-2.9, 0.0018658133003840382),
            (-2.8, 0.002555130330427932),
            (-1.0, 0.15865525393145707),
            (0.5, 0.6914624612740131),
            (2.0, 0.9772498680518208),
            (4.0, 0.9999683287581669),
        ] {
            let got = n.cdf(x);
            assert!((got / want - 1.0).abs() < 1e-11, "{x}: {got:e} {want:e}");
        }
        assert_eq!(n.cdf(f64::NEG_INFINITY), 0.0);
        assert_eq!(n.cdf(f64::INFINITY), 1.0);
        assert!(n.cdf(f64::NAN).is_nan());
    }

    #[test]
    fn test_uniform() {
        let u = Uniform::new(0.0, 1.0);
        assert_eq!(u.pdf(0.5), 1.0);
        assert_eq!(u.cdf(0.5), 0.5);
        assert_eq!(u.mean(), 0.5);
    }

    #[test]
    fn test_exponential() {
        let e = Exponential::new(1.0);
        assert_eq!(e.pdf(0.0), 1.0);
        assert!((e.cdf(1.0) - 0.6321205588285577).abs() < 1e-10);
    }

    #[test]
    fn test_binomial() {
        let b = Binomial::new(10, 0.5);
        assert!((b.mean() - 5.0).abs() < 1e-10);
        assert!((b.variance() - 2.5).abs() < 1e-10);
    }

    #[test]
    fn test_poisson() {
        let p = Poisson::new(5.0);
        assert_eq!(p.mean(), 5.0);
        assert_eq!(p.variance(), 5.0);
    }

    #[test]
    fn test_beta() {
        let b = Beta::new(2.0, 5.0);
        assert!((b.mean() - 2.0 / 7.0).abs() < 1e-10);
        // PDF at 0.5
        let pdf_val = b.pdf(0.5);
        assert!(pdf_val > 0.0);
    }

    #[test]
    fn gamma_fn_is_finite_up_to_the_overflow_point() {
        let exact = (1..142).fold(1.0_f64, |a, k| a * k as f64); // 141!
        let g = gamma_fn(142.0);
        assert!((g - exact).abs() / exact < 1e-12, "{g}");
        let g143 = gamma_fn(143.0);
        assert!(
            (g143 - exact * 142.0).abs() / (exact * 142.0) < 1e-12,
            "{g143}"
        );
        assert!(gamma_fn(171.0).is_finite());
        assert!(gamma_fn(-142.5) != 0.0);
        assert!(gamma_fn(172.0).is_infinite());
    }

    #[test]
    fn test_gamma_fn() {
        // Γ(1) = 1, Γ(2) = 1, Γ(3) = 2, Γ(4) = 6
        assert!((gamma_fn(1.0) - 1.0).abs() < 1e-10);
        assert!((gamma_fn(2.0) - 1.0).abs() < 1e-10);
        assert!((gamma_fn(3.0) - 2.0).abs() < 1e-10);
        assert!((gamma_fn(4.0) - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_student_t() {
        let t = StudentT::new(10.0);
        assert_eq!(t.mean(), 0.0);
        assert!((t.variance() - 10.0 / 8.0).abs() < 1e-10);
    }

    #[test]
    fn test_chi_squared() {
        let c = ChiSquared::new(5.0);
        assert_eq!(c.mean(), 5.0);
        assert_eq!(c.variance(), 10.0);
    }

    #[test]
    fn test_erf() {
        // erf(0) ≈ 0 (with numerical tolerance)
        assert!(erf(0.0).abs() < 1e-6);
        // erf(∞) ≈ 1
        assert!((erf(5.0) - 1.0).abs() < 1e-6);
        // erf(-x) = -erf(x) (symmetry)
        assert!((erf(1.0) + erf(-1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_beta_fn() {
        // B(1, 1) = 1
        assert!((beta_fn(1.0, 1.0) - 1.0).abs() < 1e-10);
        // B(2, 2) = 1/6
        assert!((beta_fn(2.0, 2.0) - 1.0 / 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_factorial() {
        assert_eq!(factorial(0), 1.0);
        assert_eq!(factorial(1), 1.0);
        assert_eq!(factorial(5), 120.0);
    }

    #[test]
    fn test_binomial_coef() {
        assert_eq!(binomial_coef(5, 0), 1.0);
        assert_eq!(binomial_coef(5, 5), 1.0);
        assert_eq!(binomial_coef(5, 2), 10.0);
        assert_eq!(binomial_coef(10, 3), 120.0);
    }

    /// Reference: the Taylor series with 50 digits, at the exact value of each `x`.
    #[test]
    fn ln_gamma_has_a_small_relative_error_near_its_zeros() {
        for (x, want) in [
            (1.000000001, -5.772157118381039e-10),
            (0.999999999, 5.77215649399226e-10),
            (2.000000001, 4.2278437040226697e-10),
            (1.999999999, -4.227843697573328e-10),
            (0.8, 0.15205967839983756),
            (1.2, -0.08537409000331583),
            (1.25, -0.09827183642181316),
            (0.75, 0.20328095143129538),
            (1.8, -0.07108387291437215),
            (2.2, 0.09694746679063887),
            (2.25, 0.1248717148923966),
        ] {
            let got = ln_gamma(x);
            assert!((got / want - 1.0).abs() < 1e-14, "{x}: {got} {want}");
        }
        assert_eq!((ln_gamma(1.0), ln_gamma(2.0)), (0.0, 0.0));
        // The series and the approximation meet without a step.
        for edge in [0.75_f64, 1.25, 1.75, 2.25] {
            let (a, b) = (ln_gamma(edge.next_down()), ln_gamma(edge.next_up()));
            assert!((a - b).abs() < 1e-14, "{edge}: {a} {b}");
        }
    }

    #[test]
    fn test_ln_gamma() {
        // ln(Γ(1)) = 0
        assert!(ln_gamma(1.0).abs() < 1e-10);
        // ln(Γ(2)) = 0
        assert!(ln_gamma(2.0).abs() < 1e-10);
        // ln(Γ(3)) = ln(2)
        assert!((ln_gamma(3.0) - 2.0_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn test_incomplete_beta() {
        // I_x(a, b) at x=0 should be 0
        assert!((incomplete_beta(2.0, 2.0, 0.0) - 0.0).abs() < 1e-10);
        // I_x(a, b) at x=1 should be 1
        assert!((incomplete_beta(2.0, 2.0, 1.0) - 1.0).abs() < 1e-10);
        // I_0.5(2, 2) = 0.5 (by symmetry)
        assert!((incomplete_beta(2.0, 2.0, 0.5) - 0.5).abs() < 0.01);
    }

    /// Expected: `gammainc(s, x) * gamma(s)` and `betainc(a, b, x)` of `scipy.special`.
    #[test]
    fn incomplete_functions_at_large_and_infinite_arguments() {
        let inf = f64::INFINITY;
        for (s, x, expected) in [
            (0.5, 1e3, 1.7724538509055159),
            (0.5, inf, 1.7724538509055159),
            (2.0, 1e5, 1.0),
            (170.0, 1e3, 4.269068009004706e304),
            (160.0, 150.0, 6.404683036595334e+281),
            (800.0, 790.0, inf),
            (0.0, 0.5, inf),
        ] {
            let got = lower_incomplete_gamma(s, x);
            let near = got == expected || (got / expected - 1.0).abs() < 1e-11;
            assert!(near, "s = {s}, x = {x}: {got}");
        }
        for (a, b, x, expected) in [
            (inf, 1.0, 0.5, 0.0),
            (1.0, inf, 0.5, 1.0),
            (inf, 1.0, 1.0, 1.0),
            (1.0, inf, 0.0, 0.0),
        ] {
            assert_eq!(incomplete_beta(a, b, x), expected, "{a} {b} {x}");
        }
        assert!(lower_incomplete_gamma(0.0, f64::NAN).is_nan());
        assert!(incomplete_beta(inf, inf, 0.5).is_nan());
        assert!(incomplete_beta(0.0, 0.0, 0.5).is_nan());
    }

    #[test]
    fn test_lower_incomplete_gamma() {
        // γ(1, x) = 1 - e^(-x)
        let x: f64 = 1.0;
        let expected = 1.0 - (-x).exp();
        assert!((lower_incomplete_gamma(1.0, x) - expected).abs() < 1e-8);
    }

    #[test]
    fn ln_gamma_ratio_stirling_branch_matches_integer_products() {
        // ln Γ(b + a) - ln Γ(b) = ln(b (b+1) ... (b+a-1)) for integer a.
        assert!((ln_gamma_ratio(1.0, 1.0e4) - 9.210340371976184).abs() < 1e-11);
        assert!((ln_gamma_ratio(2.0, 2000.0) - 15.202304794125816).abs() < 1e-11);
        assert!((ln_gamma_ratio(3.0, 1.0e4) - 27.631321090931547).abs() < 1e-11);
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() <= 1e-9 * expected.abs());
    }

    #[test]
    fn chi_squared_and_gamma_cdf_are_finite_for_large_parameters() {
        // Reference values: exact sums of the Poisson series for integer shape.
        assert_close(ChiSquared::new(1000.0).cdf(1000.0), 0.505_947_146_170_760_4);
        assert_close(
            Gamma::new(1000.0, 1.0).cdf(900.0),
            0.000_549_902_265_711_782_9,
        );
        assert_close(
            Gamma::new(300.0, 2.0).cdf(500.0),
            0.001_162_393_631_054_618_3,
        );
        // Upper tail: the continued fraction.
        assert_close(Gamma::new(1000.0, 1.0).cdf(1100.0), 0.998_940_676_746_07);
        assert_close(ChiSquared::new(1000.0).cdf(1200.0), 0.999_987_744_057_669_4);
    }

    #[test]
    fn binomial_and_poisson_cdf_of_a_huge_k_return_at_once() {
        assert_eq!(Binomial::new(10, 0.5).cdf(u64::MAX), 1.0);
        assert!((Poisson::new(3.0).cdf(u64::MAX) - 1.0).abs() < 1e-12);
        assert!((Poisson::new(3.0).cdf(10_000_000_000) - 1.0).abs() < 1e-12);
        // Small k keeps the exact sum: e^-3 (1 + 3 + 4.5 + 4.5).
        assert!((Poisson::new(3.0).cdf(3) - 0.647_231_888_782_231_3).abs() < 1e-12);
    }

    #[test]
    fn geometric_pmf_and_cdf_of_a_huge_k_do_not_wrap() {
        let g = Geometric::new(0.5);
        assert_eq!(g.pmf((1 << 31) | 1), 0.0);
        assert_eq!(g.pmf(u64::MAX), 0.0);
        assert_eq!(g.cdf(1 << 31), 1.0);
        assert_eq!(g.cdf(u64::MAX), 1.0);
        // p = 1: the first trial always succeeds.
        assert_eq!(Geometric::new(1.0).pmf(1), 1.0);
        assert_eq!(Geometric::new(1.0).cdf(1), 1.0);
        // scipy.stats.geom.cdf(3, 0.2) = 1 - 0.8^3
        assert!((Geometric::new(0.2).cdf(3) - 0.488).abs() < 1e-15);
        assert!((Geometric::new(0.2).pmf(3) - 0.128).abs() < 1e-15);
    }

    #[test]
    fn gamma_cdf_is_nan_when_the_series_does_not_converge() {
        assert!(Gamma::new(1.0e14, 1.0).cdf(1.0e14).is_nan());
        assert!(lower_incomplete_gamma(1.0e14, 1.0e14).is_nan());
    }

    #[test]
    fn binomial_and_poisson_are_finite_for_moderate_parameters() {
        let b = Binomial::new(1000, 0.5);
        assert_close(b.pmf(500), 0.025_225_018_178_360_8);
        assert_close(b.cdf(480), 0.108_724_146_602_070_47);
        assert_close(Binomial::new(2000, 0.3).pmf(600), 0.019_463_338_987_300_135);
        assert_close(Binomial::new(5, 0.0).pmf(0), 1.0);
        assert_eq!(Binomial::new(5, 0.0).pmf(2), 0.0);
        assert_close(Binomial::new(5, 1.0).pmf(5), 1.0);
        assert_eq!(Binomial::new(5, 1.0).pmf(4), 0.0);
        let p = Poisson::new(200.0);
        assert_close(p.pmf(200), 0.028_197_727_685_920_82);
        assert_close(p.cdf(190), 0.252_932_592_299_320_8);
        assert_close(Poisson::new(1000.0).pmf(1000), 0.012_614_611_348_721_5);
    }

    #[test]
    fn ln_gamma_ratio_small_b_branch_matches_integer_products() {
        // b < 1e3 uses ln Γ directly: ln Γ(5) - ln Γ(3) = ln(3 * 4) = ln 12.
        assert!((ln_gamma_ratio(2.0, 3.0) - 12.0_f64.ln()).abs() < 1e-11);
    }

    #[test]
    fn cdf_at_positive_infinity_is_one() {
        assert_eq!(regularized_gamma_p(1.0, f64::INFINITY), 1.0);
        assert_eq!(FDistribution::new(1.0, 2.0).cdf(f64::INFINITY), 1.0);
    }

    /// `docs/limits.md` states this limit.
    #[test]
    fn a_density_below_the_smallest_normal_number_can_be_wrong() {
        // The values of SciPy 1.17 at 3e-308, where the result is correct.
        let got = Beta::new(0.5, 2.0).pdf(3e-308);
        assert!(
            (got / 4.330_127_018_922_192_5e153 - 1.0).abs() < 1e-9,
            "{got}"
        );
        let got = FDistribution::new(1.0, 5.0).pdf(3e-308);
        assert!(
            (got / 2.191_660_245_552_014_2e153 - 1.0).abs() < 1e-9,
            "{got}"
        );
        // SciPy gives 1.7e161 for the second one, and an error for the first one.
        for got in [
            Beta::new(0.5, 2.0).pdf(5e-324),
            FDistribution::new(1.0, 5.0).pdf(5e-324),
        ] {
            assert!(got.is_nan() || got < 1e161, "{got}");
        }
    }

    #[test]
    fn pdf_of_a_large_parameter_is_finite() {
        // Reference: exp of the log density, evaluated with math.lgamma in
        // Python. SciPy gives the same values to 1e-12.
        let cases = [
            (Gamma::new(200.0, 1.0).pdf(200.0), 0.028_197_727_685_921_07),
            (StudentT::new(400.0).pdf(0.0), 0.398_693_019_637_928),
            (ChiSquared::new(400.0).pdf(400.0), 0.014_098_863_842_959_709),
            (
                FDistribution::new(500.0, 500.0).pdf(1.0),
                4.458_080_694_169_069,
            ),
        ];
        for (got, want) in cases {
            assert!(got.is_finite(), "got {got}");
            assert!((got / want - 1.0).abs() < 1e-9, "got {got}, want {want}");
        }
    }

    #[test]
    fn scratch() {
        for (n, k) in [
            (1e12, 5e11),
            (1e9, 5e8),
            (1e6, 5e5),
            (1e6, 4.99e5),
            (1e4, 5e3),
        ] {
            println!("binom {n} {k} {}", incomplete_beta(n - k, k + 1.0, 0.5));
        }
        for l in [1e12, 1e9, 1e6, 1e4] {
            println!("pois {l} {}", 1.0 - regularized_gamma_p(l + 1.0, l));
        }
    }

    #[test]
    fn binomial_and_poisson_cdf_of_a_huge_parameter_return_at_once() {
        // Symmetry: cdf(n / 2) = 1/2 + pmf(n / 2) / 2 with pmf = sqrt(2 / (pi n)).
        let start = std::time::Instant::now();
        let b = Binomial::new(1_000_000_000_000, 0.5).cdf(500_000_000_000);
        assert!((b - 0.500_000_398_942_280_4).abs() < 1e-10, "got {b}");
        // Poisson cdf(lambda) = 1/2 + (2/3) / sqrt(2 pi lambda) + O(lambda^-1.5).
        let po = Poisson::new(1e12).cdf(1_000_000_000_000);
        assert!((po - 0.500_000_265_961_520_3).abs() < 1e-10, "got {po}");
        // Upper side of the mean, p = 1 and p = 0.
        let up = Binomial::new(1_000_000_000_000, 0.5).cdf(500_000_000_001);
        assert!(
            (up - 0.500_000_398_942_280_4 - 7.978_845_608e-7).abs() < 1e-11,
            "got {up}"
        );
        assert_eq!(Binomial::new(10, 1.0).cdf(3), 0.0);
        assert_eq!(Binomial::new(10, 0.0).cdf(0), 1.0);
        assert!(start.elapsed().as_secs() < 20);
    }

    /// Above 2^53 a step of 1 does not change an `f64`, so a sum of terms did not end (#1661).
    /// The expected values are from `scipy.special.gammaincc(k + 1, lambda)`.
    #[test]
    fn poisson_cdf_of_a_very_large_lambda_matches_scipy() {
        for (lambda, k, want) in [
            (1e12, 999_997_500_000, 0.006_209_658_752_656_031),
            (1e12, 1_000_001_000_000, 0.841_344_867_053_844_6),
            (1e18, 999_999_999_000_000_000, 0.158_655_253_810_471_7),
            (1e18, 1_000_000_002_500_000_000, 0.993_790_334_650_122_5),
        ] {
            let got = Poisson::new(lambda).cdf(k);
            assert!((got / want - 1.0).abs() < 1e-13, "{lambda} {k}: {got}");
        }
        let p = Poisson::new(1e300);
        assert_eq!((p.cdf(0), p.cdf(u64::MAX)), (0.0, 0.0));
        assert_eq!(Poisson::new(1e12).cdf(u64::MAX), 1.0);
    }

    #[test]
    fn binomial_cdf_of_a_very_large_variance_is_exact_near_the_limit() {
        // Just below the limit the cdf is a sum of terms. The closed form has the same value.
        for (n, p, sd) in [
            (30_000_000_000_000_u64, 0.03, 934_345.0),
            (3_900_000_000_000, 0.5, 987_420.0),
        ] {
            for z in [-6.0, -2.0, -0.3, 0.0, 0.3, 2.0] {
                let k = (n as f64 * p + z * sd) as u64;
                let sum = Binomial::new(n, p).cdf(k);
                let (a, b, r) = ((n - k) as f64, k as f64 + 1.0, n as f64 + 1.0);
                let s = (a * (b / r)).sqrt();
                let closed = saddle_point_cdf(
                    bd0(a, r * (1.0 - p)) + bd0(b, r * p),
                    (r * (1.0 - p) - a) / s,
                    (b - a) / (3.0 * r * s),
                );
                assert!(
                    (closed / sum - 1.0).abs() < 1e-7,
                    "{n} {p} {z}: {closed} {sum}"
                );
            }
        }
        // cdf(n / 2) = 1/2 + pmf(n / 2) / 2.
        let b = Binomial::new(1 << 52, 0.5);
        let half = 1 << 51;
        assert!((b.cdf(half) - 0.5 - b.pmf(half) / 2.0).abs() < 1e-15);
        assert_eq!((b.cdf(0), b.cdf((1 << 52) - 1)), (0.0, 1.0));
    }

    #[test]
    fn a_cdf_of_a_count_above_2_pow_53_is_approximate() {
        // The exact values are 1/2 + 1.9e-10 and 1/2 + 1.2e-10.
        let b = Binomial::new(1 << 62, 0.5).cdf(1 << 61);
        assert!((b - 0.5).abs() < 1e-6, "{b}");
        let p = Poisson::new((1u64 << 62) as f64).cdf(1 << 62);
        assert!((p - 0.5).abs() < 1e-6, "{p}");
    }

    #[test]
    fn binomial_and_poisson_cdf_match_the_pmf_sum() {
        let b = Binomial::new(40, 0.3);
        let p = Poisson::new(7.5);
        for k in [0_u64, 1, 5, 12, 13, 25, 39] {
            let sum: f64 = (0..=k).map(|i| b.pmf(i)).sum();
            assert!((b.cdf(k) - sum).abs() < 1e-12, "binomial k={k}");
        }
        for k in [0_u64, 1, 5, 7, 8, 15, 40] {
            let sum: f64 = (0..=k).map(|i| p.pmf(i)).sum();
            assert!((p.cdf(k) - sum).abs() < 1e-12, "poisson k={k}");
        }
    }

    #[test]
    fn exponential_and_geometric_cdf_keep_a_tiny_lower_tail() {
        assert!((Exponential::new(1.0).cdf(1e-20) - 1e-20).abs() < 1e-34);
        assert!((Geometric::new(1e-17).cdf(1) - 1e-17).abs() < 1e-31);
        assert_eq!(Geometric::new(1.0).cdf(3), 1.0);
    }

    #[test]
    fn survival_functions_keep_a_tiny_upper_tail() {
        let close = |actual: f64, expected: f64| {
            assert!(
                ((actual - expected) / expected).abs() < 1e-9,
                "actual {actual}, expected {expected}"
            );
        };
        // chi2 with df = 2 has sf = exp(-x / 2).
        close(chi2_sf(2.0, 200.0), (-100.0_f64).exp());
        // chi2 with df = 1: sf = erfc(sqrt(x / 2)).
        close(chi2_sf(1.0, 100.0), 1.523_970_604_832_105e-23);
        // Small x uses the lower series: sf = exp(-x / 2) for df = 2.
        close(chi2_sf(2.0, 1.0), (-0.5_f64).exp());
        assert_eq!(chi2_sf(2.0, 0.0), 1.0);
        assert_eq!(chi2_sf(2.0, -1.0), 1.0);
        assert_eq!(chi2_sf(2.0, f64::INFINITY), 0.0);
        // t with df = 1 (Cauchy): p = (2 / pi) * atan(1 / t).
        close(student_t_two_sided_p(1.0, 1e20), 2.0 / PI * 1e-20);
        // t with df = 2: p = 1 - t / sqrt(t^2 + 2).
        close(student_t_two_sided_p(2.0, 1000.0), 9.999_985_000_024_999e-7);
        assert_eq!(student_t_two_sided_p(2.0, 0.0), 1.0);
        assert_eq!(student_t_two_sided_p(2.0, f64::INFINITY), 0.0);
        assert!(student_t_two_sided_p(2.0, f64::NAN).is_nan());
        // F with d1 = 2, d2 = 2: sf = 1 / (1 + x).
        close(f_sf(2.0, 2.0, 1e20), 1e-20);
        close(f_sf(2.0, 2.0, 1.0), 0.5);
        assert_eq!(f_sf(2.0, 2.0, f64::INFINITY), 0.0);
        assert_eq!(f_sf(2.0, 2.0, 0.0), 1.0);
    }

    /// SciPy: `betainc` and `gammainc` give NaN outside the domain.
    #[test]
    fn incomplete_functions_give_nan_outside_the_domain() {
        let nan = f64::NAN;
        for (a, b, x) in [(1.0, 2.0, 2.0), (1.0, 2.0, -0.1), (1.0, 2.0, nan)] {
            assert!(incomplete_beta(a, b, x).is_nan(), "{a} {b} {x}");
        }
        for (a, b) in [(-1.0, 2.0), (1.0, -2.0)] {
            assert!(incomplete_beta(a, b, 0.0).is_nan(), "{a} {b}");
        }
        assert!(lower_incomplete_gamma(1.0, -2.0).is_nan());
        assert!(lower_incomplete_gamma(-1.0, 0.0).is_nan());
        assert_eq!(lower_incomplete_gamma(1.0, 0.0), 0.0);
    }
}
