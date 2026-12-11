//! `KitRng::poisson` is an exact Poisson draw for a large lambda.

use arraykit::array::KitRng;

fn moments(lambda: f64, n: usize, seed: u64) -> (f64, f64, f64, f64) {
    let mut rng = KitRng::new(seed);
    let xs: Vec<f64> = (0..n).map(|_| rng.poisson(lambda) as f64).collect();
    let nf = n as f64;
    let mean = xs.iter().sum::<f64>() / nf;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / nf;
    let m3 = xs.iter().map(|x| (x - mean).powi(3)).sum::<f64>() / nf;
    let cdf20 = xs.iter().filter(|&&x| x <= 20.0).count() as f64 / nf;
    (mean, var, m3, cdf20)
}

#[test]
fn poisson_lambda_30_has_poisson_moments() {
    // Poisson(30): mean 30, variance 30, third central moment 30,
    // P(X <= 20) = 0.0352846 (scipy.stats.poisson.cdf(20, 30)).
    // The normal approximation gave a third moment of 0 and P(X <= 20) of 0.0418.
    let (mean, var, m3, cdf20) = moments(30.0, 100_000, 7);
    assert!((mean - 30.0).abs() < 0.2, "mean {mean}");
    assert!((var - 30.0).abs() < 1.0, "variance {var}");
    assert!((m3 - 30.0).abs() < 8.0, "third moment {m3}");
    assert!((cdf20 - 0.0352846).abs() < 0.002, "cdf {cdf20}");
}

#[test]
fn poisson_lambda_1000_has_poisson_moments() {
    let (mean, var, m3, _) = moments(1000.0, 100_000, 11);
    assert!((mean - 1000.0).abs() < 1.0, "mean {mean}");
    assert!((var - 1000.0).abs() < 25.0, "variance {var}");
    assert!((m3 - 1000.0).abs() < 1000.0, "third moment {m3}");
}

#[test]
fn poisson_lambda_that_is_not_positive_or_not_a_number_gives_zero() {
    let mut rng = KitRng::new(1);
    assert_eq!(rng.poisson(f64::NAN), 0);
    assert_eq!(rng.poisson(-1.0), 0);
    assert_eq!(rng.poisson(f64::INFINITY), u64::MAX);
}

#[test]
fn poisson_above_u64_range_saturates() {
    // A draw above u64::MAX saturates, as the doc says.
    assert_eq!(KitRng::new(1).poisson(1e20), u64::MAX);
}

#[test]
fn poisson_above_2_pow_53_stays_near_lambda() {
    // A finite lambda above 2^53 does not saturate: the draw is near lambda.
    // The spread is sqrt(lambda), about 3.2e8 here.
    let lambda = 1e17_f64;
    for seed in 1..=5u64 {
        let k = KitRng::new(seed).poisson(lambda) as f64;
        assert!((k - lambda).abs() < 1e10, "seed {seed}: draw {k}");
    }
}

#[test]
fn poisson_with_a_huge_lambda_has_poisson_moments() {
    // The acceptance step of PTRS must not lose the small difference of two huge
    // values. Mean and variance both equal lambda, within 5 standard errors.
    let n = 100_000usize;
    for (i, lambda) in [1e14_f64, 1e15, (1u64 << 52) as f64, (1u64 << 53) as f64]
        .into_iter()
        .enumerate()
    {
        let mut rng = KitRng::new(100 + i as u64);
        // Work with the offset from lambda, so that the sums stay accurate.
        let xs: Vec<f64> = (0..n)
            .map(|_| rng.poisson(lambda) as f64 - lambda)
            .collect();
        let nf = n as f64;
        let mean = xs.iter().sum::<f64>() / nf;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / nf;
        let se_mean = (lambda / nf).sqrt();
        assert!(
            mean.abs() < 5.0 * se_mean,
            "lambda {lambda} mean offset {mean}"
        );
        let ratio = var / lambda;
        assert!(
            (ratio - 1.0).abs() < 5.0 * (2.0 / nf).sqrt(),
            "lambda {lambda} variance ratio {ratio}"
        );
    }
}
