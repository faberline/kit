//! `KitRng::binomial` returns in constant time for a large n.

use arraykit::array::KitRng;
use std::sync::mpsc;
use std::time::Duration;

fn draws_in_time(n: u64, p: f64, count: usize) -> Vec<u64> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut rng = KitRng::new(0);
        let _ = tx.send((0..count).map(|_| rng.binomial(n, p)).collect::<Vec<u64>>());
    });
    rx.recv_timeout(Duration::from_secs(20))
        .expect("binomial did not return within 20 seconds")
}

fn mean_var(xs: &[u64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var = xs.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n;
    (mean, var)
}

#[test]
fn binomial_above_2_pow_53_is_approximate_but_near_the_mean() {
    // Binomial(2^60, 0.5): an f64 cannot hold every n above 2^53, so the draw
    // is approximate. It stays within 8 standard deviations (2^29 each) of 2^59.
    let draws = draws_in_time(1 << 60, 0.5, 100);
    let mean = (1u64 << 59) as f64;
    let sd = (1u64 << 29) as f64;
    for d in draws {
        assert!(((d as f64) - mean).abs() < 8.0 * sd, "draw {d}");
    }
}

#[test]
fn binomial_with_a_huge_n_returns() {
    // Binomial(2^50, 0.5): mean 2^49, standard deviation 2^24.
    let draws = draws_in_time(1 << 50, 0.5, 100);
    let mean = (1u64 << 49) as f64;
    let sd = (1u64 << 24) as f64;
    for d in draws {
        assert!(((d as f64) - mean).abs() < 8.0 * sd, "draw {d}");
    }
}

#[test]
fn binomial_with_a_huge_n_has_binomial_moments() {
    // The acceptance step of BTRS must not lose the small difference of two huge
    // ln_gamma values. Mean n*p and variance n*p*(1-p) hold within 5 standard errors.
    let count = 100_000usize;
    for (n, p) in [(1u64 << 50, 0.5f64), (1 << 52, 1e-14), (1 << 40, 0.3)] {
        let draws = draws_in_time(n, p, count);
        let (mean, var) = mean_var(&draws);
        let n_f = n as f64;
        let want_mean = n_f * p;
        let want_var = n_f * p * (1.0 - p);
        let se_mean = (want_var / count as f64).sqrt();
        let se_var = want_var * (2.0 / count as f64).sqrt();
        assert!(
            (mean - want_mean).abs() < 5.0 * se_mean,
            "n {n} p {p} mean {mean} want {want_mean}"
        );
        assert!(
            (var - want_var).abs() < 5.0 * se_var,
            "n {n} p {p} variance {var} want {want_var}"
        );
    }
}

#[test]
fn binomial_with_a_huge_n_and_high_p_stays_in_range() {
    // The failure count is about 1e-3 * n: far from n, and the result never exceeds n.
    for d in draws_in_time(u64::MAX, 0.999, 100) {
        assert!(d > u64::MAX / 2);
    }
}

#[test]
fn binomial_10000_p03_has_binomial_moments() {
    // scipy.stats.binom(10000, 0.3): mean 3000, variance 2100.
    let draws = draws_in_time(10_000, 0.3, 20_000);
    let (mean, var) = mean_var(&draws);
    let se_mean = (2100.0f64 / 20_000.0).sqrt();
    assert!((mean - 3000.0).abs() < 5.0 * se_mean, "mean {mean}");
    assert!((var - 2100.0).abs() < 100.0, "variance {var}");
}

#[test]
fn binomial_near_the_method_switch_has_binomial_moments() {
    // scipy.stats.binom(40, 0.25): mean 10, variance 7.5 (n*q = 10).
    // scipy.stats.binom(40, 0.2): mean 8, variance 6.4 (waiting-time method).
    // scipy.stats.binom(100, 0.8): mean 80, variance 16 (flip).
    for (n, p, mean, var) in [
        (40u64, 0.25, 10.0, 7.5),
        (40, 0.2, 8.0, 6.4),
        (100, 0.8, 80.0, 16.0),
    ] {
        let draws = draws_in_time(n, p, 100_000);
        let (m, v) = mean_var(&draws);
        let se = (var / 100_000.0f64).sqrt();
        assert!((m - mean).abs() < 5.0 * se, "n {n} p {p} mean {m}");
        assert!((v - var).abs() < 0.1 * var, "n {n} p {p} variance {v}");
    }
}
