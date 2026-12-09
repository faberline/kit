//! A short tour of scikit: statistics, FFT, interpolation, integration,
//! root finding and a linear regression. Each step checks a known answer.
//!
//! Run with
//! `cargo run -p scikit --example science_tour --features fft,interpolate,integrate,optimize,linear_model`.

use arraykit::NdArray;
use scikit::fft::{fft, fftfreq, Complex};
use scikit::integrate::quad;
use scikit::interpolate::{interp1d, InterpKind};
use scikit::linear_model::LinearRegression;
use scikit::optimize::brentq;
use scikit::stats::describe;
use std::f64::consts::PI;

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn main() {
    // Statistics.
    let d = describe(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
    println!(
        "describe: count={} mean={} min={} max={}",
        d.count, d.mean, d.min, d.max
    );
    assert_eq!(d.count, 8);
    assert_eq!(d.mean, 5.0);
    assert_eq!((d.min, d.max), (2.0, 9.0));

    // FFT: a 5 Hz sine sampled at 64 Hz for one second has its peak at 5 Hz.
    let n = 64;
    let rate = 64.0;
    let signal: Vec<Complex> = (0..n)
        .map(|i| Complex::new((2.0 * PI * 5.0 * i as f64 / rate).sin(), 0.0))
        .collect();
    let spectrum = fft(&signal);
    let freqs = fftfreq(n, 1.0 / rate);
    let peak = (0..n / 2)
        .max_by(|&a, &b| spectrum[a].norm().total_cmp(&spectrum[b].norm()))
        .expect("spectrum is not empty");
    println!("fft: peak at {} Hz", freqs[peak]);
    assert!(close(freqs[peak], 5.0, 1e-12));

    // Interpolation.
    let y = interp1d(
        &[0.0, 1.0, 2.0],
        &[0.0, 10.0, 20.0],
        &[0.5, 1.5],
        InterpKind::Linear,
    );
    println!("interp1d: {y:?}");
    assert_eq!(y, [5.0, 15.0]);

    // Integration: the integral of sin on [0, pi] is 2.
    let r = quad(f64::sin, 0.0, PI, 1e-10);
    println!("quad: {} (error estimate {})", r.value, r.error);
    assert!(close(r.value, 2.0, 1e-8));

    // Root finding: the positive root of x^2 - 2 is sqrt(2).
    let root = brentq(|x| x * x - 2.0, 0.0, 2.0, 1e-12, 100).expect("signs differ at the ends");
    println!("brentq: {root}");
    assert!(close(root, 2f64.sqrt(), 1e-10));

    // Linear regression: y = 3 x + 1, no noise.
    let x = NdArray::new(vec![0.0, 1.0, 2.0, 3.0, 4.0], vec![5, 1]).expect("5 x 1");
    let target = NdArray::new(vec![1.0, 4.0, 7.0, 10.0, 13.0], vec![5]).expect("5 values");
    let mut model = LinearRegression::new();
    model.fit(&x, &target).expect("fit");
    println!(
        "regression: coef={:?} intercept={}",
        model.coef(),
        model.intercept()
    );
    assert!(close(model.coef()[0], 3.0, 1e-9));
    assert!(close(model.intercept(), 1.0, 1e-9));
    let pred = model
        .predict(&NdArray::new(vec![10.0], vec![1, 1]).expect("1 x 1"))
        .expect("predict");
    assert!(close(pred.data()[0], 31.0, 1e-9));

    println!("ok");
}
