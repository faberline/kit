//! Root public-surface check for scikit, one test for each feature-gated module.

fn takes<T>() {}

#[cfg(feature = "stats")]
#[test]
fn module_stats_exists() {
    takes::<scikit::stats::DescribeResult>();
    let _: fn(&[f64]) -> f64 = scikit::stats::skew;
    let _: fn(&[f64]) -> f64 = scikit::stats::kurtosis;
    let _: fn(&[f64]) -> Option<f64> = scikit::stats::median;
    let _: fn(&[f64], f64) -> Option<f64> = scikit::stats::percentile;
    assert_eq!(scikit::stats::zscore(&[1.0, 2.0, 3.0, 4.0]).len(), 4);
}

#[cfg(feature = "fft")]
#[test]
fn module_fft_exists() {
    takes::<scikit::fft::Complex>();
    let _ = scikit::fft::fft;
    let _ = scikit::fft::ifft;
    let _ = scikit::fft::rfft;
    let _ = scikit::fft::irfft;
    let _ = scikit::fft::rfftfreq;
    assert_eq!(scikit::fft::fftfreq(4, 1.0).len(), 4);
}

#[cfg(feature = "signal")]
#[test]
fn module_signal_exists() {
    takes::<scikit::signal::ConvolveMode>();
    takes::<scikit::signal::FilterType>();
    takes::<scikit::signal::SosSection>();
    takes::<scikit::signal::Peak>();
    takes::<scikit::signal::PeakOptions>();
    takes::<scikit::signal::StftResult>();
    let _ = scikit::signal::convolve;
    let _ = scikit::signal::butter;
    let _ = scikit::signal::hann;
    let _ = scikit::signal::find_peaks;
}

#[cfg(feature = "interpolate")]
#[test]
fn module_interpolate_exists() {
    takes::<scikit::interpolate::CubicSpline>();
    takes::<scikit::interpolate::InterpKind>();
    takes::<scikit::interpolate::Interp2dError>();
    let _ = scikit::interpolate::interp1d;
    let _ = scikit::interpolate::interp2d;
}

#[cfg(feature = "optimize")]
#[test]
fn module_optimize_exists() {
    takes::<scikit::optimize::CurveFitResult>();
    takes::<scikit::optimize::LinprogResult>();
    takes::<scikit::optimize::MinimizeResult>();
    takes::<scikit::optimize::OptimizeError>();
    let _ = scikit::optimize::bfgs::<fn(&[f64]) -> f64, fn(&[f64]) -> Vec<f64>>;
    let _ = scikit::optimize::nelder_mead::<fn(&[f64]) -> f64>;
    let _ = scikit::optimize::brentq::<fn(f64) -> f64>;
    let _ = scikit::optimize::bisect::<fn(f64) -> f64>;
    let _ = scikit::optimize::newton::<fn(f64) -> f64, fn(f64) -> f64>;
}

#[cfg(feature = "optimize")]
#[test]
fn scikit_error_variants_are_exhaustive() {
    use scikit::optimize::OptimizeError;

    fn optimize_error_label(e: &OptimizeError) -> &'static str {
        match e {
            OptimizeError::ConvergenceFailed(_) => "convergence_failed",
            OptimizeError::InvalidBounds(_) => "invalid_bounds",
            OptimizeError::InvalidInput(_) => "invalid_input",
        }
    }

    let cases = [
        (OptimizeError::ConvergenceFailed(10), "convergence_failed"),
        (
            OptimizeError::InvalidBounds("a".to_string()),
            "invalid_bounds",
        ),
        (
            OptimizeError::InvalidInput("a".to_string()),
            "invalid_input",
        ),
    ];
    for (err, label) in &cases {
        assert_eq!(optimize_error_label(err), *label);
    }
}

#[cfg(feature = "ts")]
#[test]
fn module_ts_exists() {
    takes::<scikit::ts::ArimaModel>();
    takes::<scikit::ts::ArimaOrder>();
    takes::<scikit::ts::LjungBoxResult>();
    takes::<scikit::ts::DecomposeResult>();
    takes::<scikit::ts::AggMethod>();
    takes::<scikit::ts::InterpMethod>();
    takes::<scikit::ts::TsError>();
    let _ = scikit::ts::acf;
    let _ = scikit::ts::pacf;
    let _ = scikit::ts::lag;
    let _ = scikit::ts::lead;
    let _ = scikit::ts::acf::acf;
}

#[cfg(feature = "spatial")]
#[test]
fn module_spatial_exists() {
    takes::<scikit::spatial::KdTree>();
    takes::<scikit::spatial::Neighbor>();
    let _ = scikit::spatial::euclidean;
    let _ = scikit::spatial::manhattan;
    let _ = scikit::spatial::convex_hull;
    let _ = scikit::spatial::pdist;
}

#[cfg(feature = "sparse")]
#[test]
fn module_sparse_exists() {
    takes::<scikit::sparse::CsrMatrix>();
    takes::<scikit::sparse::CscMatrix>();
}

#[cfg(feature = "integrate")]
#[test]
fn module_integrate_exists() {
    takes::<scikit::integrate::OdeResult>();
    takes::<scikit::integrate::OdeSolver>();
    takes::<scikit::integrate::QuadResult>();
    let _ = scikit::integrate::quad::<fn(f64) -> f64>;
    let _ = scikit::integrate::trapezoid;
    let _ = scikit::integrate::simps;
    let _ = scikit::integrate::solve_ivp::<fn(f64, &[f64]) -> Vec<f64>>;
    let _ = scikit::integrate::rk4::<fn(f64, &[f64]) -> Vec<f64>>;
    let _ = scikit::integrate::euler::<fn(f64, &[f64]) -> Vec<f64>>;
}

#[cfg(feature = "linear_model")]
#[test]
fn module_linear_model_exists() {
    takes::<scikit::linear_model::LinearRegression>();
    takes::<scikit::linear_model::Ridge>();
    takes::<scikit::linear_model::LinearModelError>();
    let r = scikit::linear_model::Ridge::new(0.5);
    assert_eq!(r.alpha(), 0.5);
}
