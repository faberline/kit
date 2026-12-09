//! The option structs are `#[non_exhaustive]`. Code outside the crate builds
//! them with `new()` or `default()` and sets each public field with a setter.

use scikit::signal::{FiltfiltOptions, FiltfiltPad, PeakOptions, StftOptions};
use scikit::signal::{StftScaling, StftWindow};
use scikit::ts::{HoltWintersParams, HwSeasonal, LjungBoxResult};

#[test]
fn peak_options_set_every_field() {
    let options = PeakOptions::new()
        .with_height(1.5)
        .with_distance(3)
        .with_prominence(0.25);

    assert_eq!(options.height, Some(1.5));
    assert_eq!(options.distance, Some(3));
    assert_eq!(options.prominence, Some(0.25));
    let empty = PeakOptions::new();
    assert_eq!(
        (empty.height, empty.distance, empty.prominence),
        (None, None, None)
    );
}

#[test]
fn stft_options_set_every_field() {
    let options = StftOptions::default()
        .with_nperseg(64)
        .with_noverlap(16)
        .with_window(StftWindow::Blackman)
        .with_boundary(false)
        .with_padded(false)
        .with_scaling(StftScaling::Density);

    assert_eq!(options.nperseg, 64);
    assert_eq!(options.noverlap, Some(16));
    assert_eq!(options.window, StftWindow::Blackman);
    assert!(!options.boundary);
    assert!(!options.padded);
    assert_eq!(options.scaling, StftScaling::Density);
    assert_eq!(StftOptions::default(), StftOptions::new(256));
}

#[test]
fn filtfilt_options_set_every_field() {
    let options = FiltfiltOptions::new()
        .with_padtype(FiltfiltPad::Even)
        .with_padlen(12);

    assert_eq!(options.padtype, FiltfiltPad::Even);
    assert_eq!(options.padlen, Some(12));
    assert_eq!(FiltfiltOptions::new(), FiltfiltOptions::default());
}

#[test]
fn holt_winters_params_set_every_field() {
    let params = HoltWintersParams::new(0.1, 0.2, 0.3, 4, HwSeasonal::Additive)
        .with_alpha(0.5)
        .with_beta(0.6)
        .with_gamma(0.7)
        .with_period(12)
        .with_seasonal(HwSeasonal::Multiplicative);

    assert_eq!(params.alpha, 0.5);
    assert_eq!(params.beta, 0.6);
    assert_eq!(params.gamma, 0.7);
    assert_eq!(params.period, 12);
    assert_eq!(params.seasonal, HwSeasonal::Multiplicative);
}

#[test]
fn ljung_box_result_new_sets_every_field() {
    let result = LjungBoxResult::new(2.5, 0.01, 6);
    assert_eq!(result.statistic, 2.5);
    assert_eq!(result.p_value, 0.01);
    assert_eq!(result.lags, 6);
    assert!(result.is_significant(0.05));
}
