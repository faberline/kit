//! # scikit
//!
//! Scientific computing: statistics, FFT, signal processing,
//! interpolation, optimization, time-series analysis, spatial
//! algorithms, sparse matrices, numerical integration, and linear models.

#![deny(missing_docs)]

/// A total order on `f64` that puts every NaN after every number, whatever
/// the sign bit of the NaN. `partial_cmp(..).unwrap()` panics on NaN, and a
/// comparator that is not a total order can make `sort_by` panic (issue #521).
#[allow(dead_code)]
pub(crate) fn cmp_nan_last(a: f64, b: f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

#[cfg(any(feature = "stats", feature = "linear_model"))]
mod mean;

#[cfg(feature = "stats")]
pub mod stats;

#[cfg(feature = "fft")]
pub mod fft;

#[cfg(feature = "signal")]
pub mod signal;

#[cfg(feature = "interpolate")]
pub mod interpolate;

#[cfg(feature = "optimize")]
pub mod optimize;

#[cfg(feature = "ts")]
pub mod ts;

#[cfg(feature = "spatial")]
pub mod spatial;

#[cfg(feature = "sparse")]
pub mod sparse;

#[cfg(feature = "integrate")]
pub mod integrate;

#[cfg(feature = "linear_model")]
pub mod linear_model;
