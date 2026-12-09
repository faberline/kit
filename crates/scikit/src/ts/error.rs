//! Time series error types.

use thiserror::Error;

/// Errors that can occur in time series operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TsError {
    /// The data are too short for the operation.
    #[error("insufficient data: need at least {need}, got {got}")]
    InsufficientData {
        /// Minimum number of values the operation needs.
        need: usize,
        /// Number of values given.
        got: usize,
    },

    /// A parameter is out of range. The message says which one.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    /// The method did not converge within the given number of iterations.
    #[error("convergence failed after {0} iterations")]
    ConvergenceFailed(usize),

    /// A matrix in the computation is singular.
    #[error("singular matrix encountered")]
    SingularMatrix,

    /// An error from the `frame` crate.
    #[error("frame error: {0}")]
    FrameError(#[from] frame::frame::FrameError),

    /// An error from the `arraykit` crate.
    #[error("array error: {0}")]
    ArrayError(#[from] arraykit::array::ArrayError),
}

/// Result type of the `ts` module, with [`TsError`] as the error.
pub type Result<T> = std::result::Result<T, TsError>;
