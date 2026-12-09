//! Error types for the optimize module.

use thiserror::Error;

/// Errors from the optimization and root-finding functions.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum OptimizeError {
    /// The method did not converge within the given number of iterations.
    #[error("convergence failed after {0} iterations")]
    ConvergenceFailed(usize),

    /// The bounds or the bracket are not valid. The message says why.
    #[error("invalid bounds: {0}")]
    InvalidBounds(String),

    /// An input is not valid. The message says why.
    #[error("invalid input: {0}")]
    InvalidInput(String),
}

/// Result type of the optimize module, with [`OptimizeError`] as the error.
pub type Result<T> = std::result::Result<T, OptimizeError>;
