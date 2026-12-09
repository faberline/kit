//! Visualization error types.

use thiserror::Error;

#[derive(Debug, Error)]
/// Error type for chart building, rendering and export.
#[non_exhaustive]
pub enum VizError {
    #[error("empty data: {0}")]
    /// A chart has no data to draw. The text names the missing input.
    EmptyData(String),

    #[error("invalid parameter: {0}")]
    /// An argument has a value that the code cannot use. The text says why.
    InvalidParameter(String),

    #[error("io error: {0}")]
    /// A file operation failed. The text holds the message of the underlying I/O error.
    IoError(String),
}

/// Result type with [`VizError`] as the error.
pub type Result<T> = std::result::Result<T, VizError>;
