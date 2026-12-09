//! Error types for frame.

use thiserror::Error;

/// Frame-specific errors.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FrameError {
    /// Column not found in DataFrame.
    #[error("column not found: {0}")]
    ColumnNotFound(String),

    /// Index out of bounds.
    #[error("index out of bounds: {index} (length: {length})")]
    IndexOutOfBounds {
        /// The position that the caller gave.
        index: usize,
        /// The length of the container.
        length: usize,
    },

    /// Label not found in index.
    #[error("label not found in index: {0}")]
    LabelNotFound(String),

    /// Shape mismatch between Series.
    #[error("shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch {
        /// The length that the operation needs.
        expected: usize,
        /// The length that the caller gave.
        actual: usize,
    },

    /// Type mismatch in operation.
    #[error("type mismatch: {0}")]
    TypeMismatch(String),

    /// Invalid operation.
    #[error("invalid operation: {0}")]
    InvalidOperation(String),

    /// IO error.
    #[error("IO error: {0}")]
    IoError(String),

    /// Array error from array module.
    #[error("array error: {0}")]
    ArrayError(#[from] arraykit::array::ArrayError),
}

/// Result type alias for Frame operations.
pub type Result<T> = std::result::Result<T, FrameError>;
