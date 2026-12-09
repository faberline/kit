//! Error types for array operations.

use thiserror::Error;

/// Errors that array operations return.
#[derive(Error, Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ArrayError {
    /// The shape of an input does not match the shape that the operation needs.
    #[error("Shape mismatch: expected {expected:?}, got {got:?}")]
    ShapeMismatch {
        /// The shape that the operation needs.
        expected: Vec<usize>,
        /// The shape that the caller gave.
        got: Vec<usize>,
    },

    /// Two shapes cannot broadcast to a common shape.
    #[error("Cannot broadcast shapes {left:?} and {right:?}")]
    BroadcastError {
        /// The shape of the left operand.
        left: Vec<usize>,
        /// The shape of the right operand.
        right: Vec<usize>,
    },

    /// An index is outside the bounds of the array.
    #[error("Index {index:?} out of bounds for shape {shape:?}")]
    IndexOutOfBounds {
        /// The index that the caller gave.
        index: Vec<usize>,
        /// The shape of the array.
        shape: Vec<usize>,
    },

    /// An axis number is not smaller than the number of dimensions.
    #[error("Invalid axis {axis} for array with {ndim} dimensions")]
    InvalidAxis {
        /// The axis number that the caller gave.
        axis: usize,
        /// The number of dimensions of the array.
        ndim: usize,
    },

    /// The length of the data does not match the number of elements that the shape needs.
    #[error("Data length {len} does not match shape {shape:?} (expected {expected})")]
    DataLengthMismatch {
        /// The length of the data.
        len: usize,
        /// The shape that the caller gave.
        shape: Vec<usize>,
        /// The number of elements that the shape needs.
        expected: usize,
    },

    /// A slice is not valid for the length of the axis.
    #[error("Invalid slice: start={start}, stop={stop}, step={step} for axis length {len}")]
    InvalidSlice {
        /// The start of the slice.
        start: isize,
        /// The stop of the slice.
        stop: isize,
        /// The step of the slice.
        step: isize,
        /// The length of the axis.
        len: usize,
    },

    /// An integer division by zero.
    #[error("Division by zero")]
    DivisionByZero,

    /// The operation is not valid for the given input. The string says why.
    #[error("Invalid operation: {0}")]
    InvalidOperation(String),
}

/// Result type alias for array operations. The error type is [`ArrayError`].
pub type Result<T> = std::result::Result<T, ArrayError>;
